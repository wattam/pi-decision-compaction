import type { ClassifierChoiceQuestion } from "@earendil-works/pi-ai";
import { planRequests, type Block, type DecisionRequest, type Outline, type Scores } from "./classifier.ts";
import { headEnd, itemHeading, partHeading, sliceText, splitsPair, trimmedEnd, type Item, type Part, type Transcript } from "./transcript.ts";

/** Bodies up to this length are not scored. */
const SMALL = 240;
/** Characters that a cut tool input or a shortened assistant text keeps. One less when the cut would split a surrogate pair. */
const HEAD = 200;
/** Characters that an excerpt keeps at each end. One less when the cut would split a surrogate pair. */
const EXCERPT = 300;
/** Characters of a message, and of a tool input or output, that its outline keeps. */
const MESSAGE_OUTLINE = 1_000;
const TOOL_OUTLINE = 300;
/** Calls below this combined probability are reduced for good. */
const KEEP_FLOOR = 0.5;

/** Scores of output parts that were cut, by part ID. */
export type Cut = Record<string, [needed: number, gist: number]>;

export interface PruneInput {
    transcript: Transcript;
    /** Index in transcript.entries of the first newest entry that stays unchanged. */
    tail: number;
    /** Characters available for the rendered text before the tail. */
    room: number;
    prior: Cut;
    instructions?: string;
    window: number;
    modelId: string;
    ask: (requests: DecisionRequest[]) => Promise<Scores>;
}
export type PruneResult = { kind: "nothing" } | { kind: "over-limit" } | { kind: "trimmed"; text: string; cut: Cut };

type Level = "cut" | "excerpt" | "whole";

/** A tool input or a part of a tool output that is scored. */
interface Unit {
    id: string;
    cell: Cell;
    pair: Pair;
    part?: Part;
    index: number;
    needed: number;
    gist: number;
    combined: number;
    level: Level;
}

/** A tool call and its output. A reduced pair is only counted in a note. */
interface Pair {
    cells: Cell[];
    units: Unit[];
    keep: number;
    reduced: boolean;
}

/** One item of the rendered text. */
interface Cell {
    index: number;
    item: Item;
    pair?: Pair;
    /** Empty for a body that is not scored. Otherwise one unit for an input, or one per output part in order. */
    units: Unit[];
    boundaries?: OutputBoundaries;
    shortened: boolean;
    /** Counted in a note instead of rendered. */
    reduced: boolean;
    /** Length when rendered. */
    length: number;
}

const CRITERIA = {
    needed: "Its exact text: it holds code, data, names, values or an error that the remaining work has to read, quote, change or check, and nothing later in the session repeats them.",
    gist: "Only that it happened and roughly what it showed: its important facts are restated later in the session, by the agent or in a newer output.",
    dead: "Nothing: a dead end, a duplicate, superseded by a newer output of the same thing, routine success output, or already fully used.",
};

const archiveLines = ([from, to]: [number, number]) => `archive L${from}–${to}`;

function collect(transcript: Transcript, tail: number): { cells: Cell[]; pairs: Pair[]; units: Unit[] } {
    const cells: Cell[] = [];
    const pairs: Pair[] = [];
    /** Calls that wait for their result. */
    const open = new Map<string | undefined, Pair>();
    const pairOf = ({ kind, callId }: Item): Pair | undefined => {
        if (kind !== "call" && kind !== "result") return undefined;
        const waiting = kind === "result" ? open.get(callId) : undefined;
        if (waiting) {
            open.delete(callId);
            return waiting;
        }
        const pair: Pair = { cells: [], units: [], keep: 1, reduced: false };
        pairs.push(pair);
        if (kind === "call") open.set(callId, pair);
        return pair;
    };
    for (const { items, hidden } of transcript.entries.slice(0, tail)) {
        if (hidden) continue;
        for (const item of items) {
            const pair = pairOf(item);
            const cell: Cell = { index: cells.length, item, pair, units: [], shortened: false, reduced: false, length: 0 };
            cells.push(cell);
            if (!pair) continue;
            pair.cells.push(cell);
            if (item.body.length <= SMALL) continue;
            const scores = { needed: 0, gist: 0, combined: 0, level: "cut" as const };
            cell.units = item.kind === "call" ? [{ id: item.id, cell, pair, index: 0, ...scores }] : item.parts.map((part, index) => ({ id: part.id, cell, pair, part, index, ...scores }));
            pair.units.push(...cell.units);
        }
    }
    return { cells, pairs, units: cells.flatMap((cell) => cell.units) };
}

function outlineOf(kind: Item["kind"], text: string): Outline {
    const limit = kind === "user" || kind === "text" ? MESSAGE_OUTLINE : TOOL_OUTLINE;
    return { text: text.length > limit ? `${text.slice(0, headEnd(text, limit))}…` : text, fromUser: kind === "user" };
}

function buildBlocks(transcript: Transcript, prior: Cut): Block[] {
    const blocks: Block[] = [];
    for (const { items, hidden } of transcript.entries) {
        if (hidden) continue;
        for (const item of items) {
            const heading = itemHeading(item);
            if (item.kind === "result") {
                for (const [index, part] of item.parts.entries()) {
                    const text = part.id in prior ? `[… cut at an earlier compaction: ${part.to - part.from} chars not shown …]` : sliceText(item.body, part);
                    // One outline stands for all parts of an output.
                    const outline = index === 0 ? outlineOf(item.kind, heading + text) : undefined;
                    blocks.push({ id: part.id, text: (index === 0 ? heading : "") + (item.parts.length > 1 ? partHeading(part) : "") + text, outline });
                }
            } else {
                const text = heading + item.body;
                blocks.push({ id: item.id, text, input: item.kind === "call" ? { prefix: heading, body: item.body } : undefined, outline: outlineOf(item.kind, text) });
            }
        }
    }
    return blocks;
}

function questionFor({ id, cell: { item }, part }: Unit, instructed: boolean): ClassifierChoiceQuestion {
    let what = `tool output ${item.id}`;
    if (!part) what = `the input of tool call ${id} (the text after "[call ${id}]")`;
    else if (item.parts.length > 1) what = `part ${id} of tool output ${item.id}`;
    const instructions = "A coding agent's context is being compacted to save room. Its session is above, oldest first. "
        + `Judge ${what}: once the session continues, how much of it does the agent still need to have in front of it?`
        + (instructed ? " Judge it against the user's request at the top and the session." : "");
    return { type: "choice", instructions, criteria: CRITERIA };
}

const combine = (needed: number, gist: number) => Math.min(1, needed + gist);

/** Fills in the scores of all units. Parts that were cut earlier keep their scores and are not asked about. */
async function score(units: Unit[], { transcript, prior, instructions, window, modelId, ask }: PruneInput): Promise<void> {
    const asked = units.filter(({ id, part }) => !(part && id in prior));
    const tag = "what the user asks this compaction to keep in view";
    const head = instructions ? `<${tag}>\n${instructions}\n</${tag}>\n\n` : "";
    const questions = new Map(asked.map((unit) => [unit.id, { block: unit.id, question: questionFor(unit, Boolean(instructions)) }]));
    const { requests, slices } = planRequests(modelId, window, head, buildBlocks(transcript, prior), questions);
    const scores = requests.length > 0 ? await ask(requests) : {};
    for (const unit of units) {
        const sliced = slices.get(unit.id)?.map((id) => scores[id]);
        if (sliced) {
            unit.needed = Math.max(...sliced.map(({ needed }) => needed));
            unit.combined = Math.max(...sliced.map(({ needed, gist }) => combine(needed, gist)));
            unit.gist = unit.combined - unit.needed;
            continue;
        }
        [unit.needed, unit.gist] = unit.part && unit.id in prior ? prior[unit.id] : [scores[unit.id].needed, scores[unit.id].gist];
        unit.combined = combine(unit.needed, unit.gist);
    }
}

/** Text of a cell: literal strings and exact slices of the body, so that its length is known without building it. */
type Piece = string | { from: number; to: number };

const pieceLength = (pieces: Piece[]) => pieces.reduce((sum, piece) => sum + (typeof piece === "string" ? piece.length : piece.to - piece.from), 0);

/** A run begins before a part when its level changes or either part is an excerpt. */
function startsRun(units: Unit[], index: number): boolean {
    return units[index].level === "excerpt" || units[index].level !== units[index - 1].level;
}

function outputRun({ item, units }: Cell, first: number, last: number): Piece[] {
    const { body, parts } = item;
    const start = parts[first];
    const end = parts[last];
    const level = units[first]?.level ?? "whole";
    const { from } = start;
    const to = trimmedEnd(body, from, end.to);
    const note = (chars: number) => `[… lines ${start.lines[0]}–${end.lines[1]} omitted (${chars} chars); ${archiveLines([start.archive[0], end.archive[1]])} …]`;
    const prefix = first === 0 ? "[tool_result] " : "\n";
    if (level === "whole") return [prefix, { from, to }];
    if (level === "cut") return [prefix, note(to - from)];
    const omittedFrom = headEnd(body, from + EXCERPT);
    const omittedTo = to - EXCERPT + (splitsPair(body, to - EXCERPT) ? 1 : 0);
    return [prefix, { from, to: omittedFrom }, `\n${note(omittedTo - omittedFrom)}\n`, { from: omittedTo, to }];
}

function outputPieces(cell: Cell): Piece[] {
    const out: Piece[] = [];
    let first = 0;
    for (let index = 1; index < cell.units.length; index++) {
        if (!startsRun(cell.units, index)) continue;
        out.push(...outputRun(cell, first, index - 1));
        first = index;
    }
    out.push(...outputRun(cell, first, cell.item.parts.length - 1));
    return out;
}

/** Initially all parts are cut. A binary tree stores the first and last internal run start in each span.
 * Only the boundaries immediately before and after a changed part can move. */
class OutputBoundaries {
    private readonly base: number;
    private readonly first: Int32Array;
    private readonly last: Int32Array;

    constructor(count: number) {
        this.base = 2 ** Math.ceil(Math.log2(count));
        this.first = new Int32Array(2 * this.base).fill(count);
        this.last = new Int32Array(2 * this.base);
    }

    private update(units: Unit[], index: number): void {
        if (index === 0 || index === units.length) return;
        let node = this.base + index;
        const boundary = startsRun(units, index);
        this.first[node] = boundary ? index : units.length;
        this.last[node] = boundary ? index : 0;
        while (node > 1) {
            node >>= 1;
            this.first[node] = Math.min(this.first[2 * node], this.first[2 * node + 1]);
            this.last[node] = Math.max(this.last[2 * node], this.last[2 * node + 1]);
        }
    }

    change(unit: Unit, level: Level): number {
        const { cell, index } = unit;
        const { units } = cell;
        // Find the unchanged boundaries around the part and its two neighbors.
        let left = 0;
        let right = units.length;
        for (let node = this.base + index; node > 1; node >>= 1) {
            if (node % 2) left = Math.max(left, this.last[node - 1]);
        }
        if (index + 1 < units.length) {
            for (let node = this.base + index + 1; node > 1; node >>= 1) {
                if (node % 2 === 0) right = Math.min(right, this.first[node + 1]);
            }
        }
        const length = () => {
            const splitLeft = index > 0 && startsRun(units, index);
            const splitRight = index + 1 < units.length && startsRun(units, index + 1);
            return (splitLeft ? pieceLength(outputRun(cell, left, index - 1)) : 0)
                + pieceLength(outputRun(cell, splitLeft ? index : left, splitRight ? index : right - 1))
                + (splitRight ? pieceLength(outputRun(cell, index + 1, right - 1)) : 0);
        };
        const before = length();
        unit.level = level;
        this.update(units, index);
        this.update(units, index + 1);
        return length() - before;
    }
}

function piecesOf(cell: Cell): Piece[] {
    const { item, units, shortened } = cell;
    const whole = { from: 0, to: item.body.length };
    const head = headEnd(item.body, HEAD);
    const beginning: Piece[] = [{ from: 0, to: head }, `… (${item.body.length - head} more chars; ${archiveLines(item.archive)})`];
    switch (item.kind) {
        case "user":
            return ["[user] ", whole];
        case "text":
            return ["[assistant] ", ...(shortened ? beginning : [whole])];
        case "call":
            return [`[tool_use: ${item.toolName} `, ...(units[0]?.level === "cut" ? beginning : [whole]), "]"];
        case "result":
            return outputPieces(cell);
    }
}

const renderedLength = (cell: Cell) => pieceLength(piecesOf(cell));
const renderCell = (cell: Cell) => piecesOf(cell).map((piece) => (typeof piece === "string" ? piece : cell.item.body.slice(piece.from, piece.to))).join("");

/** Consecutive reduced cells that share one note. Names are counted in order of appearance. */
interface Run {
    first: number;
    last: number;
    calls: Map<string, number>;
    /** Results whose matching call is not in this run. */
    outputs: Cell[];
    archive: [number, number];
}

function runOf(cell: Cell): Run {
    const { index, item } = cell;
    const calls = new Map<string, number>();
    if (item.kind === "call") calls.set(item.toolName ?? "", 1);
    return { first: index, last: index, calls, outputs: item.kind === "result" ? [cell] : [], archive: item.archive };
}

function addNames(left: Map<string, number>, right: Map<string, number>): Map<string, number> {
    const sum = new Map(left);
    for (const [name, count] of right) sum.set(name, (sum.get(name) ?? 0) + count);
    return sum;
}

function joinRuns(left: Run | undefined, right: Run | undefined): Run | undefined {
    if (!left || !right) return left ?? right;
    return {
        first: left.first, last: right.last, calls: addNames(left.calls, right.calls),
        outputs: left.outputs.concat(right.outputs.filter(({ pair }) => {
            const call = pair?.cells[0];
            return call?.item.kind !== "call" || call.index < left.first;
        })),
        archive: [Math.min(left.archive[0], right.archive[0]), Math.max(left.archive[1], right.archive[1])],
    };
}

function omitted(names: Map<string, number>): string {
    const count = [...names.values()].reduce((sum, value) => sum + value, 0);
    const list = [...names].map(([name, times]) => (times > 1 ? `${name} ×${times}` : name)).join(", ");
    return `${count} tool call${count === 1 ? "" : "s"} omitted (${list})`;
}

function noteOf({ calls, outputs, archive }: Run): string {
    const clauses = [];
    if (calls.size) clauses.push(omitted(calls));
    if (outputs.length) {
        const names = new Map<string, number>();
        for (const { item: { toolName = "" } } of outputs) names.set(toolName, (names.get(toolName) ?? 0) + 1);
        clauses.push(`output of ${omitted(names)}`);
    }
    return `[… ${clauses.join("; ")}; ${archiveLines(archive)} …]`;
}

/** Keeps the exact length of the rendered text while cells change. Every rendered cell and every note counts one line end. */
class Layout {
    private size = 0;
    /** The run of a reduced cell. Only current at the first and last cell of the run. */
    private readonly runs: (Run | undefined)[] = [];
    private readonly cells: Cell[];
    private readonly room: number;

    constructor(cells: Cell[], room: number) {
        this.cells = cells;
        this.room = room;
        for (const cell of cells) {
            cell.length = renderedLength(cell);
            this.size += cell.length + 1;
        }
    }

    get fits(): boolean {
        // The last line has no line end.
        return this.size - 1 <= this.room;
    }

    setLevel(unit: Unit, level: Level): void {
        const { cell } = unit;
        if (cell.units.length > 1) {
            cell.boundaries ??= new OutputBoundaries(cell.units.length);
            this.update(cell, cell.length + cell.boundaries.change(unit, level));
        } else {
            unit.level = level;
            this.update(cell, renderedLength(cell));
        }
    }

    update(cell: Cell, length: number): void {
        if (!cell.reduced) this.size += length - cell.length;
        cell.length = length;
    }

    reduce(pair: Pair): void {
        pair.reduced = true;
        for (const cell of pair.cells) {
            const { index } = cell;
            cell.reduced = true;
            this.size -= cell.length + 1;
            const left = this.sharesRun(index - 1, index) ? this.takeRun(index - 1) : undefined;
            const right = this.sharesRun(index, index + 1) ? this.takeRun(index + 1) : undefined;
            this.addRun(joinRuns(joinRuns(left, runOf(cell)), right));
        }
    }

    restore(pair: Pair): void {
        pair.reduced = false;
        for (const cell of pair.cells) {
            const { index } = cell;
            let left: Run | undefined;
            let right: Run | undefined;
            for (let at = index; this.sharesRun(at - 1, at); at--) left = joinRuns(runOf(this.cells[at - 1]), left);
            for (let at = index; this.sharesRun(at, at + 1); at++) right = joinRuns(right, runOf(this.cells[at + 1]));
            this.takeRun(left?.first ?? index);
            this.addRun(left);
            this.addRun(right);
            cell.reduced = false;
            this.size += cell.length + 1;
        }
    }

    /** A cheap bound: false when restoring the pair cannot fit. Notes shrink by at most what the pair's cells would take in notes of their own. */
    mayRestore({ cells }: Pair): boolean {
        const added = cells.reduce((sum, cell) => sum + cell.length - noteOf(runOf(cell)).length, 0);
        return this.size - 1 + added <= this.room;
    }

    render(): string {
        const lines: string[] = [];
        for (let index = 0; index < this.cells.length; index++) {
            const run = this.cells[index].reduced ? this.runs[index] : undefined;
            lines.push(run ? noteOf(run) : renderCell(this.cells[index]));
            if (run) index = run.last;
        }
        return lines.join("\n");
    }

    private sharesRun(left: number, right: number): boolean {
        const a = this.cells[left];
        const b = this.cells[right];
        return Boolean(a?.reduced && b?.reduced) && a.item.segment === b.item.segment;
    }

    private addRun(run: Run | undefined): void {
        if (!run) return;
        this.runs[run.first] = run;
        this.runs[run.last] = run;
        this.size += noteOf(run).length + 1;
    }

    /** Stops counting the note of the run that starts or ends at a cell. */
    private takeRun(index: number): Run | undefined {
        const run = this.runs[index];
        if (run) this.size -= noteOf(run).length + 1;
        return run;
    }
}

/** Changes the level of a cut unit, and restores its pair if needed. Undoes both when the text does not fit. */
function raise(layout: Layout, unit: Unit, level: Level): void {
    const { pair } = unit;
    const squeezed = pair.reduced;
    layout.setLevel(unit, level);
    if (squeezed && layout.mayRestore(pair)) layout.restore(pair);
    if (layout.fits && !pair.reduced) return;
    if (squeezed && !pair.reduced) layout.reduce(pair);
    layout.setLevel(unit, "cut");
}

/** Cuts the entries before the tail to `room` characters. Kept text is unchanged. */
export async function prune(input: PruneInput): Promise<PruneResult> {
    const { transcript, tail, room, prior } = input;
    const { cells, pairs, units } = collect(transcript, tail);
    if (units.length === 0) return { kind: "nothing" };
    await score(units, input);

    const layout = new Layout(cells, room);
    for (const pair of pairs) {
        if (pair.units.length > 0) pair.keep = Math.max(...pair.units.map(({ combined }) => combined));
    }
    const dropped = new Set(pairs.filter(({ keep }) => keep < KEEP_FLOOR));
    for (const pair of dropped) layout.reduce(pair);

    // Sorting is stable, so the oldest of equal pairs comes first.
    for (const pair of pairs.filter((candidate) => !dropped.has(candidate)).sort((a, b) => a.keep - b.keep)) {
        if (layout.fits) break;
        layout.reduce(pair);
    }
    for (const cell of cells) {
        if (layout.fits) break;
        if (cell.item.kind !== "text" || cell.item.body.length <= HEAD) continue;
        const { length } = cell;
        cell.shortened = true;
        const shorter = renderedLength(cell);
        if (shorter < length) layout.update(cell, shorter);
        else cell.shortened = false;
    }
    if (!layout.fits) return { kind: "over-limit" };

    // From here every change is exact and undone when it does not fit, so nothing has to be cut again.
    const ranked = units.filter(({ pair }) => !dropped.has(pair)).reverse().sort((a, b) => b.needed - a.needed);
    for (const unit of ranked) raise(layout, unit, "whole");
    const excerpts = ranked.filter(({ level, part, combined, pair, cell }) => (
        level === "cut" && part && combined >= KEEP_FLOOR && !pair.reduced && sliceText(cell.item.body, part).length > 3 * EXCERPT
    ));
    for (const unit of excerpts.sort((a, b) => b.combined - a.combined)) raise(layout, unit, "excerpt");

    if (units.every(({ level }) => level === "whole") && !cells.some(({ reduced, shortened }) => reduced || shortened)) return { kind: "nothing" };
    const text = layout.render();
    if (text.length > room) return { kind: "over-limit" };
    const cut: Cut = { ...prior };
    for (const { id, part, level, needed, gist } of units) {
        if (part && level === "cut") cut[id] = [needed, gist];
    }
    return { kind: "trimmed", text, cut };
}

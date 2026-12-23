import type { ClassifierChoiceQuestion } from "@earendil-works/pi-ai";
import { inBothOrders, planRequests, type Block, type DecisionRequest, type Outline, type Scores } from "./classifier.ts";
import { supersededParts } from "./superseded.ts";
import { headEnd, itemHeading, itemName, partHeading, sliceText, splitsPair, trimmedEnd, type Item, type Part, type Transcript } from "./transcript.ts";

/** Bodies up to this length are not scored. */
const SMALL = 240;
/** Characters that the beginning of a cut tool input or message keeps. One less when the cut would split a surrogate pair. */
const HEAD = 200;
/** Characters that an excerpt keeps at each end. One less when the cut would split a surrogate pair. */
const EXCERPT = 300;
/** Characters of a message, and of a tool input or output, that its outline keeps. */
const MESSAGE_OUTLINE = 1_000;
const TOOL_OUTLINE = 300;
/**
 * Parts of tool inputs and outputs whose exact text is needed with a lower probability are cut for good.
 * It is close to 0 because sessions differ in scale. Most of the text that nothing needs scores lower in all of them.
 * What only has to be known roughly does not count: that would also restore dead text.
 */
const NEED_FLOOR = 0.02;
/**
 * Tool text worth less per character is not restored once `ENOUGH` is used, although there is room: it would cost tokens on every later turn.
 * Low, because losing needed text is worse than keeping some that is not. An excerpt has to be worth more, because the fact counts for more in a short text.
 */
const MIN_WORTH = { excerpt: 0.3, whole: 0.2 };
/** Share of the room for tool text that is filled whatever the text is worth, so that a session in which all scores are low does not lose everything. */
const ENOUGH = 0.5;
/** Characters of needed exact text that the fact in a part is worth. With less, excerpts are hardly ever chosen. With more, they push out whole parts. */
const FACT = 200;
/** Value of a character in an excerpt, against one in the whole text. */
const PARTIAL = 0.5;
/** Weight of the neighbors' need in the need of a part. Low, so that a needed part among unneeded ones is not lost. */
const JOIN = 0.25;
/** Pairs below this combined probability are only counted in a note, unless a part of them is restored. */
const PAIR_FLOOR = 0.5;

export interface PruneInput {
    transcript: Transcript;
    /** Index in transcript.entries of the first newest entry that stays unchanged. */
    tail: number;
    /** Characters available for the rendered text before the tail. */
    room: number;
    instructions?: string;
    window: number;
    modelId: string;
    ask: (requests: DecisionRequest[]) => Promise<Scores>;
}
export type PruneResult = { kind: "nothing" } | { kind: "over-limit" } | { kind: "trimmed"; text: string };

type Level = "cut" | "excerpt" | "whole";

/** A part of an item that is scored and cut on its own. */
interface Unit {
    id: string;
    cell: Cell;
    part: Part;
    index: number;
    needed: number;
    combined: number;
    level: Level;
}

/** A tool call and its output. A reduced pair is only counted in a note. */
interface Pair {
    cells: Cell[];
    units: Unit[];
    /** Combined probability of the best part, or 1 when nothing is scored. */
    keep: number;
    reduced: boolean;
}

/** One item of the rendered text. */
interface Cell {
    index: number;
    item: Item;
    pair?: Pair;
    /** Empty for a body that is not scored. Otherwise one per part in order. */
    units: Unit[];
    boundaries?: Boundaries;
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
            const cell: Cell = { index: cells.length, item, pair, units: [], reduced: false, length: 0 };
            cells.push(cell);
            pair?.cells.push(cell);
            if (item.kind === "user" || item.body.length <= SMALL) continue;
            cell.units = item.parts.map((part, index) => ({ id: part.id, cell, part, index, needed: 0, combined: 0, level: pair ? "cut" : "whole" }));
            pair?.units.push(...cell.units);
        }
    }
    return { cells, pairs, units: cells.flatMap((cell) => cell.units) };
}

function outlineOf(kind: Item["kind"], text: string): Outline {
    const limit = kind === "call" || kind === "result" ? TOOL_OUTLINE : MESSAGE_OUTLINE;
    return { text: text.length > limit ? `${text.slice(0, headEnd(text, limit))}…` : text, fromUser: kind === "user" };
}

function buildBlocks(transcript: Transcript): Block[] {
    const blocks: Block[] = [];
    for (const { items, hidden } of transcript.entries) {
        if (hidden) continue;
        for (const item of items) {
            const heading = itemHeading(item);
            // One outline stands for all parts of an item.
            const outline = outlineOf(item.kind, heading + item.body);
            if (item.kind === "user") {
                blocks.push({ id: item.id, text: heading + item.body, outline });
                continue;
            }
            for (const [index, part] of item.parts.entries()) {
                const text = (item.parts.length > 1 ? partHeading(part) : "") + sliceText(item.body, part);
                blocks.push(index === 0 ? { id: part.id, text: heading + text, outline } : { id: part.id, text });
            }
        }
    }
    return blocks;
}

function questionFor({ id, cell: { item } }: Unit, instructed: boolean): ClassifierChoiceQuestion {
    let what = itemName(item);
    if (item.parts.length > 1) what = `part ${id} of ${what}`;
    else if (item.kind === "call") what += ` (the text after "[call ${item.id}]")`;
    const instructions = "A coding agent's context is being compacted to save room. Its session is above, oldest first. "
        + `Judge ${what}: once the session continues, how much of it does the agent still need to have in front of it?`
        + (instructed ? " Judge it against the user's request at the top and the session." : "");
    return { type: "choice", instructions, criteria: CRITERIA };
}

/** Stands for a missing score, so that nothing is cut without a judgment while there is room. */
const UNSCORED = { needed: 1, gist: 0 };

/** Fills in the scores of all units. Superseded ones keep a score of 0 without a question, but the requests show them. */
async function score(units: Unit[], { transcript, instructions, window, modelId, ask }: PruneInput): Promise<void> {
    const tag = "what the user asks this compaction to keep in view";
    const head = instructions ? `<${tag}>\n${instructions}\n</${tag}>\n\n` : "";
    const superseded = supersededParts(transcript);
    const asked = units.filter(({ part }) => !superseded.has(part));
    const questions = new Map(asked.map((unit) => [unit.id, { block: unit.id, question: questionFor(unit, Boolean(instructions)) }]));
    const requests = planRequests(modelId, window, head, buildBlocks(transcript), questions);
    const scores = await ask(inBothOrders(requests));
    for (const unit of asked) {
        const { needed, gist } = scores[unit.id] ?? UNSCORED;
        unit.needed = needed;
        unit.combined = Math.min(1, needed + gist);
    }
}

/** Text of a cell: literal strings and exact slices of the body, so that its length is known without building it. */
type Piece = string | { from: number; to: number };

const pieceLength = (pieces: Piece[]) => pieces.reduce((sum, piece) => sum + (typeof piece === "string" ? piece.length : piece.to - piece.from), 0);

/** A run begins before a part when its level changes or either part is an excerpt. */
function startsRun(units: Unit[], index: number): boolean {
    return units[index].level === "excerpt" || units[index].level !== units[index - 1].level;
}

/** What stands around the body of a rendered item. */
function frameOf({ kind, toolName }: Item): [opening: string, closing: string] {
    switch (kind) {
        case "user":
            return ["[user] ", ""];
        case "text":
            return ["[assistant] ", ""];
        case "extension":
            return ["[extension message] ", ""];
        case "branch":
            return ["[summary of a left branch] ", ""];
        case "call":
            return [`[tool_use: ${toolName} `, "]"];
        case "result":
            return ["[tool_result] ", ""];
    }
}

/** The parts from `first` to `last`, which have the same level, with what stands before them. */
function partRun({ item, units }: Cell, first: number, last: number): Piece[] {
    const { body, kind, parts } = item;
    const start = parts[first];
    const end = parts[last];
    const level = units[first]?.level ?? "whole";
    const { from } = start;
    const to = trimmedEnd(body, from, end.to);
    const note = (chars: number) => `[… lines ${start.lines[0]}–${end.lines[1]} omitted (${chars} chars); ${archiveLines([start.archive[0], end.archive[1]])} …]`;
    const prefix = first === 0 ? frameOf(item)[0] : "\n";
    if (level === "whole") return [prefix, { from, to }];
    if (level === "cut") {
        if (first > 0 || kind === "result") return [prefix, note(to - from)];
        // The beginning tells what a call or message is about, such as the path of a written file.
        const head = Math.min(to, headEnd(body, HEAD));
        const rest = `\n${note(to - head)}`;
        return rest.length < to - head ? [prefix, { from, to: head }, rest] : [prefix, { from, to }];
    }
    const omittedFrom = headEnd(body, from + EXCERPT);
    const omittedTo = to - EXCERPT + (splitsPair(body, to - EXCERPT) ? 1 : 0);
    return [prefix, { from, to: omittedFrom }, `\n${note(omittedTo - omittedFrom)}\n`, { from: omittedTo, to }];
}

function piecesOf(cell: Cell): Piece[] {
    const out: Piece[] = [];
    let first = 0;
    for (let index = 1; index < cell.units.length; index++) {
        if (!startsRun(cell.units, index)) continue;
        out.push(...partRun(cell, first, index - 1));
        first = index;
    }
    out.push(...partRun(cell, first, cell.item.parts.length - 1), frameOf(cell.item)[1]);
    return out;
}

function wholeLength({ item }: Cell): number {
    return pieceLength([...frameOf(item), { from: 0, to: trimmedEnd(item.body, 0, item.body.length) }]);
}

/** Initially all parts have the same level. A binary tree stores the first and last internal run start in each span.
 * Only the boundaries immediately before and after a changed part can move. */
class Boundaries {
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
            return (splitLeft ? pieceLength(partRun(cell, left, index - 1)) : 0)
                + pieceLength(partRun(cell, splitLeft ? index : left, splitRight ? index : right - 1))
                + (splitRight ? pieceLength(partRun(cell, index + 1, right - 1)) : 0);
        };
        const before = length();
        unit.level = level;
        this.update(units, index);
        this.update(units, index + 1);
        return length() - before;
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
    /** The size with nothing cut. */
    private full = 0;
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
            this.full += wholeLength(cell) + 1;
        }
    }

    get smaller(): boolean {
        return this.size < this.full;
    }

    /** Characters that are left. Negative when the text does not fit. */
    get free(): number {
        // The last line has no line end.
        return this.room - (this.size - 1);
    }

    get fits(): boolean {
        return this.free >= 0;
    }

    setLevel(unit: Unit, level: Level): void {
        const { cell } = unit;
        if (cell.units.length > 1) {
            cell.boundaries ??= new Boundaries(cell.units.length);
            this.update(cell, cell.length + cell.boundaries.change(unit, level));
        } else {
            unit.level = level;
            this.update(cell, renderedLength(cell));
        }
    }

    private update(cell: Cell, length: number): void {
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
        return added <= this.free;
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

/** Raises the level of a unit, and restores its pair if needed. Undoes both when the text does not fit. */
function raise(layout: Layout, unit: Unit, level: Level): void {
    const { pair } = unit.cell;
    const before = unit.level;
    layout.setLevel(unit, level);
    const squeezed = pair?.reduced ? pair : undefined;
    if (squeezed && layout.mayRestore(squeezed)) layout.restore(squeezed);
    if (layout.fits && !pair?.reduced) return;
    if (squeezed && !squeezed.reduced) layout.reduce(squeezed);
    layout.setLevel(unit, before);
}

/** A possible change of one unit. `worth` is the value it adds per character it adds. */
interface Step {
    unit: Unit;
    level: "excerpt" | "whole";
    worth: number;
}

/**
 * The steps of a cut unit, best first. The value of a text is counted in characters of needed exact text, which is an assumption:
 * - Whole text is worth its length times the need for it, and `FACT` times the probability that at least the fact is needed.
 * - An excerpt is worth the same `FACT`, but its characters count only by `PARTIAL`.
 * So clearly needed text is restored whole at once. Text of which mostly the fact is needed starts as an excerpt and becomes whole if room is left.
 * Costs are lengths of text. The notes and call lines that change with it are left out, because the layout checks the exact size anyway.
 */
function stepsOf(unit: Unit): Step[] {
    const { cell, part, index, combined } = unit;
    const { length } = sliceText(cell.item.body, part);
    // Parts of one output that stand together are worth more than the same amount torn from many.
    const around = [cell.units[index - 1], cell.units[index + 1]].filter(Boolean);
    const need = around.length ? (1 - JOIN) * unit.needed + JOIN * around.reduce((sum, { needed }) => sum + needed, 0) / around.length : unit.needed;
    const fact = FACT * combined;
    const whole: Step = { unit, level: "whole", worth: need + fact / length };
    if (length <= 3 * EXCERPT) return [whole];
    const size = 2 * EXCERPT;
    const excerpt: Step = { unit, level: "excerpt", worth: PARTIAL * need + fact / size };
    if (excerpt.worth <= whole.worth) return [whole, excerpt];
    whole.worth = (whole.worth * length - excerpt.worth * size) / (length - size);
    return [excerpt, whole];
}

/** Whether the text can be fetched again: `read` shows a file on disk. If the file changed, its current text is the one to work with. */
const isRefetchable = ({ cell: { item } }: Unit) => item.kind === "result" && item.toolName === "read";

/**
 * Restores cut units step by step as long as they fit, the most value per character first. Worth is compared in tenths, because repeated requests
 * give scores that differ by about as much. Of about equal steps, those of text that cannot be fetched again come first, then the newest.
 * Tool text stops at `MIN_WORTH`. Messages do not: they are cut only for lack of room.
 */
function fill(layout: Layout, units: Unit[]): void {
    const tenths = ({ worth }: Step) => Math.round(worth * 10);
    const steps = units.filter(({ level }) => level === "cut").reverse().flatMap(stepsOf)
        .sort((a, b) => tenths(b) - tenths(a) || Number(isRefetchable(a.unit)) - Number(isRefetchable(b.unit)));
    const reserve = (1 - ENOUGH) * layout.free;
    for (const { unit, level, worth } of steps) {
        // The excerpt of a unit that is already whole is no gain.
        if (unit.level === "whole") continue;
        if (unit.cell.pair && worth < MIN_WORTH[level] && layout.free <= reserve) continue;
        raise(layout, unit, level);
    }
}

/**
 * Decides what is cut. Returns whether the result fits.
 * Every part stands for itself: one below `NEED_FLOOR` stays cut, whatever the other parts of its call or output score.
 * The best part only decides whether the pair is rendered at all. That costs little more than two short lines, and a restored part brings its call back.
 * Messages hold the reasoning and are small, so they are cut only when all pairs are reduced, and restored first.
 */
function selectParts(layout: Layout, pairs: Pair[], units: Unit[]): boolean {
    for (const pair of pairs) {
        if (pair.units.length > 0) pair.keep = Math.max(...pair.units.map(({ combined }) => combined));
        if (pair.keep < PAIR_FLOOR) layout.reduce(pair);
    }
    // Sorting is stable, so the oldest of equal ones comes first.
    for (const pair of pairs.filter(({ reduced }) => !reduced).sort((a, b) => a.keep - b.keep)) {
        if (layout.fits) break;
        layout.reduce(pair);
    }
    const messages = units.filter(({ cell }) => !cell.pair);
    for (const unit of [...messages].sort((a, b) => a.combined - b.combined)) {
        if (layout.fits) break;
        const { length } = unit.cell;
        layout.setLevel(unit, "cut");
        // The note can be longer than a short last part.
        if (unit.cell.length >= length) layout.setLevel(unit, "whole");
    }
    if (!layout.fits) return false;

    // From here every change is exact and undone when it does not fit, so nothing has to be cut again.
    fill(layout, messages);
    fill(layout, units.filter(({ cell, needed }) => cell.pair && needed >= NEED_FLOOR));
    return true;
}

/** Cuts the entries before the tail to `room` characters. Kept text is unchanged. */
export async function prune(input: PruneInput): Promise<PruneResult> {
    const { cells, pairs, units } = collect(input.transcript, input.tail);
    if (units.length === 0) return { kind: "nothing" };
    await score(units, input);

    const layout = new Layout(cells, input.room);
    if (!selectParts(layout, pairs, units)) return { kind: "over-limit" };
    if (!layout.smaller) return { kind: "nothing" };
    return { kind: "trimmed", text: layout.render() };
}

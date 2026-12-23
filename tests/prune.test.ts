import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";
import type { ClassifierAnswer, ClassifierChoiceAnswer, ClassifierChoiceQuestion, ToolCall } from "@earendil-works/pi-ai";
import type { DecisionRequest, Scores } from "../classifier.ts";
import { prune, type PruneResult } from "../prune.ts";
import { buildArchive, readBranch, type Archive, type Item, type Part, type Transcript } from "../transcript.ts";
import { answers, assertWithinLimits, byUnit, createSession, DECISION_MODEL, lineOf, lines, unitOf, type Decide, type LabelScores, type TestSession, type ToolIds } from "./helpers.ts";

type TranscriptEntry = Transcript["entries"][number];
type Range = (from: number, to?: number) => string;

interface RunOptions {
    tail: string;
    room?: number;
    scores?: Scores;
    decide?: Decide;
    unanswered?: (question: ClassifierChoiceQuestion) => boolean;
    instructions?: string;
    window?: number;
}

interface Run {
    kind: PruneResult["kind"];
    /** Only a trimmed result has a text. */
    text: string;
    archive: string;
    requests: DecisionRequest[];
    readonly units: string[];
}

function questionOf(requests: DecisionRequest[], id: string): ClassifierChoiceQuestion {
    const request: DecisionRequest | undefined = requests.find(({ questions }: DecisionRequest): boolean => id in questions);
    assert.ok(request, `${id} is asked about`);
    return request.questions[id];
}

/** Prunes everything before the `tail` entry with a fake decision model. It gives no score to `unanswered` questions. */
async function run(
    session: TestSession, { tail, room = 1_000_000, scores, decide = byUnit(scores), unanswered = (): boolean => false, instructions, window = 262_144 }: RunOptions,
): Promise<Run> {
    const archive: Archive = buildArchive(session.entries());
    const transcript: Transcript = readBranch(session.branch(), archive);
    const requests: DecisionRequest[] = [];
    const result: PruneResult = await prune({
        transcript, room, instructions, window, modelId: DECISION_MODEL,
        tail: transcript.entries.findIndex(({ entry }: TranscriptEntry): boolean => entry.id === tail),
        async ask(given: DecisionRequest[]): Promise<Scores> {
            requests.push(...given);
            const all: Record<string, ClassifierChoiceAnswer> = Object.assign({}, ...given.map(({ questions }: DecisionRequest): Record<string, ClassifierAnswer> => answers(questions, decide)));
            return Object.fromEntries(Object.entries(all).flatMap(([id, { probabilities }]: [string, ClassifierChoiceAnswer]): [] | [[string, Record<string, number>]] => (unanswered(questionOf(given, id)) ? [] : [[id, probabilities]])));
        },
    });
    return {
        ...(result as PruneResult & { text: string }), archive: archive.text, requests,
        /** The units asked about. Every one is asked about in two orders. */
        get units(): string[] { return [...new Set(requests.flatMap(({ questions }: DecisionRequest): string[] => Object.values(questions).map(unitOf)))]; },
    };
}

const L: Range = (from: number, to: number = from): string => `archive L${from}–${to}`;
/** Archive range of a call with a one-line output: the call line, the output header and the output line. */
const pairRange: (archive: string, ids: ToolIds) => string = (archive: string, { call }: ToolIds): string => {
    const start: number = lineOf(archive, `[call ${call}]`);
    return L(start, start + 2);
};

test("kept pieces are exact, cut pieces leave a line range and unneeded calls become one count", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("Fix the bug");
    const read: ToolIds = session.tool("read", { path: "a.ts" }, lines(60, "KEEP"), { text: "Looking." });
    const listed: ToolIds = session.tool("bash", { command: "ls" }, lines(4, "DEAD-ONE"));
    session.tool("grep", { pattern: "x" }, lines(4, "DEAD-TWO"));
    const tail: string = session.user("next");
    const archive: string = buildArchive(session.entries()).text;
    const expected: string = [
        "[user] Fix the bug",
        "[assistant] Looking.",
        '[tool_use: read {"path":"a.ts"}]',
        `[tool_result] ${lines(20, "KEEP")}`,
        `[… lines 21–40 omitted (2000 chars); ${L(lineOf(archive, "021 KEEP"), lineOf(archive, "040 KEEP"))} …]`,
        lines(20, "KEEP", 41),
        `[… 2 tool calls omitted (bash, grep); ${L(lineOf(archive, `[call ${listed.call}]`), lineOf(archive, "004 DEAD-TWO"))} …]`,
    ].join("\n");
    const scores: Scores = { [`${read.result}.1`]: { needed: 0.9 }, [`${read.result}.2`]: { needed: 0.1, gist: 0.1 }, [`${read.result}.3`]: { needed: 0.8 } };
    const result: Run = await run(session, { tail, room: expected.length, scores });
    assert.equal(result.kind, "trimmed");
    // The plan leaves open whether the removed line end of the piece counts.
    assert.equal(result.text.replace("(1999 chars)", "(2000 chars)"), expected);
});

test("repeated tool names are counted in the note", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const first: ToolIds = session.tool("bash", { command: "one" }, "x".repeat(300));
    session.tool("bash", { command: "two" }, "x".repeat(300));
    session.tool("read", { path: "a" }, "y".repeat(300));
    const { text, archive }: Run = await run(session, { tail: session.user("next") });
    const start: number = lineOf(archive, `[call ${first.call}]`);
    assert.equal(text, `[user] go\n[… 3 tool calls omitted (bash ×2, read); ${L(start, start + 8)} …]`);
});

test("only inputs, outputs and messages longer than 240 characters are scored, never those of the user", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("u".repeat(500));
    const args: (length: number) => { q: string } = (length: number): { q: string } => ({ q: "x".repeat(length - JSON.stringify({ q: "" }).length) });
    session.tool("short", args(240), "o".repeat(240), { text: "t".repeat(240) });
    const spoken: string = session.assistant("t".repeat(241));
    const input: ToolIds = session.tool("input", args(241), "ok");
    const output: ToolIds = session.tool("output", {}, "o".repeat(241));
    const long: ToolIds = session.tool("long", {}, lines(60, "LONG"));
    const { units, requests }: Run = await run(session, { tail: session.user("next") });
    assert.deepEqual(units.sort(), [spoken, input.call, output.result, ...[1, 2, 3].map((n: number): string => `${long.result}.${n}`)].sort());
    const [forward, reversed]: DecisionRequest[] = requests;
    assert.equal(requests.length, 2);
    assert.equal(forward.state, reversed.state);
    assert.deepEqual(Object.keys(forward.questions).reverse(), Object.keys(reversed.questions));
    for (const question of requests.flatMap(({ questions }: DecisionRequest): ClassifierChoiceQuestion[] => Object.values(questions))) assert.deepEqual(Object.keys(question.criteria), ["needed", "gist", "dead"]);
});

test("a needed probability of 0.02 restores a call, and a combined one of 0.5 only shows it", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const below: ToolIds = session.tool("read", { path: "a" }, "a".repeat(300));
    const at: ToolIds = session.tool("grep", { pattern: "b" }, "b".repeat(300));
    const gist: ToolIds = session.tool("bash", { command: "c" }, "c".repeat(300));
    const scores: Scores = { [below.result]: { needed: 0.019, gist: 0.47 }, [at.result]: { needed: 0.02 }, [gist.result]: { needed: 0.019, gist: 0.49 } };
    const { text, archive }: Run = await run(session, { tail: session.user("next"), scores });
    assert.ok(text.includes(`[… 1 tool call omitted (read); ${pairRange(archive, below)} …]`));
    assert.ok(text.includes(`[tool_result] ${"b".repeat(300)}`));
    assert.ok(text.includes('[tool_use: bash {"command":"c"}]\n[tool_result] [… lines 1–1 omitted (300 chars); '));
});

test("the lowest combined score is squeezed before an older more useful call", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    const older: ToolIds = session.tool("read", { path: "a" }, "A".repeat(800));
    const newer: ToolIds = session.tool("grep", { path: "b" }, "B".repeat(800));
    const scores: Scores = { [older.result]: { needed: 0.1, gist: 0.8 }, [newer.result]: { needed: 0.6 } };
    const { text }: Run = await run(session, { tail: session.user("next"), room: 170, scores });
    assert.ok(text.includes('[tool_use: read {"path":"a"}]\n[tool_result] '));
    assert.ok(text.includes("1 tool call omitted (grep)"));
});

test("tool calls are squeezed out before assistant texts are cut", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    const assistant: string = "A".repeat(600);
    const call: ToolIds = session.tool("read", { path: "x".repeat(180) }, "R".repeat(800), { text: assistant });
    const { text }: Run = await run(session, { tail: session.user("next"), room: 750, scores: { [call.result]: { needed: 1 } } });
    assert.ok(text.startsWith(`[assistant] ${assistant}\n[… 1 tool call omitted (read)`));
});

test("the first fitting reduction can follow a larger intermediate note", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    // Unscored calls tie at 1. The first call alone is shorter than its count note.
    const tiny: ToolIds = session.tool("x", {}, "a");
    session.tool("x", {}, "B".repeat(240));
    session.tool("x", {}, "C".repeat(240), { text: "Third." });
    session.user("separate");
    const dead: ToolIds = session.tool("read", {}, "D".repeat(300));
    const tail: string = session.user("next");
    const archive: string = buildArchive(session.entries()).text;
    const start: number = lineOf(archive, `[call ${tiny.call}]`);
    const expected: string = [
        `[… 2 tool calls omitted (x ×2); ${L(start, start + 5)} …]`,
        "[assistant] Third.", "[tool_use: x {}]", `[tool_result] ${"C".repeat(240)}`, "[user] separate",
        `[… 1 tool call omitted (read); ${pairRange(archive, dead)} …]`,
    ].join("\n");
    const { text }: Run = await run(session, { tail, room: expected.length });
    assert.equal(text, expected);
});

test("a call squeezed out for space returns when it fits", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const small: ToolIds = session.tool("read", { path: "a.ts" }, "a".repeat(241), { text: "One." });
    // The unscored 240-character input makes the second call the expensive one.
    const large: ToolIds = session.tool("bash", { command: "b".repeat(226) }, "c".repeat(245), { text: "Two." });
    const tail: string = session.user("next");
    const archive: string = buildArchive(session.entries()).text;
    const expected: string = [
        "[user] go", "[assistant] One.", '[tool_use: read {"path":"a.ts"}]', `[tool_result] ${"a".repeat(241)}`,
        "[assistant] Two.", `[… 1 tool call omitted (bash); ${pairRange(archive, large)} …]`,
    ].join("\n");
    const scores: Scores = { [small.result]: { needed: 0.1, gist: 0.5 }, [large.result]: { needed: 0.9 } };
    const { text }: Run = await run(session, { tail, room: expected.length, scores });
    assert.equal(text, expected);
});

test("combined probabilities are capped at 1, so equal calls are squeezed oldest first", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const older: ToolIds = session.tool("read", { path: "a.ts" }, "a".repeat(500), { text: "One." });
    const newer: ToolIds = session.tool("grep", { path: "b.ts" }, "b".repeat(500), { text: "Two." });
    const tail: string = session.user("next");
    const archive: string = buildArchive(session.entries()).text;
    const output: number = lineOf(archive, "b".repeat(500));
    const expected: string = [
        "[user] go", "[assistant] One.", `[… 1 tool call omitted (read); ${pairRange(archive, older)} …]`,
        "[assistant] Two.", '[tool_use: grep {"path":"b.ts"}]', `[tool_result] [… lines 1–1 omitted (500 chars); ${L(output)} …]`,
    ].join("\n");
    const scores: Scores = { [older.result]: { needed: 0.7, gist: 0.7 }, [newer.result]: { needed: 1 } };
    const { text }: Run = await run(session, { tail, room: expected.length, scores });
    assert.equal(text, expected);
});

test("pieces are kept by exact-text probability, then newest first, until the limit", async (t: TestContext): Promise<void> => {
    const cases: [needed: number[], kept: number][] = [[[0.6, 0.9, 0.7], 1], [[0.8, 0.8, 0.8], 2]];
    for (const [needed, kept] of cases) {
        const session: TestSession = createSession(t);
        session.user("go");
        const outputs: ToolIds[] = ["a", "b", "c"].map((letter: string): ToolIds => session.tool("read", { path: letter }, letter.repeat(900), { text: "Reading." }));
        const scores: Scores = Object.fromEntries(outputs.map(({ result }: ToolIds, index: number): [string, { needed: number }] => [result, { needed: needed[index] }]));
        const { text }: Run = await run(session, { tail: session.user("next"), room: 1_400, scores });
        assert.deepEqual(["a", "b", "c"].map((letter: string): boolean => text.includes(letter.repeat(900))), [0, 1, 2].map((index: number): boolean => index === kept));
        assert.ok(text.length <= 1_400);
    }
});

test("a long output whose gist is needed keeps its first and last 300 characters", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const long: ToolIds = session.tool("read", { path: "a" }, "H".repeat(300) + "M".repeat(600) + "T".repeat(300), { text: "One." });
    const short: ToolIds = session.tool("read", { path: "b" }, "S".repeat(850), { text: "Two." });
    const scores: Scores = { [long.result]: { needed: 0.1, gist: 0.6 }, [short.result]: { needed: 0.1, gist: 0.5 } };
    const { text, archive }: Run = await run(session, { tail: session.user("next"), room: 1_000, scores });
    const line: number = lineOf(archive, "MMM");
    assert.match(text, new RegExp(`\\[tool_result\\] H{300}\\s*\\[… lines 1–1 omitted \\(600 chars\\); ${L(line)} …\\]\\s*T{300}\\n`));
    assert.ok(!text.includes("MM"));
    assert.ok(!text.includes("SS"), "an output of up to 900 characters gets no excerpt");
    assert.ok(text.length <= 1_000);
});

test("competing excerpts are selected by the exact text and the fact they hold", async (t: TestContext): Promise<void> => {
    const fact: { needed: number; gist: number } = { needed: 0.1, gist: 0.8 };
    const cases: [first: LabelScores, second: LabelScores, kept: string][] = [[fact, { needed: 0.1, gist: 0.1 }, "A"], [{ needed: 0.6 }, fact, "A"], [{ needed: 0.1, gist: 0.1 }, fact, "B"]];
    for (const [first, second, kept] of cases) {
        const session: TestSession = createSession(t);
        const outputs: ToolIds[] = ["A", "B"].map((letter: string): ToolIds => session.tool("read", {}, letter.repeat(1_800)));
        const scores: Scores = { [outputs[0].result]: first, [outputs[1].result]: second };
        const { text }: Run = await run(session, { tail: session.user("next"), room: 1_100, scores });
        assert.deepEqual(["A", "B"].filter((letter: string): boolean => text.includes(letter.repeat(300))), [kept]);
        assert.equal(text.split(kept.repeat(300)).length, 3);
        assert.ok(text.includes("1200 chars"));
    }
});

test("an excerpt of a needed fact comes before the whole text of a less useful output, and becomes whole when room is left", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const fact: ToolIds = session.tool("bash", { command: "a" }, "F".repeat(2_000), { text: "One." });
    const other: ToolIds = session.tool("bash", { command: "b" }, "O".repeat(2_000), { text: "Two." });
    const tail: string = session.user("next");
    const scores: Scores = { [fact.result]: { needed: 0.2, gist: 0.7 }, [other.result]: { needed: 0.3 } };
    const at: (room: number) => Promise<string[]> = async (room: number): Promise<string[]> => {
        const { text }: Run = await run(session, { tail, room, scores });
        assert.ok(text.length <= room);
        return ["F", "O"].map((letter: string): string => (text.includes(letter.repeat(2_000)) ? "whole" : text.includes(letter.repeat(300)) ? "excerpt" : "cut"));
    };
    assert.deepEqual(await at(1_100), ["excerpt", "cut"]);
    assert.deepEqual(await at(3_200), ["excerpt", "whole"]);
    assert.equal((await run(session, { tail, room: 5_000, scores })).kind, "nothing");
});

test("clearly needed text is not torn into excerpts to show more outputs", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const outputs: ToolIds[] = ["A", "B", "C"].map((letter: string): ToolIds => session.tool("bash", { command: letter }, letter.repeat(2_000), { text: "Running." }));
    const scores: Scores = Object.fromEntries(outputs.map(({ result }: ToolIds): [string, { needed: number }] => [result, { needed: 0.9 }]));
    const { text }: Run = await run(session, { tail: session.user("next"), room: 2_700, scores });
    assert.ok(text.includes("C".repeat(2_000)) && !/A{300}|B{300}/.test(text));
});

test("a part beside other needed parts of its output comes before an equally needed one that stands alone", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const together: ToolIds = session.tool("bash", { command: "a" }, "ABC".split("").map((letter: string): string => letter.repeat(2_000)).join(""), { text: "One." });
    const alone: ToolIds = session.tool("bash", { command: "b" }, "XYZ".split("").map((letter: string): string => letter.repeat(2_000)).join(""), { text: "Two." });
    const scores: Scores = {
        [`${together.result}.1`]: { needed: 0.9 }, [`${together.result}.2`]: { needed: 0.5 }, [`${together.result}.3`]: { needed: 0.9 },
        [`${alone.result}.2`]: { needed: 0.5 },
    };
    const { text }: Run = await run(session, { tail: session.user("next"), room: 6_700, scores });
    assert.ok(text.includes("ABC".split("").map((letter: string): string => letter.repeat(2_000)).join("")));
    assert.ok(!text.includes("Y".repeat(300)));
    // The neighbors only change the order. They do not bring back a part that is not needed itself.
    const low: Run = await run(session, { tail: session.user("next"), scores: { ...scores, [`${together.result}.2`]: { needed: 0.01 } } });
    assert.ok(!low.text.includes("B".repeat(300)) && low.text.includes("Y".repeat(2_000)));
});

test("the size stays exact through every change, also when an excerpt becomes whole", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const outputs: ToolIds[] = Array.from({ length: 12 }, (_: unknown, index: number): ToolIds => session.tool("bash", { command: `${index}` }, lines(20 + 25 * (index % 5), `OUT${index}`)));
    const tail: string = session.user("next");
    const scores: Scores = Object.fromEntries(outputs.flatMap(({ result }: ToolIds, index: number): [string, { needed: number; gist: number }][] => [result, ...[1, 2, 3, 4, 5, 6].map((n: number): string => `${result}.${n}`)]
        .map((id: string, n: number): [string, { needed: number; gist: number }] => [id, { needed: [0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95][(7 * index + 3 * n) % 10], gist: ((3 * index + 5 * n) % 7) / 10 }])));
    const roomy: number = (await run(session, { tail, scores })).text.length;
    // With exactly the room it takes, the same text must come out. A wrong count would cut more, or go over the limit.
    assert.equal((await run(session, { tail, room: roomy, scores })).text.length, roomy);
    for (let room: number = 3_000; room < roomy; room += 501) {
        const { kind, text }: Run = await run(session, { tail, room, scores });
        assert.equal(kind, "trimmed");
        assert.equal((await run(session, { tail, room: text.length, scores })).kind, "trimmed");
        assert.ok(text.length <= room);
    }
});

/** Outputs of one part each, and which of them are kept with these scores. */
async function keptOf(t: TestContext, needs: LabelScores[], { room, length = 1_900 }: { room: number; length?: number }): Promise<string[]> {
    const session: TestSession = createSession(t);
    session.user("go");
    const outputs: ToolIds[] = needs.map((_: Record<string, number>, index: number): ToolIds => session.tool("bash", { command: `${index}` }, String.fromCharCode(65 + index).repeat(length), { text: "Running." }));
    const scores: Scores = Object.fromEntries(outputs.map(({ result }: ToolIds, index: number): [string, Record<string, number>] => [result, needs[index]]));
    const { text }: Run = await run(session, { tail: session.user("next"), room, scores });
    return needs.map((_: Record<string, number>, index: number): string => {
        const letter: string = String.fromCharCode(65 + index);
        return text.includes(letter.repeat(length)) ? "whole" : text.includes(letter.repeat(300)) ? "excerpt" : "cut";
    });
}

test("tool text of little worth is left out although there is room, once half of the room is used", async (t: TestContext): Promise<void> => {
    const needed: { needed: number } = { needed: 0.9 };
    const low: { needed: number } = { needed: 0.1 };
    assert.deepEqual(await keptOf(t, [needed, needed, needed, low, low], { room: 11_000 }), ["whole", "whole", "whole", "cut", "cut"]);
    assert.deepEqual(await keptOf(t, [needed, needed, needed, { needed: 0.25 }, low], { room: 11_000 }), ["whole", "whole", "whole", "whole", "cut"]);
    // A known fact makes an excerpt worth its room, but not the rest of the text.
    assert.deepEqual(await keptOf(t, [needed, needed, needed, { needed: 0.05, gist: 0.9 }, low], { room: 11_000 }), ["whole", "whole", "whole", "excerpt", "cut"]);
});

test("when all scores are low, the best tool text still fills half of the room", async (t: TestContext): Promise<void> => {
    const needs: { needed: number }[] = [0.03, 0.08, 0.04, 0.09, 0.07, 0.03].map((needed: number): { needed: number } => ({ needed }));
    assert.deepEqual(await keptOf(t, needs, { room: 9_000 }), ["cut", "whole", "cut", "whole", "whole", "cut"]);
});

test("a message comes back whatever it is worth when there is room for it", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.assistant("A".repeat(450));
    const large: string = session.assistant("B".repeat(2_500));
    session.tool("bash", {}, "d".repeat(300));
    // The excerpt of the large message takes more than half of what the cuts leave over.
    const { text }: Run = await run(session, { tail: session.user("next"), room: 1_250, scores: { [large]: { needed: 0.5 } } });
    assert.ok(text.includes("A".repeat(450)) && !text.includes("B".repeat(2_500)));
});

test("a cut tool input keeps its first 200 characters", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const args: { content: string } = { content: "W".repeat(1_000) };
    const write: ToolIds = session.tool("write", args, "ok", { text: "Writing." });
    const { text, archive }: Run = await run(session, { tail: session.user("next"), room: 700, scores: { [write.call]: { needed: 0.1, gist: 0.6 } } });
    const body: string = JSON.stringify(args);
    assert.ok(text.includes(`[tool_use: write ${body.slice(0, 200)}\n[… lines 1–1 omitted (${body.length - 200} chars); ${L(lineOf(archive, `[call ${write.call}]`))} …]]\n[tool_result] ok`));
});

test("cuts never split a surrogate pair and their notes count what is left out", async (t: TestContext): Promise<void> => {
    const pairs: string = "😀".repeat(1_000);
    const scored: { needed: number; gist: number } = { needed: 0.1, gist: 0.6 };

    const excerpted: TestSession = createSession(t);
    const output: string = `x${pairs}y`;
    const read: ToolIds = excerpted.tool("read", {}, output);
    const excerpt: Run = await run(excerpted, { tail: excerpted.user("next"), room: 800, scores: { [read.result]: scored } });
    const note: string = `[… lines 1–1 omitted (${output.length - 598} chars); ${L(lineOf(excerpt.archive, output))} …]`;
    assert.ok(excerpt.text.endsWith(`[tool_result] ${output.slice(0, 299)}\n${note}\n${output.slice(-299)}`));

    const written: TestSession = createSession(t);
    const args: { pp: string } = { pp: pairs };
    const write: ToolIds = written.tool("write", args, "ok");
    const body: string = JSON.stringify(args);
    const input: Run = await run(written, { tail: written.user("next"), room: 600, scores: { [write.call]: scored } });
    assert.ok(input.text.includes(`[tool_use: write ${body.slice(0, 199)}\n[… lines 1–1 omitted (${body.length - 199} chars); `));

    const spoken: TestSession = createSession(t);
    spoken.assistant(`x${pairs}`);
    spoken.tool("bash", {}, "d".repeat(300));
    const { text }: Run = await run(spoken, { tail: spoken.user("next"), room: 500 });
    assert.ok(text.startsWith(`[assistant] x${"😀".repeat(99)}\n[… lines 1–1 omitted (1802 chars); `));
    for (const result of [excerpt.text, input.text, text]) assert.ok(result.isWellFormed());
});

test("a kept piece next to a cut one ends in a whole character, in the text and in the request", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    const output: string = `x${"😀".repeat(3_000)}`;
    const { result }: ToolIds = session.tool("read", {}, output);
    const scores: Scores = { [`${result}.1`]: { needed: 0.9 }, [`${result}.3`]: { needed: 0.8 } };
    const { text, requests }: Run = await run(session, { tail: session.user("next"), room: 4_200, scores });
    assert.ok(text.includes(`[tool_result] ${output.slice(0, 1_999)}\n[… `));
    assert.ok(text.includes(` …]\n${output.slice(3_999, 5_999)}`));
    assert.ok(text.isWellFormed());
    for (const { state } of requests) assert.ok(state.isWellFormed());
});

test("a result over the limit is reported and user messages are never cut", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("u".repeat(2_000));
    session.tool("bash", { command: "ls" }, "d".repeat(300));
    const tail: string = session.user("next");
    assert.equal((await run(session, { tail, room: 1_900 })).kind, "over-limit");
    assert.ok((await run(session, { tail, room: 2_200 })).text.startsWith(`[user] ${"u".repeat(2_000)}\n`));
});

test("nothing is reported when no piece is cut or nothing can be scored", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    session.tool("read", { path: "a" }, "short");
    const unscored: Run = await run(session, { tail: session.user("next") });
    assert.equal(unscored.kind, "nothing");
    assert.equal(unscored.requests.length, 0);
    session.tool("read", { path: "b" }, "b".repeat(300));
    const kept: Run = await run(session, { tail: session.user("last"), decide: (): { needed: number } => ({ needed: 1 }) });
    assert.equal(kept.kind, "nothing");
    assert.equal(kept.requests.length, 2);
});

test("the parts of an input are kept, excerpted and cut on their own", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const args: { path: string; content: string } = { path: "a.ts", content: "ABCDE".split("").map((letter: string): string => letter.repeat(2_000)).join("") };
    const body: string = JSON.stringify(args);
    const write: ToolIds = session.tool("write", args, "ok");
    const tail: string = session.user("next");
    const line: string = L(lineOf(buildArchive(session.entries()).text, `[call ${write.call}]`));
    const note: (chars: number) => string = (chars: number): string => `[… lines 1–1 omitted (${chars} chars); ${line} …]`;
    const expected: string = [
        `[user] go\n[tool_use: write ${body.slice(0, 200)}`, note(1_800),
        body.slice(2_000, 4_000),
        body.slice(4_000, 4_300), note(1_400), body.slice(5_700, 6_000),
        `${note(body.length - 6_000)}]`, "[tool_result] ok",
    ].join("\n");
    const scores: Scores = { [`${write.call}.2`]: { needed: 0.9 }, [`${write.call}.3`]: { needed: 0.3, gist: 0.3 }, [`${write.call}.5`]: { needed: 0.4 } };
    const { text, units }: Run = await run(session, { tail, room: expected.length, scores });
    assert.deepEqual(units, [1, 2, 3, 4, 5, 6].map((n: number): string => `${write.call}.${n}`));
    assert.equal(text, expected);
    assert.ok(!(await run(session, { tail, room: expected.length - 1, scores })).text.includes(note(1_400)));
});

test("a part whose exact text is not needed stays cut beside a needed part while space remains", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    const args: { content: string } = { content: "W".repeat(500) };
    const other: { command: string } = { command: "C".repeat(500) };
    const wrote: ToolIds = session.tool("write", args, "A".repeat(600));
    const ran: ToolIds = session.tool("bash", other, "B".repeat(600));
    const read: ToolIds = session.tool("read", {}, lines(60, "READ"));
    const scores: Scores = { [wrote.call]: { needed: 0.6 }, [wrote.result]: { needed: 0.01, gist: 0.9 }, [ran.result]: { needed: 0.1 }, [`${read.result}.2`]: { needed: 1 }, [`${read.result}.3`]: { needed: 0.01, gist: 0.2 } };
    const { text }: Run = await run(session, { tail: session.user("next"), scores });
    const body: string = JSON.stringify(args);
    const command: string = JSON.stringify(other);
    assert.ok(text.includes(`[tool_use: write ${body}]\n[tool_result] [… lines 1–1 omitted (600 chars); `));
    assert.ok(text.includes(`[tool_use: bash ${command.slice(0, 200)}\n[… lines 1–1 omitted (${command.length - 200} chars); `));
    assert.ok(text.includes(`[tool_result] ${"B".repeat(600)}\n[tool_use: read {}]`));
    assert.ok(text.includes(lines(20, "READ", 21)) && !text.includes("001 READ") && !text.includes("041 READ"));
});

test("a cut that saves nothing is not made", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    const args: { q: string } = { q: "x".repeat(235) };
    const call: ToolIds = session.tool("bash", args, "y".repeat(300));
    assert.equal((await run(session, { tail: session.user("next"), scores: { [call.result]: { needed: 1 } } })).kind, "nothing");
    const spoken: TestSession = createSession(t);
    spoken.assistant("s".repeat(245));
    spoken.tool("bash", {}, "d".repeat(300));
    const tail: string = spoken.user("next");
    assert.ok((await run(spoken, { tail })).text.startsWith(`[assistant] ${"s".repeat(245)}\n`));
    assert.equal((await run(spoken, { tail, room: 300 })).kind, "over-limit");
});

test("assistant texts are cut by score, lowest first, and only as far as needed", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const early: string = session.assistant("A".repeat(1_000));
    const middle: string = session.assistant(lines(60, "MIDDLE"));
    const late: string = session.assistant("C".repeat(1_000));
    const dead: ToolIds = session.tool("bash", { command: "ls" }, "d".repeat(300));
    const tail: string = session.user("next");
    const archive: string = buildArchive(session.entries()).text;
    const at: (text: string) => number = (text: string): number => lineOf(archive, text);
    const expected: string = [
        "[user] go", `[assistant] ${"A".repeat(1_000)}`,
        `[assistant] ${lines(20, "MIDDLE")}`,
        `[… lines 21–40 omitted (1999 chars); ${L(at("021 MIDDLE"), at("040 MIDDLE"))} …]`,
        lines(20, "MIDDLE", 41),
        `[assistant] ${"C".repeat(200)}`, `[… lines 1–1 omitted (800 chars); ${L(at("CCC"))} …]`,
        `[… 1 tool call omitted (bash); ${pairRange(archive, dead)} …]`,
    ].join("\n");
    const scores: Scores = { [early]: { needed: 0.4 }, [`${middle}.1`]: { needed: 0.3 }, [`${middle}.2`]: { needed: 0.1 }, [`${middle}.3`]: { gist: 0.3 }, [late]: { needed: 0.2 } };
    assert.equal((await run(session, { tail, room: expected.length, scores })).text, expected);
    const { text }: Run = await run(session, { tail, scores });
    for (const kept of ["A".repeat(1_000), lines(60, "MIDDLE"), "C".repeat(1_000)]) assert.ok(text.includes(kept), "without a need for space no score cuts a message");
});

test("a cut message gets space back before a tool output with a higher score", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    const large: string = session.assistant("L".repeat(2_500));
    const small: string = session.assistant("S".repeat(1_000));
    const read: ToolIds = session.tool("read", {}, "R".repeat(900));
    const scores: Scores = { [large]: { needed: 0.3 }, [small]: { needed: 0.2 }, [read.result]: { needed: 1 } };
    // Both messages have to be cut. The space that this leaves over goes to excerpts of them.
    const { text }: Run = await run(session, { tail: session.user("next"), room: 1_600, scores });
    for (const letter of ["L", "S"]) assert.equal(text.split(letter.repeat(300)).length, 3, `${letter} is an excerpt`);
    assert.ok(!text.includes("R".repeat(300)));
});

test("extension messages and branch summaries are labeled, scored and cut like assistant texts, user messages are not", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("U".repeat(1_000));
    const extension: string = session.custom("notes", "E".repeat(1_000));
    const branch: string = session.manager.branchWithSummary(session.manager.getLeafId(), "B".repeat(1_000));
    const tail: string = session.user("next");
    const { text, units, requests, archive }: Run = await run(session, { tail, room: 1_700 });
    assert.deepEqual(units, [extension, branch]);
    const note: (body: string) => string = (body: string): string => `[… lines 1–1 omitted (800 chars); ${L(lineOf(archive, body))} …]`;
    assert.equal(text, [
        `[user] ${"U".repeat(1_000)}`, `[extension message] ${"E".repeat(200)}`, note("EEE"), `[summary of a left branch] ${"B".repeat(200)}`, note("BBB"),
    ].join("\n"));
    assert.ok(requests[0].state.includes(`[extension message ${extension}] EEE`));
    assert.ok(requests[0].state.includes(`[summary of a left branch ${branch}]\nBBB`));
    assert.equal((await run(session, { tail })).kind, "nothing");
});

test("a piece without a score takes space before pieces with one", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const older: ToolIds = session.tool("read", { path: "a" }, "A".repeat(2_000));
    const newer: ToolIds = session.tool("read", { path: "b" }, "B".repeat(2_000));
    const options: { tail: string; room: number; scores: Scores } = { tail: session.user("next"), room: 2_500, scores: { [older.result]: { needed: 0.6 }, [newer.result]: { needed: 0.9 } } };
    const scored: Run = await run(session, options);
    assert.ok(scored.text.includes("B".repeat(2_000)) && !scored.text.includes("A".repeat(2_000)));
    const partly: Run = await run(session, { ...options, unanswered: (question: ClassifierChoiceQuestion): boolean => unitOf(question) === older.result });
    assert.ok(partly.text.includes("A".repeat(2_000)) && !partly.text.includes("B".repeat(2_000)));
});

test("superseded text is cut without a question but stays in the request", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const older: ToolIds = session.tool("bash", { command: "cat a" }, "A".repeat(300));
    const newer: ToolIds = session.tool("bash", { command: "cat a b" }, `${"A".repeat(300)}\n${"B".repeat(300)}`);
    const { text, units, requests, archive }: Run = await run(session, { tail: session.user("next"), decide: (): { needed: number } => ({ needed: 1 }) });
    assert.deepEqual(units, [newer.result]);
    assert.ok(requests[0].state.includes(`[output ${older.result}] bash\n${"A".repeat(300)}`));
    assert.ok(text.startsWith(`[user] go\n[… 1 tool call omitted (bash); ${pairRange(archive, older)} …]\n[tool_use: bash`));
    assert.ok(text.includes("B".repeat(300)));
});

test("copies of text in the unchanged tail are cut without any request", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    session.tool("read", { path: "a" }, "A".repeat(300));
    const tail: string = session.user("next");
    session.tool("read", { path: "a" }, "A".repeat(300));
    const { text, requests }: Run = await run(session, { tail });
    assert.equal(requests.length, 0);
    assert.match(text, /^\[user\] go\n\[… 1 tool call omitted \(read\); .* …\]$/);
});

test("of about equally needed outputs a file read gives way to one that cannot be fetched again", async (t: TestContext): Promise<void> => {
    const cases: [needed: number, kept: string][] = [[0.93, "F"], [0.8, "R"]];
    for (const [needed, kept] of cases) {
        const session: TestSession = createSession(t);
        session.user("go");
        const failure: ToolIds = session.tool("bash", { command: "npm test" }, "F".repeat(900), { text: "One." });
        const read: ToolIds = session.tool("read", { path: "a" }, "R".repeat(900), { text: "Two." });
        const scores: Scores = { [failure.result]: { needed }, [read.result]: { needed: 0.94 } };
        const { text }: Run = await run(session, { tail: session.user("next"), room: 1_300, scores });
        assert.deepEqual(["F", "R"].filter((letter: string): boolean => text.includes(letter.repeat(900))), [kept]);
    }
});

test("/compact instructions are read by the decision model but never added to the text", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    session.tool("read", { path: "a" }, "a".repeat(300));
    const tail: string = session.user("next");
    const { text, requests }: Run = await run(session, { tail, instructions: "Keep the AUTH findings." });
    const tag: string = "what the user asks this compaction to keep in view";
    assert.ok(requests[0].state.startsWith(`<${tag}>\nKeep the AUTH findings.\n</${tag}>\n\n`));
    for (const { instructions } of Object.values(requests[0].questions)) assert.ok(instructions.endsWith(" Judge it against the user's request at the top and the session."));
    assert.ok(!text.includes("AUTH"));
    assert.ok(!(await run(session, { tail })).requests[0].state.includes(tag));
});

test("every request of a split session shows the user's goal and the later session around its own part", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("GOAL: fix the login bug.");
    const reads: ToolIds[] = Array.from({ length: 30 }, (_: unknown, index: number): ToolIds => session.tool("read", { path: `file${index}.ts` }, lines(20, `OUTPUT${index}`), { text: `FINDING ${index}.` }));
    session.tool("edit", { path: "login.ts" }, "edited", { text: "LATEST WORK." });
    const tail: string = session.user("CURRENT request.");
    const window: number = 16_000;
    const { requests, units }: Run = await run(session, { tail, window });
    assertWithinLimits(requests, window);
    assert.ok(requests.length > 1);
    assert.deepEqual(units.sort(), reads.map(({ result }: ToolIds): string => result).sort());
    for (const { state, questions } of requests) {
        const asked: number[] = Object.values(questions).map((question: ClassifierChoiceQuestion): number => reads.findIndex(({ result }: ToolIds): boolean => result === unitOf(question)));
        const own: number[] = asked.map((index: number): number => state.indexOf(lines(20, `OUTPUT${index}`)));
        assert.ok(own.every((at: number): boolean => at >= 0), "the evidence is complete");
        const goal: number = state.indexOf("GOAL: fix the login bug.");
        assert.ok(goal >= 0 && goal < Math.min(...own));
        for (const text of ["LATEST WORK.", "CURRENT request."]) {
            assert.ok(state.lastIndexOf(text) > Math.max(...own), text);
            assert.equal(state.split(text).length, 2, `${text} is shown once`);
        }
    }
});

test("harness lines are left out and do not end a note", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const first: ToolIds = session.tool("read", { path: "a" }, "a".repeat(300));
    session.custom("harness", "[harness] status");
    session.tool("bash", { command: "ls" }, "b".repeat(300));
    session.custom("notes", "from an extension");
    const { text, requests, archive }: Run = await run(session, { tail: session.user("next") });
    const start: number = lineOf(archive, `[call ${first.call}]`);
    // The range runs over the harness line between the two calls.
    assert.equal(text, `[user] go\n[… 2 tool calls omitted (read, bash); ${L(start, start + 6)} …]\n[extension message] from an extension`);
    assert.ok(!requests[0].state.includes("[harness]"));
    assert.ok(requests[0].state.includes("from an extension"));
});

test("a note never spans archive lines of another branch", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const first: ToolIds = session.tool("read", { path: "a" }, "a".repeat(300));
    session.user("foreign one");
    session.manager.branch(first.result);
    const second: ToolIds = session.tool("grep", { pattern: "b" }, "b".repeat(300));
    const { text, requests, archive }: Run = await run(session, { tail: session.user("next") });
    assert.equal(text, `[user] go\n[… 1 tool call omitted (read); ${pairRange(archive, first)} …]\n[… 1 tool call omitted (grep); ${pairRange(archive, second)} …]`);
    assert.ok(!requests[0].state.includes("foreign"));
});

test("a call and its output on both sides of another branch get separate notes", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const assistant: string = session.assistant([{ type: "toolCall", id: "split", name: "read", arguments: { path: "a" } }], { stopReason: "toolUse" });
    session.user("foreign");
    session.manager.branch(assistant);
    const result: string = session.result("split", "read", "a".repeat(300));
    const { text, archive }: Run = await run(session, { tail: session.user("next") });
    const output: number = lineOf(archive, `[output ${result}]`);
    assert.equal(text, `[user] go\n[… 1 tool call omitted (read); ${L(lineOf(archive, `[call ${assistant}.c1]`))} …]\n[… output of 1 tool call omitted (read); ${L(output, output + 1)} …]`);
});

test("a ! command is rendered as a tool call", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const bash: string = session.bash("npm test", "e".repeat(300), { exitCode: 1 });
    session.tool("read", { path: "a" }, "a".repeat(300));
    const { text }: Run = await run(session, { tail: session.user("next"), scores: { [bash]: { needed: 1 } } });
    assert.ok(text.includes(`[tool_use: user_bash {"command":"npm test"}]\n[tool_result] ${"e".repeat(300)}\nCommand exited with code 1\n`));
});

test("a mixed note counts only outputs whose calls are outside its range", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    const calls: ToolCall[] = ["read", "write", "grep", "read"].map((name: string, index: number): ToolCall => ({ type: "toolCall", id: `c${index}`, name, arguments: {} }));
    session.assistant(calls);
    const results: string[] = [0, 3, 1, 2].map((i: number): string => session.result(calls[i].id, calls[i].name, String(i).repeat(300)));
    const expected: string = [
        `[… 1 tool call omitted (read); ${L(1)} …]`,
        "[tool_use: write {}]",
        `[… 2 tool calls omitted (grep, read); output of 1 tool call omitted (read); ${L(3, 8)} …]`,
        `[tool_result] ${"1".repeat(300)}`,
        `[… output of 1 tool call omitted (grep); ${L(11, 12)} …]`,
    ].join("\n");
    const options: { tail: string; scores: Scores } = { tail: session.user("next"), scores: { [results[2]]: { needed: 1 } } };
    assert.equal((await run(session, { ...options, room: expected.length })).text, expected);
    assert.ok(!(await run(session, { ...options, room: expected.length - 1 })).text.includes("1".repeat(300)));
});

test("selecting alternating parts does not rescan every output run per change", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    const { result }: ToolIds = session.tool("read", {}, "x".repeat(400_000));
    const transcript: Transcript = readBranch(session.branch(), buildArchive(session.entries()));
    const item: Item | undefined = transcript.entries.at(-1)?.items[0];
    assert.ok(item);
    let reads: number = 0;
    const scores: Scores = Object.fromEntries(item.parts.map(({ id }: Part, index: number): [string, { needed: number; gist: number }] => [id, { needed: index % 2, gist: 0 }]));
    item.parts = new Proxy(item.parts, {
        get(parts: Part[], key: string | symbol): unknown {
            if (typeof key === "string" && /^\d+$/.test(key)) reads++;
            return Reflect.get(parts, key);
        },
    });
    const outcome: PruneResult = await prune({ transcript, tail: 2, room: 207_000, modelId: DECISION_MODEL, window: 262_144, ask: async (): Promise<Scores> => scores });
    assert.ok(outcome.kind === "trimmed");
    assert.ok(outcome.text.includes("2000 chars") && outcome.text.length <= 207_000);
    assert.ok(reads < 100 * item.parts.length, `${reads} accesses for ${result}`);
});

import assert from "node:assert/strict";
import test from "node:test";
import { prune } from "../prune.ts";
import { buildArchive, readBranch } from "../transcript.ts";
import { answers, assertWithinLimits, byUnit, createSession, DECISION_MODEL, lineOf, lines, unitOf } from "./helpers.mjs";

const questionOf = (requests, id) => requests.find(({ questions }) => id in questions).questions[id];

/** Prunes everything before the `tail` entry with a fake decision model. It gives no score to `unanswered` questions. */
async function run(session, { tail, room = 1_000_000, scores, decide = byUnit(scores), unanswered = () => false, instructions, window = 262_144 }) {
    const archive = buildArchive(session.entries());
    const transcript = readBranch(session.branch(), archive);
    const requests = [];
    const result = await prune({
        transcript, room, instructions, window, modelId: DECISION_MODEL,
        tail: transcript.entries.findIndex(({ entry }) => entry.id === tail),
        async ask(given) {
            requests.push(...given);
            const all = Object.assign({}, ...given.map(({ questions }) => answers(questions, decide)));
            return Object.fromEntries(Object.entries(all).flatMap(([id, { probabilities }]) => (unanswered(questionOf(given, id)) ? [] : [[id, probabilities]])));
        },
    });
    return {
        ...result, archive: archive.text, requests,
        /** The units asked about. Every one is asked about in two orders. */
        get units() { return [...new Set(requests.flatMap(({ questions }) => Object.values(questions).map(unitOf)))]; },
    };
}

const L = (from, to = from) => `archive L${from}–${to}`;
/** Archive range of a call with a one-line output: the call line, the output header and the output line. */
const pairRange = (archive, { call }) => {
    const start = lineOf(archive, `[call ${call}]`);
    return L(start, start + 2);
};

test("kept pieces are exact, cut pieces leave a line range and unneeded calls become one count", async (t) => {
    const session = createSession(t);
    session.user("Fix the bug");
    const read = session.tool("read", { path: "a.ts" }, lines(60, "KEEP"), { text: "Looking." });
    const listed = session.tool("bash", { command: "ls" }, lines(4, "DEAD-ONE"));
    session.tool("grep", { pattern: "x" }, lines(4, "DEAD-TWO"));
    const tail = session.user("next");
    const archive = buildArchive(session.entries()).text;
    const expected = [
        "[user] Fix the bug",
        "[assistant] Looking.",
        '[tool_use: read {"path":"a.ts"}]',
        `[tool_result] ${lines(20, "KEEP")}`,
        `[… lines 21–40 omitted (2000 chars); ${L(lineOf(archive, "021 KEEP"), lineOf(archive, "040 KEEP"))} …]`,
        lines(20, "KEEP", 41),
        `[… 2 tool calls omitted (bash, grep); ${L(lineOf(archive, `[call ${listed.call}]`), lineOf(archive, "004 DEAD-TWO"))} …]`,
    ].join("\n");
    const scores = { [`${read.result}.1`]: { needed: 0.9 }, [`${read.result}.2`]: { needed: 0.1, gist: 0.1 }, [`${read.result}.3`]: { needed: 0.8 } };
    const result = await run(session, { tail, room: expected.length, scores });
    assert.equal(result.kind, "trimmed");
    // The plan leaves open whether the removed line end of the piece counts.
    assert.equal(result.text.replace("(1999 chars)", "(2000 chars)"), expected);
});

test("repeated tool names are counted in the note", async (t) => {
    const session = createSession(t);
    session.user("go");
    const first = session.tool("bash", { command: "one" }, "x".repeat(300));
    session.tool("bash", { command: "two" }, "x".repeat(300));
    session.tool("read", { path: "a" }, "y".repeat(300));
    const { text, archive } = await run(session, { tail: session.user("next") });
    const start = lineOf(archive, `[call ${first.call}]`);
    assert.equal(text, `[user] go\n[… 3 tool calls omitted (bash ×2, read); ${L(start, start + 8)} …]`);
});

test("only inputs, outputs and messages longer than 240 characters are scored, never those of the user", async (t) => {
    const session = createSession(t);
    session.user("u".repeat(500));
    const args = (length) => ({ q: "x".repeat(length - JSON.stringify({ q: "" }).length) });
    session.tool("short", args(240), "o".repeat(240), { text: "t".repeat(240) });
    const spoken = session.assistant("t".repeat(241));
    const input = session.tool("input", args(241), "ok");
    const output = session.tool("output", {}, "o".repeat(241));
    const long = session.tool("long", {}, lines(60, "LONG"));
    const { units, requests } = await run(session, { tail: session.user("next") });
    assert.deepEqual(units.sort(), [spoken, input.call, output.result, ...[1, 2, 3].map((n) => `${long.result}.${n}`)].sort());
    const [forward, reversed] = requests;
    assert.equal(requests.length, 2);
    assert.equal(forward.state, reversed.state);
    assert.deepEqual(Object.keys(forward.questions).reverse(), Object.keys(reversed.questions));
    for (const question of requests.flatMap(({ questions }) => Object.values(questions))) assert.deepEqual(Object.keys(question.criteria), ["needed", "gist", "dead"]);
});

test("a needed probability of 0.02 restores a call, and a combined one of 0.5 only shows it", async (t) => {
    const session = createSession(t);
    session.user("go");
    const below = session.tool("read", { path: "a" }, "a".repeat(300));
    const at = session.tool("grep", { pattern: "b" }, "b".repeat(300));
    const gist = session.tool("bash", { command: "c" }, "c".repeat(300));
    const scores = { [below.result]: { needed: 0.019, gist: 0.47 }, [at.result]: { needed: 0.02 }, [gist.result]: { needed: 0.019, gist: 0.49 } };
    const { text, archive } = await run(session, { tail: session.user("next"), scores });
    assert.ok(text.includes(`[… 1 tool call omitted (read); ${pairRange(archive, below)} …]`));
    assert.ok(text.includes(`[tool_result] ${"b".repeat(300)}`));
    assert.ok(text.includes('[tool_use: bash {"command":"c"}]\n[tool_result] [… lines 1–1 omitted (300 chars); '));
});

test("the lowest combined score is squeezed before an older more useful call", async (t) => {
    const session = createSession(t);
    const older = session.tool("read", { path: "a" }, "A".repeat(800));
    const newer = session.tool("grep", { path: "b" }, "B".repeat(800));
    const scores = { [older.result]: { needed: 0.1, gist: 0.8 }, [newer.result]: { needed: 0.6 } };
    const { text } = await run(session, { tail: session.user("next"), room: 170, scores });
    assert.ok(text.includes('[tool_use: read {"path":"a"}]\n[tool_result] '));
    assert.ok(text.includes("1 tool call omitted (grep)"));
});

test("tool calls are squeezed out before assistant texts are cut", async (t) => {
    const session = createSession(t);
    const assistant = "A".repeat(600);
    const call = session.tool("read", { path: "x".repeat(180) }, "R".repeat(800), { text: assistant });
    const { text } = await run(session, { tail: session.user("next"), room: 750, scores: { [call.result]: { needed: 1 } } });
    assert.ok(text.startsWith(`[assistant] ${assistant}\n[… 1 tool call omitted (read)`));
});

test("the first fitting reduction can follow a larger intermediate note", async (t) => {
    const session = createSession(t);
    // Unscored calls tie at 1. The first call alone is shorter than its count note.
    const tiny = session.tool("x", {}, "a");
    session.tool("x", {}, "B".repeat(240));
    session.tool("x", {}, "C".repeat(240), { text: "Third." });
    session.user("separate");
    const dead = session.tool("read", {}, "D".repeat(300));
    const tail = session.user("next");
    const archive = buildArchive(session.entries()).text;
    const start = lineOf(archive, `[call ${tiny.call}]`);
    const expected = [
        `[… 2 tool calls omitted (x ×2); ${L(start, start + 5)} …]`,
        "[assistant] Third.", "[tool_use: x {}]", `[tool_result] ${"C".repeat(240)}`, "[user] separate",
        `[… 1 tool call omitted (read); ${pairRange(archive, dead)} …]`,
    ].join("\n");
    const { text } = await run(session, { tail, room: expected.length });
    assert.equal(text, expected);
});

test("a call squeezed out for space returns when it fits", async (t) => {
    const session = createSession(t);
    session.user("go");
    const small = session.tool("read", { path: "a.ts" }, "a".repeat(241), { text: "One." });
    // The unscored 240-character input makes the second call the expensive one.
    const large = session.tool("bash", { command: "b".repeat(226) }, "c".repeat(245), { text: "Two." });
    const tail = session.user("next");
    const archive = buildArchive(session.entries()).text;
    const expected = [
        "[user] go", "[assistant] One.", '[tool_use: read {"path":"a.ts"}]', `[tool_result] ${"a".repeat(241)}`,
        "[assistant] Two.", `[… 1 tool call omitted (bash); ${pairRange(archive, large)} …]`,
    ].join("\n");
    const scores = { [small.result]: { needed: 0.1, gist: 0.5 }, [large.result]: { needed: 0.9 } };
    const { text } = await run(session, { tail, room: expected.length, scores });
    assert.equal(text, expected);
});

test("combined probabilities are capped at 1, so equal calls are squeezed oldest first", async (t) => {
    const session = createSession(t);
    session.user("go");
    const older = session.tool("read", { path: "a.ts" }, "a".repeat(500), { text: "One." });
    const newer = session.tool("grep", { path: "b.ts" }, "b".repeat(500), { text: "Two." });
    const tail = session.user("next");
    const archive = buildArchive(session.entries()).text;
    const output = lineOf(archive, "b".repeat(500));
    const expected = [
        "[user] go", "[assistant] One.", `[… 1 tool call omitted (read); ${pairRange(archive, older)} …]`,
        "[assistant] Two.", '[tool_use: grep {"path":"b.ts"}]', `[tool_result] [… lines 1–1 omitted (500 chars); ${L(output)} …]`,
    ].join("\n");
    const scores = { [older.result]: { needed: 0.7, gist: 0.7 }, [newer.result]: { needed: 1 } };
    const { text } = await run(session, { tail, room: expected.length, scores });
    assert.equal(text, expected);
});

test("pieces are kept by exact-text probability, then newest first, until the limit", async (t) => {
    for (const [needed, kept] of [[[0.6, 0.9, 0.7], 1], [[0.8, 0.8, 0.8], 2]]) {
        const session = createSession(t);
        session.user("go");
        const outputs = ["a", "b", "c"].map((letter) => session.tool("read", { path: letter }, letter.repeat(900), { text: "Reading." }));
        const scores = Object.fromEntries(outputs.map(({ result }, index) => [result, { needed: needed[index] }]));
        const { text } = await run(session, { tail: session.user("next"), room: 1_400, scores });
        assert.deepEqual(["a", "b", "c"].map((letter) => text.includes(letter.repeat(900))), [0, 1, 2].map((index) => index === kept));
        assert.ok(text.length <= 1_400);
    }
});

test("a long output whose gist is needed keeps its first and last 300 characters", async (t) => {
    const session = createSession(t);
    session.user("go");
    const long = session.tool("read", { path: "a" }, "H".repeat(300) + "M".repeat(600) + "T".repeat(300), { text: "One." });
    const short = session.tool("read", { path: "b" }, "S".repeat(850), { text: "Two." });
    const scores = { [long.result]: { needed: 0.1, gist: 0.6 }, [short.result]: { needed: 0.1, gist: 0.5 } };
    const { text, archive } = await run(session, { tail: session.user("next"), room: 1_000, scores });
    const line = lineOf(archive, "MMM");
    assert.match(text, new RegExp(`\\[tool_result\\] H{300}\\s*\\[… lines 1–1 omitted \\(600 chars\\); ${L(line)} …\\]\\s*T{300}\\n`));
    assert.ok(!text.includes("MM"));
    assert.ok(!text.includes("SS"), "an output of up to 900 characters gets no excerpt");
    assert.ok(text.length <= 1_000);
});

test("competing excerpts are selected by the exact text and the fact they hold", async (t) => {
    const fact = { needed: 0.1, gist: 0.8 };
    for (const [first, second, kept] of [[fact, { needed: 0.1, gist: 0.1 }, "A"], [{ needed: 0.6 }, fact, "A"], [{ needed: 0.1, gist: 0.1 }, fact, "B"]]) {
        const session = createSession(t);
        const outputs = ["A", "B"].map((letter) => session.tool("read", {}, letter.repeat(1_800)));
        const scores = { [outputs[0].result]: first, [outputs[1].result]: second };
        const { text } = await run(session, { tail: session.user("next"), room: 1_100, scores });
        assert.deepEqual(["A", "B"].filter((letter) => text.includes(letter.repeat(300))), [kept]);
        assert.equal(text.split(kept.repeat(300)).length, 3);
        assert.ok(text.includes("1200 chars"));
    }
});

test("an excerpt of a needed fact comes before the whole text of a less useful output, and becomes whole when room is left", async (t) => {
    const session = createSession(t);
    session.user("go");
    const fact = session.tool("bash", { command: "a" }, "F".repeat(2_000), { text: "One." });
    const other = session.tool("bash", { command: "b" }, "O".repeat(2_000), { text: "Two." });
    const tail = session.user("next");
    const scores = { [fact.result]: { needed: 0.2, gist: 0.7 }, [other.result]: { needed: 0.3 } };
    const at = async (room) => {
        const { text } = await run(session, { tail, room, scores });
        assert.ok(text.length <= room);
        return ["F", "O"].map((letter) => (text.includes(letter.repeat(2_000)) ? "whole" : text.includes(letter.repeat(300)) ? "excerpt" : "cut"));
    };
    assert.deepEqual(await at(1_100), ["excerpt", "cut"]);
    assert.deepEqual(await at(3_200), ["excerpt", "whole"]);
    assert.equal((await run(session, { tail, room: 5_000, scores })).kind, "nothing");
});

test("clearly needed text is not torn into excerpts to show more outputs", async (t) => {
    const session = createSession(t);
    session.user("go");
    const outputs = ["A", "B", "C"].map((letter) => session.tool("bash", { command: letter }, letter.repeat(2_000), { text: "Running." }));
    const scores = Object.fromEntries(outputs.map(({ result }) => [result, { needed: 0.9 }]));
    const { text } = await run(session, { tail: session.user("next"), room: 2_700, scores });
    assert.ok(text.includes("C".repeat(2_000)) && !/A{300}|B{300}/.test(text));
});

test("a part beside other needed parts of its output comes before an equally needed one that stands alone", async (t) => {
    const session = createSession(t);
    session.user("go");
    const together = session.tool("bash", { command: "a" }, "ABC".split("").map((letter) => letter.repeat(2_000)).join(""), { text: "One." });
    const alone = session.tool("bash", { command: "b" }, "XYZ".split("").map((letter) => letter.repeat(2_000)).join(""), { text: "Two." });
    const scores = {
        [`${together.result}.1`]: { needed: 0.9 }, [`${together.result}.2`]: { needed: 0.5 }, [`${together.result}.3`]: { needed: 0.9 },
        [`${alone.result}.2`]: { needed: 0.5 },
    };
    const { text } = await run(session, { tail: session.user("next"), room: 6_700, scores });
    assert.ok(text.includes("ABC".split("").map((letter) => letter.repeat(2_000)).join("")));
    assert.ok(!text.includes("Y".repeat(300)));
    // The neighbors only change the order. They do not bring back a part that is not needed itself.
    const low = await run(session, { tail: session.user("next"), scores: { ...scores, [`${together.result}.2`]: { needed: 0.01 } } });
    assert.ok(!low.text.includes("B".repeat(300)) && low.text.includes("Y".repeat(2_000)));
});

test("the size stays exact through every change, also when an excerpt becomes whole", async (t) => {
    const session = createSession(t);
    session.user("go");
    const outputs = Array.from({ length: 12 }, (_, index) => session.tool("bash", { command: `${index}` }, lines(20 + 25 * (index % 5), `OUT${index}`)));
    const tail = session.user("next");
    const scores = Object.fromEntries(outputs.flatMap(({ result }, index) => [result, ...[1, 2, 3, 4, 5, 6].map((n) => `${result}.${n}`)]
        .map((id, n) => [id, { needed: [0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95][(7 * index + 3 * n) % 10], gist: ((3 * index + 5 * n) % 7) / 10 }])));
    const roomy = (await run(session, { tail, scores })).text.length;
    // With exactly the room it takes, the same text must come out. A wrong count would cut more, or go over the limit.
    assert.equal((await run(session, { tail, room: roomy, scores })).text.length, roomy);
    for (let room = 3_000; room < roomy; room += 501) {
        const { kind, text } = await run(session, { tail, room, scores });
        assert.equal(kind, "trimmed");
        assert.equal((await run(session, { tail, room: text.length, scores })).kind, "trimmed");
        assert.ok(text.length <= room);
    }
});

/** Outputs of one part each, and which of them are kept with these scores. */
async function keptOf(t, needs, { room, length = 1_900 }) {
    const session = createSession(t);
    session.user("go");
    const outputs = needs.map((_, index) => session.tool("bash", { command: `${index}` }, String.fromCharCode(65 + index).repeat(length), { text: "Running." }));
    const scores = Object.fromEntries(outputs.map(({ result }, index) => [result, needs[index]]));
    const { text } = await run(session, { tail: session.user("next"), room, scores });
    return needs.map((_, index) => {
        const letter = String.fromCharCode(65 + index);
        return text.includes(letter.repeat(length)) ? "whole" : text.includes(letter.repeat(300)) ? "excerpt" : "cut";
    });
}

test("tool text of little worth is left out although there is room, once half of the room is used", async (t) => {
    const needed = { needed: 0.9 };
    const low = { needed: 0.1 };
    assert.deepEqual(await keptOf(t, [needed, needed, needed, low, low], { room: 11_000 }), ["whole", "whole", "whole", "cut", "cut"]);
    assert.deepEqual(await keptOf(t, [needed, needed, needed, { needed: 0.25 }, low], { room: 11_000 }), ["whole", "whole", "whole", "whole", "cut"]);
    // A known fact makes an excerpt worth its room, but not the rest of the text.
    assert.deepEqual(await keptOf(t, [needed, needed, needed, { needed: 0.05, gist: 0.9 }, low], { room: 11_000 }), ["whole", "whole", "whole", "excerpt", "cut"]);
});

test("when all scores are low, the best tool text still fills half of the room", async (t) => {
    const needs = [0.03, 0.08, 0.04, 0.09, 0.07, 0.03].map((needed) => ({ needed }));
    assert.deepEqual(await keptOf(t, needs, { room: 9_000 }), ["cut", "whole", "cut", "whole", "whole", "cut"]);
});

test("a message comes back whatever it is worth when there is room for it", async (t) => {
    const session = createSession(t);
    session.assistant("A".repeat(450));
    const large = session.assistant("B".repeat(2_500));
    session.tool("bash", {}, "d".repeat(300));
    // The excerpt of the large message takes more than half of what the cuts leave over.
    const { text } = await run(session, { tail: session.user("next"), room: 1_250, scores: { [large]: { needed: 0.5 } } });
    assert.ok(text.includes("A".repeat(450)) && !text.includes("B".repeat(2_500)));
});

test("a cut tool input keeps its first 200 characters", async (t) => {
    const session = createSession(t);
    session.user("go");
    const args = { content: "W".repeat(1_000) };
    const write = session.tool("write", args, "ok", { text: "Writing." });
    const { text, archive } = await run(session, { tail: session.user("next"), room: 700, scores: { [write.call]: { needed: 0.1, gist: 0.6 } } });
    const body = JSON.stringify(args);
    assert.ok(text.includes(`[tool_use: write ${body.slice(0, 200)}\n[… lines 1–1 omitted (${body.length - 200} chars); ${L(lineOf(archive, `[call ${write.call}]`))} …]]\n[tool_result] ok`));
});

test("cuts never split a surrogate pair and their notes count what is left out", async (t) => {
    const pairs = "😀".repeat(1_000);
    const scored = { needed: 0.1, gist: 0.6 };

    const excerpted = createSession(t);
    const output = `x${pairs}y`;
    const read = excerpted.tool("read", {}, output);
    const excerpt = await run(excerpted, { tail: excerpted.user("next"), room: 800, scores: { [read.result]: scored } });
    const note = `[… lines 1–1 omitted (${output.length - 598} chars); ${L(lineOf(excerpt.archive, output))} …]`;
    assert.ok(excerpt.text.endsWith(`[tool_result] ${output.slice(0, 299)}\n${note}\n${output.slice(-299)}`));

    const written = createSession(t);
    const args = { pp: pairs };
    const write = written.tool("write", args, "ok");
    const body = JSON.stringify(args);
    const input = await run(written, { tail: written.user("next"), room: 600, scores: { [write.call]: scored } });
    assert.ok(input.text.includes(`[tool_use: write ${body.slice(0, 199)}\n[… lines 1–1 omitted (${body.length - 199} chars); `));

    const spoken = createSession(t);
    spoken.assistant(`x${pairs}`);
    spoken.tool("bash", {}, "d".repeat(300));
    const { text } = await run(spoken, { tail: spoken.user("next"), room: 500 });
    assert.ok(text.startsWith(`[assistant] x${"😀".repeat(99)}\n[… lines 1–1 omitted (1802 chars); `));
    for (const result of [excerpt.text, input.text, text]) assert.ok(result.isWellFormed());
});

test("a kept piece next to a cut one ends in a whole character, in the text and in the request", async (t) => {
    const session = createSession(t);
    const output = `x${"😀".repeat(3_000)}`;
    const { result } = session.tool("read", {}, output);
    const scores = { [`${result}.1`]: { needed: 0.9 }, [`${result}.3`]: { needed: 0.8 } };
    const { text, requests } = await run(session, { tail: session.user("next"), room: 4_200, scores });
    assert.ok(text.includes(`[tool_result] ${output.slice(0, 1_999)}\n[… `));
    assert.ok(text.includes(` …]\n${output.slice(3_999, 5_999)}`));
    assert.ok(text.isWellFormed());
    for (const { state } of requests) assert.ok(state.isWellFormed());
});

test("a result over the limit is reported and user messages are never cut", async (t) => {
    const session = createSession(t);
    session.user("u".repeat(2_000));
    session.tool("bash", { command: "ls" }, "d".repeat(300));
    const tail = session.user("next");
    assert.equal((await run(session, { tail, room: 1_900 })).kind, "over-limit");
    assert.ok((await run(session, { tail, room: 2_200 })).text.startsWith(`[user] ${"u".repeat(2_000)}\n`));
});

test("nothing is reported when no piece is cut or nothing can be scored", async (t) => {
    const session = createSession(t);
    session.user("go");
    session.tool("read", { path: "a" }, "short");
    const unscored = await run(session, { tail: session.user("next") });
    assert.equal(unscored.kind, "nothing");
    assert.equal(unscored.requests.length, 0);
    session.tool("read", { path: "b" }, "b".repeat(300));
    const kept = await run(session, { tail: session.user("last"), decide: () => ({ needed: 1 }) });
    assert.equal(kept.kind, "nothing");
    assert.equal(kept.requests.length, 2);
});

test("the parts of an input are kept, excerpted and cut on their own", async (t) => {
    const session = createSession(t);
    session.user("go");
    const args = { path: "a.ts", content: "ABCDE".split("").map((letter) => letter.repeat(2_000)).join("") };
    const body = JSON.stringify(args);
    const write = session.tool("write", args, "ok");
    const tail = session.user("next");
    const line = L(lineOf(buildArchive(session.entries()).text, `[call ${write.call}]`));
    const note = (chars) => `[… lines 1–1 omitted (${chars} chars); ${line} …]`;
    const expected = [
        `[user] go\n[tool_use: write ${body.slice(0, 200)}`, note(1_800),
        body.slice(2_000, 4_000),
        body.slice(4_000, 4_300), note(1_400), body.slice(5_700, 6_000),
        `${note(body.length - 6_000)}]`, "[tool_result] ok",
    ].join("\n");
    const scores = { [`${write.call}.2`]: { needed: 0.9 }, [`${write.call}.3`]: { needed: 0.3, gist: 0.3 }, [`${write.call}.5`]: { needed: 0.4 } };
    const { text, units } = await run(session, { tail, room: expected.length, scores });
    assert.deepEqual(units, [1, 2, 3, 4, 5, 6].map((n) => `${write.call}.${n}`));
    assert.equal(text, expected);
    assert.ok(!(await run(session, { tail, room: expected.length - 1, scores })).text.includes(note(1_400)));
});

test("a part whose exact text is not needed stays cut beside a needed part while space remains", async (t) => {
    const session = createSession(t);
    const args = { content: "W".repeat(500) };
    const other = { command: "C".repeat(500) };
    const wrote = session.tool("write", args, "A".repeat(600));
    const ran = session.tool("bash", other, "B".repeat(600));
    const read = session.tool("read", {}, lines(60, "READ"));
    const scores = { [wrote.call]: { needed: 0.6 }, [wrote.result]: { needed: 0.01, gist: 0.9 }, [ran.result]: { needed: 0.1 }, [`${read.result}.2`]: { needed: 1 }, [`${read.result}.3`]: { needed: 0.01, gist: 0.2 } };
    const { text } = await run(session, { tail: session.user("next"), scores });
    const body = JSON.stringify(args);
    const command = JSON.stringify(other);
    assert.ok(text.includes(`[tool_use: write ${body}]\n[tool_result] [… lines 1–1 omitted (600 chars); `));
    assert.ok(text.includes(`[tool_use: bash ${command.slice(0, 200)}\n[… lines 1–1 omitted (${command.length - 200} chars); `));
    assert.ok(text.includes(`[tool_result] ${"B".repeat(600)}\n[tool_use: read {}]`));
    assert.ok(text.includes(lines(20, "READ", 21)) && !text.includes("001 READ") && !text.includes("041 READ"));
});

test("a cut that saves nothing is not made", async (t) => {
    const session = createSession(t);
    const args = { q: "x".repeat(235) };
    const call = session.tool("bash", args, "y".repeat(300));
    assert.equal((await run(session, { tail: session.user("next"), scores: { [call.result]: { needed: 1 } } })).kind, "nothing");
    const spoken = createSession(t);
    spoken.assistant("s".repeat(245));
    spoken.tool("bash", {}, "d".repeat(300));
    const tail = spoken.user("next");
    assert.ok((await run(spoken, { tail })).text.startsWith(`[assistant] ${"s".repeat(245)}\n`));
    assert.equal((await run(spoken, { tail, room: 300 })).kind, "over-limit");
});

test("assistant texts are cut by score, lowest first, and only as far as needed", async (t) => {
    const session = createSession(t);
    session.user("go");
    const early = session.assistant("A".repeat(1_000));
    const middle = session.assistant(lines(60, "MIDDLE"));
    const late = session.assistant("C".repeat(1_000));
    const dead = session.tool("bash", { command: "ls" }, "d".repeat(300));
    const tail = session.user("next");
    const archive = buildArchive(session.entries()).text;
    const at = (text) => lineOf(archive, text);
    const expected = [
        "[user] go", `[assistant] ${"A".repeat(1_000)}`,
        `[assistant] ${lines(20, "MIDDLE")}`,
        `[… lines 21–40 omitted (1999 chars); ${L(at("021 MIDDLE"), at("040 MIDDLE"))} …]`,
        lines(20, "MIDDLE", 41),
        `[assistant] ${"C".repeat(200)}`, `[… lines 1–1 omitted (800 chars); ${L(at("CCC"))} …]`,
        `[… 1 tool call omitted (bash); ${pairRange(archive, dead)} …]`,
    ].join("\n");
    const scores = { [early]: { needed: 0.4 }, [`${middle}.1`]: { needed: 0.3 }, [`${middle}.2`]: { needed: 0.1 }, [`${middle}.3`]: { gist: 0.3 }, [late]: { needed: 0.2 } };
    assert.equal((await run(session, { tail, room: expected.length, scores })).text, expected);
    const { text } = await run(session, { tail, scores });
    for (const kept of ["A".repeat(1_000), lines(60, "MIDDLE"), "C".repeat(1_000)]) assert.ok(text.includes(kept), "without a need for space no score cuts a message");
});

test("a cut message gets space back before a tool output with a higher score", async (t) => {
    const session = createSession(t);
    const large = session.assistant("L".repeat(2_500));
    const small = session.assistant("S".repeat(1_000));
    const read = session.tool("read", {}, "R".repeat(900));
    const scores = { [large]: { needed: 0.3 }, [small]: { needed: 0.2 }, [read.result]: { needed: 1 } };
    // Both messages have to be cut. The space that this leaves over goes to excerpts of them.
    const { text } = await run(session, { tail: session.user("next"), room: 1_600, scores });
    for (const letter of ["L", "S"]) assert.equal(text.split(letter.repeat(300)).length, 3, `${letter} is an excerpt`);
    assert.ok(!text.includes("R".repeat(300)));
});

test("extension messages and branch summaries are labeled, scored and cut like assistant texts, user messages are not", async (t) => {
    const session = createSession(t);
    session.user("U".repeat(1_000));
    const extension = session.custom("notes", "E".repeat(1_000));
    const branch = session.manager.branchWithSummary(session.manager.getLeafId(), "B".repeat(1_000));
    const tail = session.user("next");
    const { text, units, requests, archive } = await run(session, { tail, room: 1_700 });
    assert.deepEqual(units, [extension, branch]);
    const note = (body) => `[… lines 1–1 omitted (800 chars); ${L(lineOf(archive, body))} …]`;
    assert.equal(text, [
        `[user] ${"U".repeat(1_000)}`, `[extension message] ${"E".repeat(200)}`, note("EEE"), `[summary of a left branch] ${"B".repeat(200)}`, note("BBB"),
    ].join("\n"));
    assert.ok(requests[0].state.includes(`[extension message ${extension}] EEE`));
    assert.ok(requests[0].state.includes(`[summary of a left branch ${branch}]\nBBB`));
    assert.equal((await run(session, { tail })).kind, "nothing");
});

test("a piece without a score takes space before pieces with one", async (t) => {
    const session = createSession(t);
    session.user("go");
    const older = session.tool("read", { path: "a" }, "A".repeat(2_000));
    const newer = session.tool("read", { path: "b" }, "B".repeat(2_000));
    const options = { tail: session.user("next"), room: 2_500, scores: { [older.result]: { needed: 0.6 }, [newer.result]: { needed: 0.9 } } };
    const scored = await run(session, options);
    assert.ok(scored.text.includes("B".repeat(2_000)) && !scored.text.includes("A".repeat(2_000)));
    const partly = await run(session, { ...options, unanswered: (question) => unitOf(question) === older.result });
    assert.ok(partly.text.includes("A".repeat(2_000)) && !partly.text.includes("B".repeat(2_000)));
});

test("superseded text is cut without a question but stays in the request", async (t) => {
    const session = createSession(t);
    session.user("go");
    const older = session.tool("bash", { command: "cat a" }, "A".repeat(300));
    const newer = session.tool("bash", { command: "cat a b" }, `${"A".repeat(300)}\n${"B".repeat(300)}`);
    const { text, units, requests, archive } = await run(session, { tail: session.user("next"), decide: () => ({ needed: 1 }) });
    assert.deepEqual(units, [newer.result]);
    assert.ok(requests[0].state.includes(`[output ${older.result}] bash\n${"A".repeat(300)}`));
    assert.ok(text.startsWith(`[user] go\n[… 1 tool call omitted (bash); ${pairRange(archive, older)} …]\n[tool_use: bash`));
    assert.ok(text.includes("B".repeat(300)));
});

test("copies of text in the unchanged tail are cut without any request", async (t) => {
    const session = createSession(t);
    session.user("go");
    session.tool("read", { path: "a" }, "A".repeat(300));
    const tail = session.user("next");
    session.tool("read", { path: "a" }, "A".repeat(300));
    const { text, requests } = await run(session, { tail });
    assert.equal(requests.length, 0);
    assert.match(text, /^\[user\] go\n\[… 1 tool call omitted \(read\); .* …\]$/);
});

test("of about equally needed outputs a file read gives way to one that cannot be fetched again", async (t) => {
    for (const [needed, kept] of [[0.93, "F"], [0.8, "R"]]) {
        const session = createSession(t);
        session.user("go");
        const failure = session.tool("bash", { command: "npm test" }, "F".repeat(900), { text: "One." });
        const read = session.tool("read", { path: "a" }, "R".repeat(900), { text: "Two." });
        const scores = { [failure.result]: { needed }, [read.result]: { needed: 0.94 } };
        const { text } = await run(session, { tail: session.user("next"), room: 1_300, scores });
        assert.deepEqual(["F", "R"].filter((letter) => text.includes(letter.repeat(900))), [kept]);
    }
});

test("/compact instructions are read by the decision model but never added to the text", async (t) => {
    const session = createSession(t);
    session.user("go");
    session.tool("read", { path: "a" }, "a".repeat(300));
    const tail = session.user("next");
    const { text, requests } = await run(session, { tail, instructions: "Keep the AUTH findings." });
    const tag = "what the user asks this compaction to keep in view";
    assert.ok(requests[0].state.startsWith(`<${tag}>\nKeep the AUTH findings.\n</${tag}>\n\n`));
    for (const { instructions } of Object.values(requests[0].questions)) assert.ok(instructions.endsWith(" Judge it against the user's request at the top and the session."));
    assert.ok(!text.includes("AUTH"));
    assert.ok(!(await run(session, { tail })).requests[0].state.includes(tag));
});

test("every request of a split session shows the user's goal and the later session around its own part", async (t) => {
    const session = createSession(t);
    session.user("GOAL: fix the login bug.");
    const reads = Array.from({ length: 30 }, (_, index) => session.tool("read", { path: `file${index}.ts` }, lines(20, `OUTPUT${index}`), { text: `FINDING ${index}.` }));
    session.tool("edit", { path: "login.ts" }, "edited", { text: "LATEST WORK." });
    const tail = session.user("CURRENT request.");
    const window = 16_000;
    const { requests, units } = await run(session, { tail, window });
    assertWithinLimits(requests, window);
    assert.ok(requests.length > 1);
    assert.deepEqual(units.sort(), reads.map(({ result }) => result).sort());
    for (const { state, questions } of requests) {
        const asked = Object.values(questions).map((question) => reads.findIndex(({ result }) => result === unitOf(question)));
        const own = asked.map((index) => state.indexOf(lines(20, `OUTPUT${index}`)));
        assert.ok(own.every((at) => at >= 0), "the evidence is complete");
        const goal = state.indexOf("GOAL: fix the login bug.");
        assert.ok(goal >= 0 && goal < Math.min(...own));
        for (const text of ["LATEST WORK.", "CURRENT request."]) {
            assert.ok(state.lastIndexOf(text) > Math.max(...own), text);
            assert.equal(state.split(text).length, 2, `${text} is shown once`);
        }
    }
});

test("harness lines are left out and do not end a note", async (t) => {
    const session = createSession(t);
    session.user("go");
    const first = session.tool("read", { path: "a" }, "a".repeat(300));
    session.custom("harness", "[harness] status");
    session.tool("bash", { command: "ls" }, "b".repeat(300));
    session.custom("notes", "from an extension");
    const { text, requests, archive } = await run(session, { tail: session.user("next") });
    const start = lineOf(archive, `[call ${first.call}]`);
    // The range runs over the harness line between the two calls.
    assert.equal(text, `[user] go\n[… 2 tool calls omitted (read, bash); ${L(start, start + 6)} …]\n[extension message] from an extension`);
    assert.ok(!requests[0].state.includes("[harness]"));
    assert.ok(requests[0].state.includes("from an extension"));
});

test("a note never spans archive lines of another branch", async (t) => {
    const session = createSession(t);
    session.user("go");
    const first = session.tool("read", { path: "a" }, "a".repeat(300));
    session.user("foreign one");
    session.manager.branch(first.result);
    const second = session.tool("grep", { pattern: "b" }, "b".repeat(300));
    const { text, requests, archive } = await run(session, { tail: session.user("next") });
    assert.equal(text, `[user] go\n[… 1 tool call omitted (read); ${pairRange(archive, first)} …]\n[… 1 tool call omitted (grep); ${pairRange(archive, second)} …]`);
    assert.ok(!requests[0].state.includes("foreign"));
});

test("a call and its output on both sides of another branch get separate notes", async (t) => {
    const session = createSession(t);
    session.user("go");
    const assistant = session.assistant([{ type: "toolCall", id: "split", name: "read", arguments: { path: "a" } }], { stopReason: "toolUse" });
    session.user("foreign");
    session.manager.branch(assistant);
    const result = session.result("split", "read", "a".repeat(300));
    const { text, archive } = await run(session, { tail: session.user("next") });
    const output = lineOf(archive, `[output ${result}]`);
    assert.equal(text, `[user] go\n[… 1 tool call omitted (read); ${L(lineOf(archive, `[call ${assistant}.c1]`))} …]\n[… output of 1 tool call omitted (read); ${L(output, output + 1)} …]`);
});

test("a ! command is rendered as a tool call", async (t) => {
    const session = createSession(t);
    session.user("go");
    const bash = session.bash("npm test", "e".repeat(300), { exitCode: 1 });
    session.tool("read", { path: "a" }, "a".repeat(300));
    const { text } = await run(session, { tail: session.user("next"), scores: { [bash]: { needed: 1 } } });
    assert.ok(text.includes(`[tool_use: user_bash {"command":"npm test"}]\n[tool_result] ${"e".repeat(300)}\nCommand exited with code 1\n`));
});

test("a mixed note counts only outputs whose calls are outside its range", async (t) => {
    const session = createSession(t);
    const calls = ["read", "write", "grep", "read"].map((name, index) => ({ type: "toolCall", id: `c${index}`, name, arguments: {} }));
    session.assistant(calls);
    const results = [0, 3, 1, 2].map((i) => session.result(calls[i].id, calls[i].name, String(i).repeat(300)));
    const expected = [
        `[… 1 tool call omitted (read); ${L(1)} …]`,
        "[tool_use: write {}]",
        `[… 2 tool calls omitted (grep, read); output of 1 tool call omitted (read); ${L(3, 8)} …]`,
        `[tool_result] ${"1".repeat(300)}`,
        `[… output of 1 tool call omitted (grep); ${L(11, 12)} …]`,
    ].join("\n");
    const options = { tail: session.user("next"), scores: { [results[2]]: { needed: 1 } } };
    assert.equal((await run(session, { ...options, room: expected.length })).text, expected);
    assert.ok(!(await run(session, { ...options, room: expected.length - 1 })).text.includes("1".repeat(300)));
});

test("selecting alternating parts does not rescan every output run per change", async (t) => {
    const session = createSession(t);
    const { result } = session.tool("read", {}, "x".repeat(400_000));
    const transcript = readBranch(session.branch(), buildArchive(session.entries()));
    const item = transcript.entries.at(-1).items[0];
    let reads = 0;
    const scores = Object.fromEntries(item.parts.map(({ id }, index) => [id, { needed: index % 2, gist: 0 }]));
    item.parts = new Proxy(item.parts, {
        get(parts, key) {
            if (typeof key === "string" && /^\d+$/.test(key)) reads++;
            return parts[key];
        },
    });
    const outcome = await prune({ transcript, tail: 2, room: 207_000, modelId: DECISION_MODEL, window: 262_144, ask: async () => scores });
    assert.equal(outcome.kind, "trimmed");
    assert.ok(outcome.text.includes("2000 chars") && outcome.text.length <= 207_000);
    assert.ok(reads < 100 * item.parts.length, `${reads} accesses for ${result}`);
});

import assert from "node:assert/strict";
import test from "node:test";
import { prune } from "../prune.ts";
import { buildArchive, readBranch } from "../transcript.ts";
import { answers, assertWithinLimits, byUnit, createSession, DECISION_MODEL, lineOf, lines, unitOf } from "./helpers.mjs";

/** Prunes everything before the `tail` entry with a fake decision model. */
async function run(session, { tail, room = 1_000_000, scores, decide = byUnit(scores), prior = {}, instructions, window = 262_144 }) {
    const archive = buildArchive(session.entries());
    const transcript = readBranch(session.branch(), archive);
    const requests = [];
    const result = await prune({
        transcript, room, prior, instructions, window, modelId: DECISION_MODEL,
        tail: transcript.entries.findIndex(({ entry }) => entry.id === tail),
        async ask(given) {
            requests.push(...given);
            const all = Object.assign({}, ...given.map(({ questions }) => answers(questions, decide)));
            return Object.fromEntries(Object.entries(all).map(([id, { probabilities }]) => [id, probabilities]));
        },
    });
    return {
        ...result, archive: archive.text, requests,
        get units() { return requests.flatMap(({ questions }) => Object.values(questions).map(unitOf)); },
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

test("only inputs and outputs longer than 240 characters are scored", async (t) => {
    const session = createSession(t);
    session.user("u".repeat(500));
    const args = (length) => ({ q: "x".repeat(length - JSON.stringify({ q: "" }).length) });
    session.tool("short", args(240), "o".repeat(240), { text: "t".repeat(500) });
    const input = session.tool("input", args(241), "ok");
    const output = session.tool("output", {}, "o".repeat(241));
    const long = session.tool("long", {}, lines(60, "LONG"));
    const { units, requests } = await run(session, { tail: session.user("next") });
    assert.deepEqual(units.sort(), [input.call, output.result, ...[1, 2, 3].map((n) => `${long.result}.${n}`)].sort());
    for (const question of requests.flatMap(({ questions }) => Object.values(questions))) assert.deepEqual(Object.keys(question.criteria), ["needed", "gist", "dead"]);
});

test("calls below a combined probability of 0.5 stay reduced when space remains", async (t) => {
    const session = createSession(t);
    session.user("go");
    const below = session.tool("read", { path: "a" }, "a".repeat(300));
    const at = session.tool("grep", { pattern: "b" }, "b".repeat(300));
    const scores = { [below.result]: { needed: 0.2, gist: 0.29 }, [at.result]: { needed: 0.25, gist: 0.25 } };
    const { text, cut, archive } = await run(session, { tail: session.user("next"), scores });
    assert.ok(text.includes(`[… 1 tool call omitted (read); ${pairRange(archive, below)} …]`));
    assert.ok(text.includes(`[tool_result] ${"b".repeat(300)}`));
    assert.deepEqual(cut, { [`${below.result}.1`]: [0.2, 0.29] });
});

test("the highest score across input and output keeps the pair", async (t) => {
    const session = createSession(t);
    const args = { content: "W".repeat(500) };
    const first = session.tool("write", args, "A".repeat(600));
    const second = session.tool("write", args, "B".repeat(600));
    session.tool("read", {}, "D".repeat(500));
    const scores = { [first.call]: { needed: 0.6 }, [second.result]: { gist: 0.6 } };
    const { text } = await run(session, { tail: session.user("next"), scores });
    for (const letter of ["A", "B"]) assert.ok(text.includes(`[tool_use: write ${JSON.stringify(args)}]\n[tool_result] ${letter.repeat(600)}`));
    assert.ok(text.includes("1 tool call omitted (read)"));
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

test("squeezing precedes assistant shortening", async (t) => {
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
    const { text, cut, archive } = await run(session, { tail: session.user("next"), room: 1_000, scores });
    const line = lineOf(archive, "MMM");
    assert.match(text, new RegExp(`\\[tool_result\\] H{300}\\s*\\[… lines 1–1 omitted \\(600 chars\\); ${L(line)} …\\]\\s*T{300}\\n`));
    assert.ok(!text.includes("MM"));
    assert.ok(!text.includes("SS"), "an output of up to 900 characters gets no excerpt");
    assert.ok(text.length <= 1_000);
    assert.deepEqual(cut, { [`${short.result}.1`]: [0.1, 0.5] });
});

test("competing excerpts are selected by combined probability", async (t) => {
    const session = createSession(t);
    const first = session.tool("read", {}, "A".repeat(1_800));
    const second = session.tool("read", {}, "B".repeat(1_800));
    const scores = { [first.result]: { needed: 0.6 }, [second.result]: { needed: 0.1, gist: 0.8 } };
    const { text } = await run(session, { tail: session.user("next"), room: 1_100, scores });
    assert.ok(!text.includes("AAA"));
    assert.equal(text.split("B".repeat(300)).length, 3);
    assert.ok(text.includes("1200 chars"));
});

test("a cut tool input keeps its first 200 characters", async (t) => {
    const session = createSession(t);
    session.user("go");
    const args = { content: "W".repeat(1_000) };
    const write = session.tool("write", args, "ok", { text: "Writing." });
    const { text, archive } = await run(session, { tail: session.user("next"), room: 700, scores: { [write.call]: { needed: 0.1, gist: 0.6 } } });
    const body = JSON.stringify(args);
    assert.ok(text.includes(`[tool_use: write ${body.slice(0, 200)}… (${body.length - 200} more chars; ${L(lineOf(archive, `[call ${write.call}]`))})]\n[tool_result] ok`));
});

test("older assistant messages are shortened only as far as needed and only with a net saving", async (t) => {
    const session = createSession(t);
    session.user("go");
    session.assistant("s".repeat(205));
    session.assistant("A".repeat(1_000));
    session.assistant("B".repeat(1_000));
    const dead = session.tool("bash", { command: "ls" }, "d".repeat(300));
    const tail = session.user("next");
    const archive = buildArchive(session.entries()).text;
    const expected = [
        "[user] go", `[assistant] ${"s".repeat(205)}`,
        `[assistant] ${"A".repeat(200)}… (800 more chars; ${L(lineOf(archive, "A".repeat(1_000)))})`,
        `[assistant] ${"B".repeat(1_000)}`, `[… 1 tool call omitted (bash); ${pairRange(archive, dead)} …]`,
    ].join("\n");
    assert.equal((await run(session, { tail, room: expected.length })).text, expected);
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
    const input = await run(written, { tail: written.user("next"), room: 700, scores: { [write.call]: scored } });
    assert.ok(input.text.includes(`[tool_use: write ${body.slice(0, 199)}… (${body.length - 199} more chars; `));

    const spoken = createSession(t);
    spoken.assistant(`x${pairs}`);
    spoken.tool("bash", {}, "d".repeat(300));
    const { text } = await run(spoken, { tail: spoken.user("next"), room: 500 });
    assert.ok(text.startsWith(`[assistant] x${"😀".repeat(99)}… (1802 more chars; `));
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
    assert.equal(kept.requests.length, 1);
});

/** The only non-slice question names the competing output. Slice IDs and wording are opaque. */
async function scoredSlices(session, other, slices, competing, room) {
    let index = 0;
    const result = await run(session, {
        tail: session.user("next"), window: 8_000, room,
        decide: ({ instructions }) => instructions.includes(`tool output ${other.result}`) ? competing : slices[index++] ?? { dead: 1 },
    });
    assert.ok(index >= slices.length, "each scripted slice was scored");
    return result;
}

test("an input scored in slices takes the highest probabilities, not their sum across slices", async (t) => {
    for (const [slices, kept] of [
        [[{ needed: 0.45 }, { gist: 0.45 }], false],
        [[{ needed: 0.1, gist: 0.1 }, { gist: 0.5 }], true],
    ]) {
        const session = createSession(t);
        session.user("go");
        session.tool("write", { content: "w".repeat(30_000) }, "ok", { text: "Writing." });
        const other = session.tool("bash", { command: "ls" }, "d".repeat(300));
        const { text } = await scoredSlices(session, other, slices, { dead: 1 }, 40_000);
        assert.equal(text.includes(`[tool_use: write {"content":"${"w".repeat(30_000)}"}]`), kept);
        assert.equal(text.includes("tool call omitted (write)") || text.includes("(write, bash)"), !kept);
    }
});

test("sliced inputs compete for whole-unit space by maximum exact probability", async (t) => {
    // Maximum exact is 0.8, not the sum (0.9) or the maximum combined score (0.95).
    const slices = [{ needed: 0.1, gist: 0.85 }, { needed: 0.8 }];
    for (const [needed, keepInput] of [[0.65, true], [0.85, false]]) {
        const session = createSession(t);
        const args = { content: "W".repeat(30_000) };
        session.tool("write", args, "ok");
        const other = session.tool("read", {}, "R".repeat(2_500));
        const { text } = await scoredSlices(session, other, slices, { needed }, 31_000);
        assert.equal(text.includes(`[tool_use: write ${JSON.stringify(args)}]`), keepInput);
        assert.equal(text.includes("R".repeat(2_500)), !keepInput);
    }
});

test("a sliced input's highest combined probability is capped before squeeze ordering", async (t) => {
    // The older write ties a 1.0 read at the cap. Below the cap its maximum combined score is 0.8, not 0.6 + 0.7.
    for (const [slices, needed, squeezed] of [
        [[{ needed: 0.8 }, { needed: 0.6, gist: 0.9 }], 1, "write"],
        [[{ needed: 0.6 }, { needed: 0.1, gist: 0.7 }], 0.9, "write"],
        [[{ needed: 0.6 }, { needed: 0.1, gist: 0.7 }], 0.7, "read"],
    ]) {
        const session = createSession(t);
        session.tool("write", { content: "W".repeat(30_000) }, "ok");
        const other = session.tool("read", { path: "x".repeat(180) }, "R".repeat(800));
        const { text } = await scoredSlices(session, other, slices, { needed }, 400);
        assert.ok(text.includes(`1 tool call omitted (${squeezed})`));
        assert.ok(text.includes(squeezed === "write" ? "[tool_use: read " : "[tool_use: write "));
    }
});

test("pieces cut earlier keep their exact scores, are not asked about and stay hidden, even when restored", async (t) => {
    const session = createSession(t);
    session.user("go");
    const read = session.tool("read", { path: "a" }, lines(60, "PRIOR"), { text: "Reading." });
    const dead = session.tool("bash", { command: "ls" }, "d".repeat(300));
    const earlier = { [`${read.result}.2`]: [1 / 3, 0.123456789] };
    const scores = { [`${read.result}.1`]: { needed: 1 }, [`${read.result}.3`]: { needed: 1 } };
    const { text, cut, requests, units } = await run(session, { tail: session.user("next"), scores, prior: earlier });
    assert.deepEqual(units.sort(), [`${read.result}.1`, `${read.result}.3`, dead.result].sort());
    for (const { state } of requests) {
        assert.ok(!state.includes("021 PRIOR") && !state.includes("040 PRIOR"));
        assert.match(state, /\[… cut at an earlier compaction: \d+ chars not shown …\]/);
    }
    assert.ok(text.includes(`[tool_result] ${lines(60, "PRIOR")}\n`), "the piece is restored from the original text");
    assert.deepEqual(cut, { ...earlier, [`${dead.result}.1`]: [0, 0] });
});

test("no request is sent when every piece has an earlier score", async (t) => {
    const session = createSession(t);
    session.user("go");
    const { result } = session.tool("read", { path: "a" }, "a".repeat(300));
    const { kind, requests } = await run(session, { tail: session.user("next"), prior: { [`${result}.1`]: [0.1, 0.1] } });
    assert.equal(kind, "trimmed");
    assert.equal(requests.length, 0);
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
    assert.equal(text, `[user] go\n[… 2 tool calls omitted (read, bash); ${L(start, start + 6)} …]\n[user] from an extension`);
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
    const prior = Object.fromEntries(item.parts.map(({ id }, index) => [id, [index % 2, 0]]));
    item.parts = new Proxy(item.parts, {
        get(parts, key) {
            if (typeof key === "string" && /^\d+$/.test(key)) reads++;
            return parts[key];
        },
    });
    const outcome = await prune({ transcript, tail: 2, prior, room: 207_000, modelId: DECISION_MODEL, window: 262_144, ask: assert.fail });
    assert.equal(outcome.kind, "trimmed");
    assert.ok(outcome.text.includes("2000 chars") && outcome.text.length <= 207_000);
    assert.ok(reads < 100 * item.parts.length, `${reads} accesses for ${result}`);
});

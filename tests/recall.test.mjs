import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import test from "node:test";
import { registerRecall } from "../recall.ts";
import { buildArchive } from "../transcript.ts";
import { answers, createContext, createHost, createRegistry, createSession, DECISION_MODEL, decisionModel, hasArchive, image, lineOf, lines, partialBatch, promptly, resultOf, settle, usageOf } from "./helpers.mjs";

const NOTHING = "The archive holds nothing more that answers these questions. What there is, is already in your context.";

/** Pi's summary replaces everything so far, so that recall can return it. */
function compacted(session, summary = "Short summary.") {
    session.manager.appendCompaction(summary, session.user("continue"), 10);
    return session;
}

/** Scores a passage by a text that its question contains, such as its entry ID or the start of a split piece. */
const byMarker = (scores) => ({ instructions }) => Object.entries(scores).find(([marker]) => instructions.includes(marker))?.[1] ?? { none: 1 };

function setup(session, { scores = {}, decide = byMarker(scores), classify, window = 262_144, registry = createRegistry({ decide, classify }) } = {}) {
    const host = createHost();
    registerRecall(host.pi, decisionModel({ contextWindow: window }));
    const tool = host.tools.get("recall");
    const ctx = createContext(session, { registry });
    const recall = async (questions, signal) => {
        const result = await tool.execute("call", { questions }, signal, undefined, ctx);
        return { ...result, text: result.content.map(({ text }) => text).join("\n") };
    };
    return { recall, registry, tool, host };
}

/** A compacted session with one short-named tool output per text. */
function outputs(t, ...texts) {
    const session = createSession(t);
    session.user("go");
    const results = texts.map((text, index) => session.tool("read", { path: `f${index}` }, text).result);
    compacted(session);
    return { session, results, archive: buildArchive(session.entries()).text };
}

const range = (line) => `archive L${line}–${line}`;
const bodies = ({ details }) => details.passages.map(({ id }) => id);

test("the tool takes 1 to 10 questions and tells the agent when to use it", (t) => {
    const { tool } = setup(createSession(t));
    const { questions } = tool.parameters.properties;
    assert.deepEqual([questions.minItems, questions.maxItems, questions.items.type], [1, 10, "string"]);
    assert.deepEqual(tool.parameters.required, ["questions"]);
    assert.match(tool.description, /cut from your context/);
    assert.match(tool.description, /call recall before rereading files or guessing/);
    assert.match(tool.promptGuidelines.join("\n"), /call recall before rereading files or guessing/);
});

test("wrong or blank questions are rejected without a request", async (t) => {
    const { recall, registry } = setup(outputs(t, "ALPHA").session);
    for (const questions of [[], [" "], ["ok", ""], Array(11).fill("q")]) await assert.rejects(recall(questions), { message: "questions must hold 1 to 10 nonblank strings" });
    assert.equal(registry.requests.length, 0);
});

test("only passages with a probability of at least 0.2 are returned, with their archive lines", async (t) => {
    const { session, results, archive } = outputs(t, "ALPHA result", "BETA result");
    const { recall } = setup(session, { scores: { [results[0]]: { q1: 0.2 }, [results[1]]: { q1: 0.19 } } });
    const result = await recall(["What is alpha?"]);
    const line = lineOf(archive, "ALPHA");
    assert.equal(result.text, `[output ${results[0]} of read {"path":"f0"}; ${range(line)}]\nALPHA result`);
    assert.deepEqual(result.details, { archive: session.archiveFile, passages: [{ id: `${results[0]}.1`, archive: [line, line] }] });
    assert.equal(readFileSync(session.archiveFile, "utf8"), archive);
});

test("at most 3 passages per question are returned, oldest first", async (t) => {
    const texts = ["one", "two", "three", "four", "five"];
    const { session, results, archive } = outputs(t, ...texts);
    const scores = Object.fromEntries([0.5, 0.9, 0.3, 0.8, 0.7].map((q1, index) => [results[index], { q1 }]));
    const result = await setup(session, { scores }).recall(["q"]);
    const kept = [1, 3, 4];
    assert.deepEqual(bodies(result), kept.map((index) => `${results[index]}.1`));
    const archived = archive.split("\n");
    assert.equal(result.text, kept.map((index) => {
        const line = archived.indexOf(texts[index]) + 1;
        return `[output ${results[index]} of read {"path":"f${index}"}; ${range(line)}]\n${texts[index]}`;
    }).join("\n\n"));
});

test("pieces that share an archive line are returned in text order, not by probability", async (t) => {
    const long = "A".repeat(2_000) + "B".repeat(2_000) + "C".repeat(1_000);
    const fill = {
        input: (session) => session.tool("write", { content: long }, "ok"),
        message: (session) => session.user(long),
        edit: (session) => session.edit(session.tool("read", {}, "OLD").result, long),
    };
    for (const [kind, add] of Object.entries(fill)) {
        const session = createSession(t);
        add(session);
        compacted(session);
        // The first question selects the last piece, the last question the first one.
        let piece = 0;
        const decide = ({ instructions }) => (instructions.includes("its lines 1–1") ? { [`q${3 - piece++}`]: 0.9 } : { none: 1 });
        const { details, text } = await setup(session, { decide }).recall(["one", "two", "three"]);
        assert.equal(details.passages.length, 3, kind);
        assert.equal(new Set(details.passages.map(({ archive: [line] }) => line)).size, 1, "all pieces share their archive line");
        assert.deepEqual(details.passages.map(({ id }) => id.at(-1)), ["1", "2", "3"], kind);
        assert.ok(text.indexOf("AAA") < text.indexOf("BBB") && text.indexOf("BBB") < text.indexOf("CCC"), kind);
    }
});

test("passages, labels and scoring requests never hold half a surrogate pair", async (t) => {
    const session = createSession(t);
    // Different characters, because equal pieces count as duplicates.
    const message = `x${"😀".repeat(1_000)}${"😁".repeat(1_000)}${"😂".repeat(1_000)}`;
    session.user(message);
    session.tool("write", { pp: "😀".repeat(100) }, "RESULT");
    compacted(session);
    let piece = 0;
    const decide = ({ instructions }) => {
        if (instructions.includes("the user's message")) return { [`q${++piece}`]: 0.9 };
        return instructions.includes("Judge output") ? { q5: 0.9 } : { none: 1 };
    };
    const { recall, registry } = setup(session, { decide });
    const { text } = await recall(Array(5).fill(`x${"😀".repeat(200)}`));
    const texts = text.split("\n\n").map((block) => block.split("\n")[1]);
    assert.deepEqual([texts.slice(0, 4).join(""), texts[4]], [message, "RESULT"]);
    assert.ok(text.includes(` of write ${JSON.stringify({ pp: "😀".repeat(100) }).slice(0, 159)}; archive`));
    assert.ok(text.isWellFormed());
    for (const { state, questions } of registry.requests) {
        assert.ok(state.isWellFormed());
        for (const { instructions, criteria } of Object.values(questions)) {
            for (const part of [instructions, ...Object.values(criteria)]) assert.ok(part.isWellFormed());
        }
    }
});

test("the best passage is whole beyond the space and only skipped passages of the top 3 are listed", async (t) => {
    const { session, results, archive } = outputs(t, "A".repeat(2_950), "B".repeat(500), "C".repeat(500), "D".repeat(500));
    const scores = Object.fromEntries([0.9, 0.8, 0.7, 0.6].map((q1, index) => [results[index], { q1 }]));
    const result = await setup(session, { scores }).recall(["q"]);
    assert.deepEqual(bodies(result), [`${results[0]}.1`]);
    assert.ok(result.text.includes("A".repeat(2_950)));
    const skipped = ["BBB", "CCC"].map((text) => lineOf(archive, text)).map((line) => `L${line}–${line}`);
    assert.ok(result.text.endsWith(`\n\nAlso relevant but not returned for space: archive ${skipped.join(", ")}.`));
});

test("a passage that does not fit is skipped and the next ranks are tried", async (t) => {
    const { session, results, archive } = outputs(t, "A".repeat(2_000), "B".repeat(1_500), "C".repeat(200), "D".repeat(200));
    const scores = Object.fromEntries([0.9, 0.8, 0.7, 0.6].map((q1, index) => [results[index], { q1 }]));
    const result = await setup(session, { scores }).recall(["q"]);
    assert.deepEqual(bodies(result), [0, 2, 3].map((index) => `${results[index]}.1`));
    assert.ok(!result.text.includes("BB"), "a passage is never shortened");
    assert.ok(result.text.endsWith(`not returned for space: ${range(lineOf(archive, "BBB"))}.`));
});

test("skipped ranges are listed once and leave out passages returned for another question", async (t) => {
    const { session, results, archive } = outputs(t, "A".repeat(2_950), "B".repeat(500), "C".repeat(2_900));
    const scores = { [results[0]]: { q1: 0.6 }, [results[1]]: { q1: 0.4, q2: 0.6 }, [results[2]]: { q1: 0.3, q2: 0.3 } };
    const result = await setup(session, { scores }).recall(["one", "two"]);
    assert.deepEqual(bodies(result), [0, 1].map((index) => `${results[index]}.1`));
    assert.ok(result.text.endsWith(`\n\nAlso relevant but not returned for space: ${range(lineOf(archive, "CCC"))}.`));
});

test("distinct skipped pieces of a replacement list the original range once", async (t) => {
    const session = createSession(t);
    const best = session.tool("read", { path: "first" }, "A".repeat(2_500));
    const edited = session.tool("read", { path: "next" }, "OLD ONE\nOLD TWO");
    session.edit(edited.result, lines(40, "NEW"));
    compacted(session);
    const scores = { [best.result]: { q1: 1 }, "001 NEW": { q1: 0.8 }, "021 NEW": { q1: 0.7 } };
    const { recall, registry } = setup(session, { scores });
    const result = await recall(["q"]);
    const asked = registry.requests.flatMap(({ questions }) => Object.values(questions).map(({ instructions }) => instructions));
    for (const marker of ["001 NEW", "021 NEW"]) assert.equal(asked.filter((text) => text.includes(marker)).length, 1);
    const start = lineOf(readFileSync(session.archiveFile, "utf8"), `[output ${edited.result}]`);
    assert.deepEqual(bodies(result), [`${best.result}.1`]);
    assert.ok(result.text.endsWith(`\n\nAlso relevant but not returned for space: archive L${start}–${start + 2}.`));
});

test("a passage already selected for another question costs nothing", async (t) => {
    const texts = ["A".repeat(2_000), "B".repeat(200), "C".repeat(200), "D".repeat(100), "E".repeat(2_000), "F".repeat(200), "G".repeat(100)];
    const { session, results } = outputs(t, ...texts);
    const probabilities = [{ q1: 1, q2: 1 }, { q1: 0.9 }, { q1: 0.8 }, { q1: 0.7 }, { q2: 0.9 }, { q2: 0.8 }, { q2: 0.7 }];
    const scores = Object.fromEntries(results.map((id, index) => [id, probabilities[index]]));
    const result = await setup(session, { scores }).recall(["one", "two"]);
    const kept = [0, 1, 2, 4, 5];
    assert.deepEqual(bodies(result), kept.map((index) => `${results[index]}.1`));
    assert.deepEqual(result.text.split("\n\n").map((block) => block.split("\n")[1]), kept.map((index) => texts[index]));
});

test("text that is already in the context is not returned", async (t) => {
    const session = createSession(t);
    session.user([{ type: "text", text: "Look at this picture." }, image]);
    session.tool("read", { path: "a" }, "an output in the context", { text: "Reading the file." });
    session.bash("npm test", "failed", { exitCode: 2, truncated: true, fullOutputPath: "/tmp/full.log" });
    session.custom("notes", "a note from an extension");
    session.manager.branchWithSummary(session.manager.getLeafId(), "Tried a patch.");
    const everything = { decide: () => ({ q1: 1 }) };
    assert.equal((await setup(session, everything).recall(["anything?"])).text, NOTHING);
    compacted(session);
    session.tool("read", { path: "b" }, "a kept output");
    const { text } = await setup(session, everything).recall(["anything?"]);
    assert.ok(text !== NOTHING && !text.includes("a kept output"));
});

test("inputs and outputs of earlier recalls are neither asked about nor sent", async (t) => {
    const session = createSession(t);
    const original = session.tool("read", { path: "a" }, "ALPHA result");
    session.tool("recall", { questions: ["EARLIER question"] }, "[EARLIER label]\nALPHA result", { text: "Asking the archive." });
    compacted(session);
    const { recall, registry } = setup(session, { decide: ({ instructions }) => (instructions.includes("Judge output") ? { q1: 1 } : { none: 1 }) });
    assert.deepEqual(bodies(await recall(["What is alpha?"])), [`${original.result}.1`]);
    for (const { state, questions } of registry.requests) {
        assert.ok(!state.includes("EARLIER") && !JSON.stringify(questions).includes("of recall"));
        assert.ok(state.includes("Asking the archive."), "the assistant's text beside the call stays");
    }
});

test("a passage that an earlier recall brought back into the context is not returned again", async (t) => {
    const { session, results } = outputs(t, "ALPHA result", "BETA result");
    const { recall } = setup(session, { scores: { [results[0]]: { q1: 0.9 }, [results[1]]: { q1: 0.8 } } });
    const first = await recall(["q"]);
    assert.deepEqual(bodies(first), results.map((id) => `${id}.1`));
    session.tool("recall", { questions: ["q"] }, first.text.split("\n\n")[0]);
    assert.deepEqual(bodies(await recall(["q"])), [`${results[1]}.1`]);
});

test("of passages with the same text only the newest is asked about, and it takes one place", async (t) => {
    const { session, results } = outputs(t, "SAME", "SAME", "second", "SAME", "third");
    const scores = Object.fromEntries([1, 1, 0.5, 0.9, 0.4].map((q1, index) => [results[index], { q1 }]));
    const { recall, registry } = setup(session, { scores });
    assert.deepEqual(bodies(await recall(["q"])), [2, 3, 4].map((index) => `${results[index]}.1`));
    const asked = registry.requests.flatMap(({ questions }) => Object.keys(questions));
    assert.deepEqual(results.map((id) => asked.includes(`${id}.1`)), [false, false, true, true, true]);
});

test("every part of a long output can be returned, also the middle of an excerpt", async (t) => {
    const session = createSession(t);
    const long = lines(60, "LONG");
    const { result } = session.tool("read", { path: "a" }, long);
    const excerpt = "H".repeat(300) + "MIDDLE".repeat(100) + "T".repeat(300);
    const shortened = session.tool("read", { path: "b" }, excerpt).result;
    compacted(session, `${"H".repeat(300)}\n[… lines 1–1 omitted …]\n${"T".repeat(300)}`);
    const archive = buildArchive(session.entries()).text;
    const scores = { [`${result}.3`]: { q1: 0.9 }, "041 LONG": { q1: 0.9 }, [shortened]: { q2: 0.8 } };
    const answer = await setup(session, { scores }).recall(["one", "two"]);
    assert.deepEqual(bodies(answer), [`${result}.3`, `${shortened}.1`]);
    assert.ok(answer.text.includes(`, its lines 41–60; archive L${lineOf(archive, "041 LONG")}–${lineOf(archive, "060 LONG")}]\n${lines(20, "LONG", 41)}`));
    assert.ok(answer.text.includes(excerpt));
});

test("later parts of long messages and tool inputs can be returned", async (t) => {
    const session = createSession(t);
    const user = session.user(lines(60, "SPLIT"));
    const args = { content: "A".repeat(2_000) + "B".repeat(2_000) + "C".repeat(2_000) };
    const write = session.tool("write", args, "ok");
    compacted(session);
    const archive = buildArchive(session.entries()).text;
    const { text } = await setup(session, { scores: { "021 SPLIT": { q1: 0.9 }, AAAB: { q2: 0.9 } } }).recall(["one", "two"]);
    const first = lineOf(archive, "021 SPLIT");
    assert.ok(text.includes(`[the user's message ${user}, its lines 21–40; archive L${first}–${first + 19}]\n${lines(20, "SPLIT", 21)}`));
    assert.ok(text.includes(`[input of tool call ${write.call}, write`));
    assert.ok(text.includes(JSON.stringify(args).slice(2_000, 4_000)));
});

test("only the active branch without harness lines is searched", async (t) => {
    const session = createSession(t);
    const start = session.user("go");
    session.tool("read", { path: "a" }, "FOREIGN output");
    session.manager.branch(start);
    session.custom("harness", "HARNESSLINE");
    session.tool("read", { path: "b" }, "ACTIVE output");
    compacted(session);
    const { recall, registry } = setup(session, { decide: () => ({ q1: 1 }) });
    const { text } = await recall(["q"]);
    assert.ok(text.includes("ACTIVE output"));
    for (const hidden of ["FOREIGN", "HARNESSLINE"]) {
        assert.ok(!text.includes(hidden));
        for (const { state } of registry.requests) assert.ok(!state.includes(hidden));
        assert.ok(readFileSync(session.archiveFile, "utf8").includes(hidden));
    }
});

test("removed content is not returned and replaced content only in its replaced form", async (t) => {
    const session = createSession(t);
    session.user("go");
    const removed = session.tool("read", { path: "a" }, "REMOVED");
    const replaced = session.tool("read", { path: "b" }, "ORIGINAL one\nORIGINAL two");
    session.edit(removed.result, null);
    session.edit(replaced.result, "REPLACED");
    compacted(session);
    const archive = buildArchive(session.entries()).text;
    const { recall, registry } = setup(session, { scores: { [removed.result]: { q1: 0.9 }, [replaced.result]: { q1: 0.9 } } });
    const { text } = await recall(["q"]);
    const start = lineOf(archive, `[output ${replaced.result}]`);
    assert.match(text, new RegExp(`^\\[output ${replaced.result}@[0-9a-f]{12} of read \\{"path":"b"\\}; archive L${start}–${start + 2}\\]\\nREPLACED$`));
    for (const { state } of registry.requests) assert.ok(!state.includes("REMOVED") && !state.includes("ORIGINAL"));
});

test("an output label previews at most 160 characters of the visible call only", async (t) => {
    const session = createSession(t);
    session.user("go");
    const long = session.tool("read", { path: `LONGPATH${"p".repeat(300)}` }, "FIRST output");
    const edited = session.tool("read", { path: "OLDPATH" }, "SECOND output");
    const removed = session.tool("read", { path: "GONEPATH" }, "THIRD output");
    const missing = session.result("missing", "read", "FOURTH output");
    session.edit(edited.assistant, [{ type: "toolCall", id: edited.callId, name: "read", arguments: { path: "NEWPATH" } }]);
    session.edit(removed.assistant, null);
    compacted(session);
    const scores = Object.fromEntries([long, edited, removed].map(({ result }) => [result, { q1: 0.9 }]));
    scores[missing] = { q2: 1 };
    const { text } = await setup(session, { scores }).recall(["q", "other"]);
    const preview = JSON.stringify({ path: `LONGPATH${"p".repeat(300)}` }).slice(0, 160);
    const labels = text.split("\n\n").map((block) => block.split("; archive ")[0]);
    assert.deepEqual(labels, [
        `[output ${long.result} of read ${preview}`,
        `[output ${edited.result} of read {"path":"NEWPATH"}`,
        `[output ${removed.result} of read`,
        `[output ${missing} of read`,
    ]);
    assert.deepEqual(text.split("\n\n").map((block) => block.split("\n")[1]), ["FIRST output", "SECOND output", "THIRD output", "FOURTH output"]);
});

test("every request holds the full questions and the evidence of the passages it asks about", async (t) => {
    const texts = Array.from({ length: 12 }, (_, index) => `${index}: `.padEnd(1_900, "x"));
    const { session, results } = outputs(t, ...texts);
    const questions = [`FIRST ${"long question ".repeat(100)}end`, "SECOND question"];
    const { recall, registry } = setup(session, { window: 8_000 });
    assert.equal((await recall(questions)).text, NOTHING);
    assert.ok(registry.requests.length > 1);
    const asked = new Set();
    for (const request of registry.requests) {
        for (const question of questions) assert.ok(request.state.includes(question));
        for (const { instructions, criteria } of Object.values(request.questions)) {
            assert.deepEqual(Object.keys(criteria), ["q1", "q2", "none"]);
            const index = results.findIndex((id) => instructions.includes(id));
            if (index < 0) continue;
            asked.add(index);
            assert.ok(request.state.includes(texts[index]));
        }
    }
    assert.equal(asked.size, texts.length);
});

test("a passage without a valid answer is not returned", async (t) => {
    const { session, results } = outputs(t, ...Array.from({ length: 10 }, (_, index) => `RESULT ${index}`));
    const { recall } = setup(session, {
        classify(model, { questions }) {
            const given = answers(questions, byMarker({ [results[0]]: { q1: 0.9 }, [results[1]]: { q1: 0.5 } }));
            delete given[`${results[0]}.1`];
            return resultOf(model, given);
        },
    });
    assert.deepEqual(bodies(await recall(["q"])), [`${results[1]}.1`]);
});

test("a failed request names the archive", async (t) => {
    const { session } = outputs(t, "ALPHA");
    const { recall, registry } = setup(session, { classify: (model) => resultOf(model, {}, { stopReason: "error", errorMessage: "HTTP 429" }) });
    await assert.rejects(recall(["q"]), { message: `recall failed: HTTP 429. The full session text is in ${session.archiveFile}; read it by line number.` });
    assert.equal(registry.requests.length, 1);
});

test("the usage of successful and failed calls is recorded for the decision model", async (t) => {
    const usage = usageOf({ input: 100, cost: 0.25 });
    for (const overrides of [{}, { stopReason: "error", errorMessage: "HTTP 429" }]) {
        const { recall, host } = setup(outputs(t, "ALPHA").session, {
            classify: (model, { questions }) => resultOf(model, answers(questions, () => ({ q1: 1 })), { usage, ...overrides }),
        });
        if (overrides.stopReason) await assert.rejects(recall(["q"]), /HTTP 429/);
        else assert.match((await recall(["q"])).text, /ALPHA/);
        assert.deepEqual(host.usages, [{ kind: "recall", provider: "openrouter", model: DECISION_MODEL, usage }]);
    }
});

test("a failed recall batch returns no partial passages and cancels stalled requests immediately", async (t) => {
    const { session } = outputs(t, lines(3_000, "BATCH"));
    const batch = partialBatch(t, { q1: 1 });
    const { recall } = setup(session, { window: 8_000, registry: batch.registry });
    await assert.rejects(promptly(recall(["q"])), (error) => {
        assert.equal(error.message, `recall failed: ${batch.reason}. The full session text is in ${session.archiveFile}; read it by line number.`);
        return true;
    });
    await batch.checkCancellation();
});

test("a failed archive write is an error with its reason", async (t) => {
    const { session } = outputs(t, "ALPHA");
    writeFileSync(session.archiveDir, "a file blocks the directory");
    const { recall, registry } = setup(session);
    await assert.rejects(recall(["q"]), /recall could not write the archive: ./);
    assert.equal(registry.requests.length, 0);
});

test("a --no-session session has no archive to ask", async (t) => {
    const session = createSession(t, { persisted: false });
    session.user("go");
    const { recall, registry } = setup(session);
    await assert.rejects(recall(["q"]), { message: "recall has no archive: this session is not saved (--no-session)." });
    assert.equal(registry.requests.length, 0);
    assert.equal(hasArchive(session), false);
});

test("a cancelled call ends with the reason of its signal", async (t) => {
    const { recall } = setup(outputs(t, "ALPHA").session, { classify: () => new Promise(() => {}) });
    const controller = new AbortController();
    const rejected = assert.rejects(recall(["q"], controller.signal), (error) => error === controller.signal.reason);
    await settle();
    controller.abort(new Error("cancelled by the user"));
    await rejected;
});

test("recall consumes previews by ID even when parallel results arrive in reverse order", async (t) => {
    const session = createSession(t);
    const calls = ["a", "b"].map((id) => ({ type: "toolCall", id, name: "read", arguments: { path: id } }));
    session.assistant(calls);
    const b = session.result("b", "read", "second");
    const a = session.result("a", "read", "first");
    const removed = session.assistant(calls.slice(0, 1));
    const orphan = session.result("a", "read", "orphan");
    session.edit(removed, null);
    const { recall, registry } = setup(compacted(session), { decide: ({ instructions }) => instructions.includes("Judge output") ? { q1: 1 } : { none: 1 } });
    const { text } = await recall(["what happened?"]);
    const request = registry.requests[0];
    for (const visible of [text, request.state, Object.values(request.questions).map(({ instructions }) => instructions).join("\n")]) {
        assert.ok(visible.includes(`output ${a} of read {"path":"a"}`));
        assert.ok(visible.includes(`output ${b} of read {"path":"b"}`));
        assert.ok(visible.includes(`output ${orphan} of read`) && !visible.includes(`output ${orphan} of read {`));
    }
});

test("scoring IDs distinguish same-line passages with identical prefixes without changing returned labels", async (t) => {
    const session = createSession(t);
    const first = "x".repeat(1_999) + "A";
    const second = "x".repeat(1_999) + "B";
    const entry = session.user(first + second);
    const { recall, registry } = setup(compacted(session), { decide: ({ instructions }) => instructions.includes(`[passage ${entry}.2]`) ? { q1: 1 } : { none: 1 } });
    const result = await recall(["which ends in B?"]);
    const [{ questions, state }] = registry.requests;
    for (const [id, evidence] of [[`${entry}.1`, first], [`${entry}.2`, second]]) {
        assert.ok(questions[id].instructions.includes(`[passage ${id}]`));
        assert.ok(state.includes(`[passage ${id}] [the user's message ${entry}, its lines 1–1]\n${evidence}`));
    }
    assert.equal(result.text, `[the user's message ${entry}, its lines 1–1; archive L1–1]\n${second}`);
});

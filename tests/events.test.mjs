import assert from "node:assert/strict";
import { readdirSync, writeFileSync } from "node:fs";
import test from "node:test";
import { getCurrentSystemMessage } from "@earendil-works/pi-ai";
import { estimateTokens } from "@earendil-works/pi-coding-agent";
import { combineUsage } from "../classifier.ts";
import extension from "../index.ts";
import harness from "./fixtures/harness.mjs";
import {
    answers, assertWithinLimits, byUnit, captureStderr, chatModel, createContext, createHost, createRegistry, createSession, DECISION_MODEL, decisionModel, hasArchive,
    lines, longSession, newestSize, partialBatch, promptly, resultOf, settle, SMALL_TRIGGER, spaceOf, turnEndEvent, usageOf,
} from "./helpers.mjs";

const TRIGGER = SMALL_TRIGGER.decisionCompaction.triggerTokens;
const LIMIT = Math.floor(0.35 * TRIGGER) * 2;
const failing = (usage) => createRegistry({ classify: (model) => resultOf(model, {}, { stopReason: "error", errorMessage: "HTTP 429", usage }) });
const unusable = () => createRegistry({ model: decisionModel({ contextWindow: 65_536 }) });

/** Loads the extension for a long session at its trigger. Startup notices are dropped. */
async function start(t, { session = longSession(t), registry = createRegistry(), settings = {}, tokens = TRIGGER, model, usageWindow, signal, hasUI, factories = [extension] } = {}) {
    const ctx = createContext(session, { registry, tokens, model, usageWindow, signal, hasUI });
    const host = createHost({ ...SMALL_TRIGGER, ...settings, compaction: { keepRecentTokens: 1_000, ...settings.compaction } });
    for (const factory of factories) host.load(factory);
    await host.emit({ type: "session_start", reason: "startup" }, ctx);
    ctx.notices.length = 0;
    return { ctx, host, registry, session, turnEnd: (overrides) => host.turnEnd(session, ctx, overrides) };
}

const fileOps = () => ({ read: new Set(), written: new Set(), edited: new Set() });

/** Pi's own compaction request. `tokensBefore` defaults to the trigger. */
function beforeCompact({ host, ctx, session }, { reason = "threshold", tokensBefore = TRIGGER, signal = new AbortController().signal, ...overrides } = {}) {
    const preparation = { tokensBefore, fileOps: fileOps(), messagesToSummarize: [], turnPrefixMessages: [] };
    const event = { type: "session_before_compact", reason, willRetry: reason === "overflow", signal, branchEntries: session.branch(), preparation, ...overrides };
    return host.emit(event, ctx).then((result) => ({ result, event }));
}

/** The turn that follows a compaction. Pi has redrawn the chat by then. */
const nextTurn = ({ host, ctx }) => host.emit({ type: "turn_start", turnIndex: 1, timestamp: 1 }, ctx);

const kindOf = (draft) => draft?.details.decisionCompaction.kind;

test("a completed turn exactly at the trigger compacts and one below it does not", async (t) => {
    const at = await start(t);
    const { drafts } = await at.turnEnd();
    assert.deepEqual(drafts.map(({ type }) => type), ["compaction"]);
    assert.equal(kindOf(drafts[0]), "decision");
    assert.deepEqual(at.ctx.notices, []);
    const below = await start(t, { tokens: TRIGGER - 1 });
    assert.deepEqual((await below.turnEnd()).drafts, []);
    assert.equal(below.registry.requests.length, 0);
});

test("the trigger ignores Pi's own threshold in both directions", async (t) => {
    const later = await start(t, { settings: { compaction: { reserveTokens: 1_000 } } });
    assert.equal((await later.turnEnd()).drafts.length, 1);
    const earlier = await start(t, { settings: { compaction: { reserveTokens: 995_000 } }, tokens: TRIGGER - 1 });
    assert.deepEqual((await earlier.turnEnd()).drafts, []);
});

for (const [name, factories] of Object.entries({ before: [harness, extension], after: [extension, harness] })) {
    test(`earlier drafts are kept and the task continues when the harness runs ${name} the extension`, async (t) => {
        const run = await start(t, { factories });
        const note = { type: "custom_message", customType: "notes", content: "earlier note", display: true };
        const { drafts, results } = await run.turnEnd({ drafts: [note] });
        assert.equal(drafts[0], note);
        assert.equal(drafts.filter(({ type }) => type === "compaction").length, 1);
        assert.equal(drafts.filter(({ customType }) => customType === "harness").length, 1);
        assert.equal(drafts.length, 3);
        for (const result of results) assert.ok(!("continue" in result));
        const { summary, firstKeptEntryId } = drafts.find(({ type }) => type === "compaction");
        const messages = drafts.filter(({ type }) => type === "custom_message");
        assert.ok(summary.length + newestSize(run.session, firstKeptEntryId, messages) <= LIMIT);
    });
}

test("an earlier handler's continuation survives compaction", async (t) => {
    const earlier = (pi) => pi.on("turn_end", () => ({ continue: true }));
    const run = await start(t, { factories: [earlier, extension] });
    const result = await run.turnEnd();
    assert.equal(kindOf(result.drafts[0]), "decision");
    assert.ok(!("continue" in result.results[1]));
    assert.equal(result.continue, true);
});

test("exactly 500 characters are reserved in either harness order and none for manual compaction", async (t) => {
    t.mock.timers.enable({ apis: ["Date"], now: 1_800_000_000_000 });
    const session = createSession(t);
    const user = session.user("go");
    const candidate = "K".repeat(2_000);
    const keep = session.tool("read", { path: "keep" }, candidate);
    session.tool("read", { path: "drop" }, "D".repeat(800));
    const last = session.tool("bash", { command: "test" }, "T".repeat(3_000));
    const note = { type: "custom_message", customType: "notes", content: "n".repeat(160), display: true };
    const registry = createRegistry({ decide: byUnit({ [keep.result]: { needed: 1 } }) });
    const manual = await start(t, { session, registry });
    // Measure the fixed introduction, archive path, file lists and cut note once. Only user text grows.
    const baseline = (await beforeCompact(manual, { reason: "manual" })).result.compaction;
    assert.equal(baseline.firstKeptEntryId, last.assistant);
    assert.ok(baseline.summary.includes(candidate));
    const free = LIMIT - baseline.summary.length - newestSize(session, last.assistant);
    for (const order of ["manual", "before", "after"]) {
        const factories = order === "before" ? [harness, extension] : [extension, harness];
        const run = await start(t, { session, registry, factories });
        let extra = 0;
        if (order !== "manual") {
            const { drafts } = await run.turnEnd({ drafts: [note] });
            const index = drafts.findIndex(({ type }) => type === "compaction");
            assert.equal(index, order === "before" ? 2 : 1);
            extra = 500 + drafts.slice(0, index).reduce((sum, draft) => sum + spaceOf({ role: "custom", content: draft.content }), 0);
        }
        for (const over of [0, 1]) {
            session.edit(user, "go" + "u".repeat(free - extra + over));
            const compact = order === "manual"
                ? (await beforeCompact(manual, { reason: "manual" })).result.compaction
                : (await run.turnEnd({ drafts: [note] })).drafts.find(({ type }) => type === "compaction");
            assert.equal(kindOf(compact), "decision");
            assert.equal(compact.firstKeptEntryId, last.assistant);
            assert.equal(compact.summary.includes(candidate), over === 0, `${order}: ${over} characters over`);
        }
        session.edit(user, "go");
    }
});

test("messages of earlier handlers count toward the trigger", async (t) => {
    const run = await start(t, { tokens: TRIGGER - 25 });
    const note = (length) => ({ type: "custom_message", customType: "notes", content: "n".repeat(length), display: true });
    assert.equal((await run.turnEnd({ drafts: [note(96)] })).drafts.length, 1);
    assert.equal((await run.turnEnd({ drafts: [note(100)] })).drafts.length, 2);
});

/** Session messages with two system messages, and the estimate that folds them into one. */
function projected(session, drafts) {
    const { context } = turnEndEvent(session, drafts);
    const contextMessages = [
        { role: "system", content: "prompt ".repeat(50), sections: { tools: "old ".repeat(100) }, timestamp: 1 }, ...context.contextMessages, { role: "system", content: "", sections: { tools: "new" }, timestamp: 2 },
    ];
    const messages = [getCurrentSystemMessage(contextMessages), ...contextMessages.filter(({ role }) => role !== "system")];
    return { context: { ...context, contextMessages }, estimate: messages.reduce((sum, message) => sum + estimateTokens(message), 0) };
}

test("a draft edit replaces Pi's estimate with one that counts the effective system message once", async (t) => {
    const session = longSession(t);
    const drafts = [
        { type: "context_edit", targetId: session.tools[0].result, replacement: { content: "short" } }, { type: "custom_message", customType: "notes", content: "n".repeat(400), display: true },
    ];
    const { context, estimate } = projected(session, drafts);
    for (const [triggerTokens, compacted] of [[estimate, true], [estimate + 1, false]]) {
        const run = await start(t, { session, tokens: 900_000, settings: { decisionCompaction: { triggerTokens } } });
        const result = await run.turnEnd({ drafts, context });
        assert.equal(result.drafts.some(({ type }) => type === "compaction"), compacted, `trigger ${triggerTokens}`);
    }
});

test("an unknown context size is estimated from the projected messages", async (t) => {
    const session = longSession(t);
    const { context, estimate } = projected(session, []);
    for (const [triggerTokens, compacted] of [[estimate, true], [estimate + 1, false]]) {
        const run = await start(t, { session, tokens: null, settings: { decisionCompaction: { triggerTokens } } });
        assert.equal((await run.turnEnd({ context })).drafts.length === 1, compacted, `trigger ${triggerTokens}`);
    }
});

/** A long session whose last response stopped at a length limit. */
function lengthStop(t, { output, toolResult = false, model = "chat" }) {
    const session = longSession(t);
    const content = [{ type: "text", text: "Partial answer" }, ...(toolResult ? [{ type: "toolCall", id: "cut", name: "read", arguments: { path: "a" } }] : [])];
    session.assistant(content, { stopReason: "length", model, usage: usageOf({ output }) });
    if (toolResult) session.result("cut", "read", "ok");
    return session;
}

test("only a recoverable length stop is left to Pi's overflow recovery", async (t) => {
    const chat = chatModel({ maxTokens: 1_000 });
    const router = chatModel({ id: "router", api: "pi-virtual", maxTokens: 0 });
    const models = [chat, router];
    for (const [name, stop, model, compacted] of [
        ["below the output limit", { output: 999 }, chat, false],
        ["below the output limit of the model behind a virtual one", { output: 999 }, router, false],
        ["at the output limit", { output: 1_000 }, chat, true],
        ["at the output limit behind a virtual model", { output: 1_000 }, router, true],
        ["with tool results", { output: 999, toolResult: true }, chat, true],
        ["from another model", { output: 999, model: "previous" }, chat, true],
    ]) {
        const run = await start(t, { session: lengthStop(t, stop), model, registry: createRegistry({ models }) });
        assert.equal((await run.turnEnd()).drafts.length === 1, compacted, name);
    }
});

test("length recovery ignores responses at or before the latest active compaction", async (t) => {
    for (const offset of [-1, 0, 1]) {
        const session = longSession(t);
        const compact = () => session.manager.appendCompaction("earlier", session.tools[0].assistant, 1);
        const previous = compact();
        const latest = compact();
        const time = Date.parse(session.entry(latest).timestamp);
        session.entry(previous).timestamp = new Date(time - 100).toISOString();
        const foreign = compact();
        session.entry(foreign).timestamp = new Date(time + 100).toISOString();
        session.manager.branch(latest);
        session.assistant("Partial answer", { timestamp: time + offset, stopReason: "length", usage: usageOf({ output: 10 }) });
        const run = await start(t, { session });
        assert.equal((await run.turnEnd()).drafts.length, offset <= 0 ? 1 : 0, `offset ${offset}`);
        run.ctx.tokens = TRIGGER - 1;
        assert.deepEqual((await run.turnEnd()).drafts, []);
    }
});

test("a response hidden by a draft edit is not left to Pi's recovery", async (t) => {
    const session = lengthStop(t, { output: 999 });
    const run = await start(t, { session, model: chatModel({ maxTokens: 1_000 }), settings: { decisionCompaction: { triggerTokens: 100 } } });
    const drafts = [{ type: "context_edit", targetId: session.manager.getLeafId(), replacement: null }];
    assert.deepEqual((await run.turnEnd({ drafts })).drafts.map(({ type }) => type), ["context_edit", "compaction"]);
});

test("nothing starts after a completed turn when automatic compaction cannot run", async (t) => {
    for (const [name, options, overrides] of [
        ["disabled", { settings: { compaction: { enabled: false } } }],
        ["trigger not positive", { model: chatModel({ contextWindow: 5_000 }), settings: { compaction: { reserveTokens: 5_000 } } }],
        ["window unknown", { model: chatModel({ contextWindow: 0 }) }],
        ["aborted turn", {}, { outcome: "aborted" }],
        ["failed turn", {}, { outcome: "error" }],
        ["compacted by another handler", {}, { drafts: [{ type: "compaction", summary: "other", firstKeptEntryId: null }] }],
    ]) {
        const run = await start(t, options);
        const { drafts } = await run.turnEnd(overrides);
        assert.deepEqual(drafts, overrides?.drafts ?? [], name);
        assert.equal(run.registry.requests.length + run.registry.summaries.length, 0, name);
        assert.deepEqual(run.ctx.notices, [], name);
    }
});

test("a failed request warns once and starts Pi compaction at the same point", async (t) => {
    const run = await start(t, { registry: failing() });
    const { drafts } = await run.turnEnd();
    assert.equal(run.registry.requests.length, 2);
    assert.equal(kindOf(drafts[0]), "pi");
    assert.ok(drafts[0].summary.includes("PI SUMMARY"));
    assert.equal(drafts[0].usage.cost.total, 0.5);
    assert.deepEqual(run.ctx.notices, [], "the redraw after the compaction would remove a warning shown now");
    await nextTurn(run);
    await nextTurn(run);
    assert.deepEqual(run.ctx.notices, [{ message: "pi-decision-compaction: HTTP 429; fell back to Pi compaction.", type: "warning" }]);
    assert.equal(hasArchive(run.session), false);
});

test("the selected classifier ID and window govern decision request splitting", async (t) => {
    const session = createSession(t);
    session.user("go");
    // Escaping makes the request larger than the smaller window allows without reaching the question limit.
    session.tool("read", { path: "big" }, lines(4_000, "\\".repeat(80)));
    session.assistant("Done.");
    for (const contextWindow of [262_144, 524_288]) {
        const id = `fixture/decider-${contextWindow}`;
        const registry = createRegistry({ model: decisionModel({ id, contextWindow }) });
        const settings = { decisionModel: DECISION_MODEL, decisionCompaction: { triggerTokens: TRIGGER, decisionModel: id } };
        const run = await start(t, { session, registry, settings });
        assert.equal(kindOf((await run.turnEnd()).drafts[0]), "decision");
        assert.ok(contextWindow === 262_144 ? registry.requests.length > 2 : registry.requests.length === 2);
        assertWithinLimits(registry.requests, contextWindow, id);
        for (const { model } of registry.requests) assert.equal(model.id, id);
        const asked = registry.requests.flatMap(({ questions }) => Object.keys(questions));
        assert.equal(asked.length, 400, "every question is asked in two orders");
        assert.equal(new Set(asked).size, 200);
    }
});

/** A session that needs several scoring requests. Escaping doubles the serialized size, so even a two-worker scheduler needs at least two batches. */
function splitSession(t) {
    const session = createSession(t);
    session.user("go");
    for (let i = 0; i < 4; i++) session.tool("read", { path: String(i) }, `${i}${"\\".repeat(300_000)}`);
    session.assistant("Done.");
    return session;
}

test("a failed request discards partial scores and starts Pi compaction without waiting for siblings", async (t) => {
    const session = splitSession(t);
    const batch = partialBatch(t, { dead: 1 });
    const run = await start(t, { session, registry: batch.registry });
    const { drafts } = await promptly(run.turnEnd());
    assert.deepEqual(drafts.map(kindOf), ["pi"]);
    assert.ok(drafts[0].summary.includes("PI SUMMARY"));
    assert.equal(hasArchive(session), false);
    await batch.checkCancellation();
    await nextTurn(run);
    assert.deepEqual(run.ctx.notices, [{ type: "warning", message: `pi-decision-compaction: ${batch.reason}; fell back to Pi compaction.` }]);
});

test("without a UI the failure warning goes to stderr", async (t) => {
    const run = await start(t, { registry: failing(), hasUI: false });
    assert.equal(await captureStderr(() => run.turnEnd()), "pi-decision-compaction: HTTP 429; fell back to Pi compaction.\n");
});

test("a Pi compaction that fails or is cancelled at turn end shows the failure warning at once", async (t) => {
    const warning = "pi-decision-compaction: HTTP 429; fell back to Pi compaction.";
    for (const cancelled of [false, true]) {
        const controller = new AbortController();
        const registry = failing();
        const { streamSimple } = createRegistry({
            summarize() {
                if (cancelled) controller.abort();
                return { stopReason: cancelled ? "aborted" : "error", errorMessage: "bad request" };
            },
        });
        const run = await start(t, { registry: Object.assign(registry, { streamSimple }), signal: controller.signal });
        assert.deepEqual((await run.turnEnd()).drafts, []);
        assert.deepEqual(run.ctx.notices[0], { message: warning, type: "warning" });
        assert.deepEqual(run.ctx.notices.slice(1).map(({ type }) => type), cancelled ? [] : ["error"]);
    }
});

test("a failed archive write warns once and starts Pi compaction", async (t) => {
    const run = await start(t);
    writeFileSync(run.session.archiveDir, "a file blocks the directory");
    const { drafts } = await run.turnEnd();
    assert.equal(kindOf(drafts[0]), "pi");
    await nextTurn(run);
    assert.equal(run.ctx.notices.length, 1);
    assert.match(run.ctx.notices[0].message, /the archive could not be written: /);
});

test("Pi compaction runs silently when decision compaction does not apply", async (t) => {
    const crowded = longSession(t);
    crowded.user("u".repeat(LIMIT));
    crowded.assistant("Done.");
    const uncut = createRegistry({ decide: () => ({ needed: 1 }) });
    for (const [reason, options, asked] of [
        ["nothing would be cut", { registry: uncut, tokens: 100_000, settings: { decisionCompaction: { triggerTokens: 100_000 } } }, true],
        ["the result is over the limit", { session: crowded }, true],
        ["no usable decision model", { registry: unusable() }, false],
    ]) {
        const session = options.session ?? longSession(t);
        const run = await start(t, { ...options, session });
        const [draft] = (await run.turnEnd()).drafts;
        assert.equal(kindOf(draft), "pi", reason);
        assert.equal(draft.details.decisionCompaction.reason, reason);
        assert.deepEqual(run.ctx.notices, [], reason);
        assert.equal(run.registry.requests.length, asked ? 2 : 0, reason);
    }
});

test("a --no-session session uses Pi compaction at the same trigger and writes no file", async (t) => {
    const session = longSession(t, { persisted: false });
    const run = await start(t, { session });
    const [draft] = (await run.turnEnd()).drafts;
    assert.deepEqual(draft.details.decisionCompaction, { version: 1, kind: "pi", reason: "the session is not saved" });
    assert.equal(run.registry.requests.length, 0);
    assert.deepEqual(run.ctx.notices, []);
    assert.deepEqual(readdirSync(session.agentDir), []);
    const manual = await beforeCompact(run, { reason: "manual" });
    assert.equal(manual.result, undefined);
    assert.equal(run.registry.requests.length, 0);
    run.ctx.tokens = TRIGGER - 1;
    assert.deepEqual((await run.turnEnd()).drafts, []);
});

test("nothing happens when neither compaction has anything to compact", async (t) => {
    const session = createSession(t);
    session.user("go");
    session.manager.appendCompaction("SUMMARY", session.assistant("Answer."), 10);
    const run = await start(t, { session });
    assert.deepEqual((await run.turnEnd()).drafts, []);
    assert.deepEqual(run.ctx.notices, []);
    assert.equal(run.registry.summaries.length, 0);
});

test("a failed Pi compaction reports the error and blocks Pi's check until a turn starts or the run settles", async (t) => {
    for (const release of [{ type: "turn_start", turnIndex: 1, timestamp: 1 }, { type: "agent_settled", aborted: false }]) {
        const registry = createRegistry({ model: decisionModel({ contextWindow: 65_536 }), summarize: () => ({ stopReason: "error", errorMessage: "bad request" }) });
        const run = await start(t, { registry });
        const count = run.session.entries().length;
        assert.deepEqual((await run.turnEnd()).drafts, []);
        assert.equal(run.session.entries().length, count);
        assert.equal(run.ctx.notices.length, 1);
        assert.equal(run.ctx.notices[0].type, "error");
        assert.match(run.ctx.notices[0].message, /^pi-decision-compaction: Pi compaction failed: .*bad request/);
        assert.deepEqual((await beforeCompact(run)).result, { cancel: true });
        for (const reason of ["manual", "overflow"]) assert.equal((await beforeCompact(run, { reason })).result, undefined, reason);
        await run.host.emit(release, run.ctx);
        assert.equal((await beforeCompact(run)).result, undefined, release.type);
    }
});

test("Escape after a completed turn cancels both compactions without a message", async (t) => {
    for (const step of ["decision", "pi"]) {
        const controller = new AbortController();
        const aborted = { stopReason: "aborted" };
        const abort = () => {
            controller.abort();
            return aborted;
        };
        const registry = step === "decision"
            ? createRegistry({ classify: (model) => resultOf(model, {}, abort()) })
            : createRegistry({ model: decisionModel({ contextWindow: 65_536 }), summarize: abort });
        const run = await start(t, { registry, signal: controller.signal });
        assert.deepEqual((await run.turnEnd()).drafts, [], step);
        assert.deepEqual(run.ctx.notices, [], step);
        assert.equal(registry.summaries.length, step === "decision" ? 0 : 1);
        assert.deepEqual((await beforeCompact(run)).result, { cancel: true }, step);
    }
});

test("Pi's threshold check is cancelled below the trigger and used at or above it", async (t) => {
    const run = await start(t);
    assert.deepEqual((await beforeCompact(run, { tokensBefore: TRIGGER - 1 })).result, { cancel: true });
    assert.equal(run.registry.requests.length, 0);
    // Pi reports even an extension cancellation before another attempt can start.
    await run.host.emit({ type: "session_compact_failed", reason: "threshold", aborted: true, willRetry: false, fromExtension: false }, run.ctx);
    assert.deepEqual((await beforeCompact(run)).result, { cancel: true });
    assert.equal(run.registry.requests.length, 0);
    await run.host.emit({ type: "turn_start", turnIndex: 1, timestamp: 1 }, run.ctx);
    const { result } = await beforeCompact(run);
    assert.equal(kindOf(result.compaction), "decision");
    assert.equal(result.compaction.tokensBefore, TRIGGER);
    assert.ok(result.compaction.summary.length + newestSize(run.session, result.compaction.firstKeptEntryId) <= LIMIT);
});

test("/compact and overflow recovery are never cancelled for size", async (t) => {
    const run = await start(t);
    for (const reason of ["manual", "overflow"]) {
        const { result } = await beforeCompact(run, { reason, tokensBefore: 100 });
        assert.equal(kindOf(result.compaction), "decision", reason);
        assert.equal(result.compaction.tokensBefore, 100);
    }
});

test("without a trigger Pi's check is cancelled and /compact uses Pi compaction", async (t) => {
    const run = await start(t, { model: chatModel({ contextWindow: 5_000 }), settings: { compaction: { reserveTokens: 5_000 } } });
    assert.deepEqual((await beforeCompact(run, { tokensBefore: 900_000 })).result, { cancel: true });
    for (const reason of ["manual", "overflow"]) assert.equal((await beforeCompact(run, { reason })).result, undefined);
    assert.equal(run.registry.requests.length, 0);
});

test("/compact still works when automatic compaction is disabled", async (t) => {
    const run = await start(t, { settings: { compaction: { enabled: false } } });
    assert.equal(kindOf((await beforeCompact(run, { reason: "manual" })).result.compaction), "decision");
});

test("/compact instructions are part of the scoring request", async (t) => {
    const run = await start(t);
    await beforeCompact(run, { reason: "manual", customInstructions: "Keep the AUTH findings." });
    assert.ok(run.registry.requests.length > 0);
    for (const { state } of run.registry.requests) assert.ok(state.includes("Keep the AUTH findings."));
});

test("a failed decision compaction leaves Pi's own compaction running with the inherited file lists", async (t) => {
    const session = longSession(t);
    session.manager.appendCompaction("TRIMMED", session.last.assistant, 10, {
        readFiles: ["early.ts"], modifiedFiles: ["changed.ts"], decisionCompaction: { version: 1, kind: "decision", archive: "/archive", cut: {} },
    }, true);
    session.assistant("More work.");
    const run = await start(t, { session, registry: failing() });
    const { result, event } = await beforeCompact(run, { reason: "overflow" });
    assert.equal(result, undefined);
    assert.deepEqual(event.preparation.fileOps, { read: new Set(["early.ts"]), written: new Set(), edited: new Set(["changed.ts"]) });
});

test("files of shell commands reach the lists of the compaction that Pi continues", async (t) => {
    const run = await start(t, { registry: unusable() });
    const messages = (command) => [{ role: "assistant", content: [{ type: "toolCall", id: command, name: "bash", arguments: { command } }] }];
    const preparation = { tokensBefore: TRIGGER, fileOps: fileOps(), messagesToSummarize: messages("cat src/a.ts"), turnPrefixMessages: messages("rm src/b.ts") };
    assert.equal((await beforeCompact(run, { reason: "manual", preparation })).result, undefined);
    assert.deepEqual(preparation.fileOps, { read: new Set(["src/a.ts"]), written: new Set(), edited: new Set(["src/b.ts"]) });
});

const COST = usageOf({ input: 100, output: 10, cost: 0.25 });
/** The usage of a session that fits one request, which is sent in two orders. */
const BOTH = combineUsage(COST, COST);

test("a decision compaction carries its usage and its record at both events", async (t) => {
    const run = await start(t, { registry: createRegistry({ classify: (model, { questions }) => resultOf(model, answers(questions, () => ({ dead: 1 })), { usage: COST }) }) });
    const [draft] = (await run.turnEnd()).drafts;
    const { result } = await beforeCompact(run, { reason: "manual" });
    for (const { usage, details } of [draft, result.compaction]) {
        assert.equal(usage.cost.total, 0.5);
        assert.equal(usage.input, 200);
        const { kind, archive, attempt } = details.decisionCompaction;
        assert.deepEqual([kind, archive], ["decision", run.session.archiveFile]);
        assert.deepEqual([attempt.model, attempt.requests, attempt.usage], [DECISION_MODEL, 2, usage]);
        assert.ok(Number.isInteger(attempt.durationMs) && attempt.durationMs >= 0);
        assert.deepEqual(Object.keys(attempt.scores.byId), Object.keys(run.registry.requests[0].questions));
    }
    assert.deepEqual(run.host.usages, [], "the compaction entry already counts the usage");
});

test("the usage of a failed attempt is added to the Pi compaction after it", async (t) => {
    const run = await start(t, { registry: failing(COST) });
    const [{ usage, details }] = (await run.turnEnd()).drafts;
    // The fake chat model reports 7 input and 3 output tokens for 0.5.
    assert.deepEqual([usage.input, usage.output, usage.totalTokens, usage.cost.total], [207, 23, 230, 1]);
    const { reason, attempt } = details.decisionCompaction;
    assert.equal(reason, "HTTP 429");
    assert.deepEqual([attempt.model, attempt.requests, attempt.usage.cost.total, "scores" in attempt], [DECISION_MODEL, 2, 0.5, false]);
    assert.deepEqual(run.host.usages, []);
});

test("usage without a compaction entry of this extension is recorded on its own", async (t) => {
    const record = (note, usage = BOTH) => [{ kind: "decision_compaction", provider: "openrouter", model: DECISION_MODEL, usage, note }];
    const continued = await start(t, { registry: failing(COST) });
    assert.equal((await beforeCompact(continued, { reason: "manual" })).result, undefined);
    assert.deepEqual(continued.host.usages, record("HTTP 429"));

    const { streamSimple } = createRegistry({ summarize: () => ({ stopReason: "error", errorMessage: "bad request" }) });
    const failed = await start(t, { registry: Object.assign(failing(COST), { streamSimple }) });
    assert.deepEqual((await failed.turnEnd()).drafts, []);
    assert.deepEqual(failed.host.usages, record("HTTP 429"));

    const controller = new AbortController();
    const registry = createRegistry({
        async classify(model, { questions }) {
            if (registry.requests.length === 1) return resultOf(model, answers(questions, () => ({ dead: 1 })), { usage: COST });
            await settle();
            controller.abort();
            return resultOf(model, {}, { stopReason: "aborted" });
        },
    });
    const cancelled = await start(t, { session: splitSession(t), registry, signal: controller.signal });
    assert.deepEqual((await cancelled.turnEnd()).drafts, []);
    assert.deepEqual(cancelled.host.usages, record("cancelled", COST));
});

test("a turn-end Pi compaction keeps the file lists of the earlier decision compaction", async (t) => {
    const session = longSession(t);
    const first = await start(t, { session });
    const [{ summary, firstKeptEntryId, details }] = (await first.turnEnd()).drafts;
    session.manager.appendCompaction(summary, firstKeptEntryId, 10, details, true);
    session.tool("edit", { path: "src/file1.ts" }, "ok");
    session.tool("read", { path: "src/new.ts" }, lines(60, "NEW"));
    session.assistant("Done.");
    const second = await start(t, { session, registry: failing(), settings: { compaction: { keepRecentTokens: 1 } } });
    const [draft] = (await second.turnEnd()).drafts;
    assert.equal(kindOf(draft), "pi");
    assert.deepEqual(draft.details.readFiles, [0, 2, 3, 4, 5].map((index) => `src/file${index}.ts`).concat("src/new.ts"));
    assert.deepEqual(draft.details.modifiedFiles, ["src/file1.ts"]);
});

test("cancelling a compaction that Pi started applies neither compaction", async (t) => {
    const controller = new AbortController();
    const registry = createRegistry({
        classify(model) {
            controller.abort();
            return resultOf(model, {}, { stopReason: "aborted" });
        },
    });
    const run = await start(t, { registry });
    assert.deepEqual((await beforeCompact(run, { reason: "manual", signal: controller.signal })).result, { cancel: true });
    assert.deepEqual(run.ctx.notices, []);
});

test("only a failed threshold compaction blocks the next threshold check", async (t) => {
    const run = await start(t);
    const failed = (reason) => run.host.emit({ type: "session_compact_failed", reason, aborted: false, willRetry: false, fromExtension: false, errorMessage: "failed" }, run.ctx);
    for (const reason of ["manual", "overflow"]) await failed(reason);
    assert.equal(kindOf((await beforeCompact(run)).result.compaction), "decision");
    await failed("threshold");
    assert.deepEqual((await beforeCompact(run)).result, { cancel: true });
    assert.equal(kindOf((await beforeCompact(run, { reason: "overflow" })).result.compaction), "decision");
});

test("Pi fallback uses the current model's keepRecentTokens override at the cut point", async (t) => {
    const session = longSession(t);
    const compaction = { keepRecentTokens: 1, modelOverrides: { "fixture/chat": { keepRecentTokens: 2_000 } } };
    const run = await start(t, { session, settings: { compaction }, registry: unusable() });
    // One large result is about 1,500 Pi tokens. Crossing 2,000 in the preceding result retains the next call.
    const overridden = (await run.turnEnd()).drafts[0];
    assert.equal(kindOf(overridden), "pi");
    assert.equal(overridden.firstKeptEntryId, session.tools[5].assistant);
    run.ctx.model = chatModel({ id: "other" });
    const ordinary = (await run.turnEnd()).drafts[0];
    assert.equal(ordinary.firstKeptEntryId, session.last.assistant);
    assert.equal(run.registry.summaries.at(-1).model.id, "other");
});

test("a virtual selection uses the routed usage window for the trigger", async (t) => {
    const model = chatModel({ api: "pi-virtual", id: "router" });
    const run = await start(t, { model, usageWindow: 8_000, settings: { compaction: { reserveTokens: 2_000 } }, tokens: 5_999 });
    assert.deepEqual((await run.turnEnd()).drafts, []);
    run.ctx.tokens = 6_000;
    assert.equal(kindOf((await run.turnEnd()).drafts[0]), "decision");
});

test("the trigger follows a model switch", async (t) => {
    const run = await start(t, { settings: { compaction: { reserveTokens: 2_000 } }, tokens: 6_000 });
    assert.deepEqual((await run.turnEnd()).drafts, []);
    run.ctx.model = chatModel({ contextWindow: 8_000 });
    assert.equal((await run.turnEnd()).drafts.length, 1);
});

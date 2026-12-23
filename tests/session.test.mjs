import assert from "node:assert/strict";
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import test from "node:test";
import { fauxAssistantMessage, fauxProvider, fauxToolCall } from "@earendil-works/pi-ai";
import { createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager } from "@earendil-works/pi-coding-agent";
import extension from "../index.ts";
import { answers, DECISION_MODEL, decisionModel, lines, resultOf, usageOf, workspace } from "./helpers.mjs";

const TRIGGER = 20_000;
const OUTPUTS = { large: lines(600, "LARGE"), small: lines(200, "SMALL") };
const OUTPUT_TOKENS = 1_000;

/** A real Pi session with the extension, a scripted chat model and a fake decision model. Nothing uses the network. */
async function startPi(t, { decide = () => ({ dead: 1 }), failure, usage, hold, reserveTokens = 1_000, enabled = true, keepShare = 0.6, manager } = {}) {
    const { dir, agentDir } = workspace(t);
    const cwd = join(dir, "project");
    mkdirSync(cwd);
    const settingsManager = SettingsManager.inMemory({
        decisionModel: DECISION_MODEL, decisionCompaction: { triggerTokens: TRIGGER, keepShare },
        compaction: { enabled, reserveTokens, keepRecentTokens: 1_000 }, retry: { enabled: false },
    });
    const events = [];
    const observe = (pi) => { for (const name of ["session_compact", "session_compact_failed"]) pi.on(name, (event) => { events.push(event); }); };
    const resourceLoader = new DefaultResourceLoader({
        cwd, agentDir, settingsManager, extensionFactories: [extension, observe], noSkills: true, noThemes: true, noPromptTemplates: true, noContextFiles: true,
    });
    await resourceLoader.reload();
    const runtime = await ModelRuntime.create({ authPath: join(agentDir, "auth.json"), modelsPath: null, allowModelNetwork: false, refreshOnCreate: false });
    const faux = fauxProvider({ provider: "fixture", models: [{ id: "chat", contextWindow: 100_000, maxTokens: OUTPUT_TOKENS }] });
    runtime.registerNativeProvider(faux.provider);
    const decider = decisionModel();
    const scoring = [];
    const { getModelOfType, getProviderAuthStatus } = runtime;
    Object.assign(runtime, {
        getModelOfType: (type, provider, id) => (type === "classifier" && id === DECISION_MODEL ? decider : getModelOfType.call(runtime, type, provider, id)),
        getProviderAuthStatus: (provider) => (provider === "openrouter" ? { configured: true } : getProviderAuthStatus.call(runtime, provider)),
        async classify(model, context) {
            scoring.push(context.state.session);
            await hold?.();
            return failure ? resultOf(model, {}, { stopReason: "error", errorMessage: failure, usage }) : resultOf(model, answers(context.questions, decide), { usage });
        },
    });
    const sessionManager = manager?.(dir) ?? SessionManager.create(cwd, join(dir, "sessions"));
    const { session, extensionsResult } = await createAgentSession({
        cwd, agentDir, settingsManager, resourceLoader, sessionManager, modelRuntime: runtime, model: faux.getModel("chat"), noTools: "builtin",
        customTools: [{
            name: "fixture", label: "fixture", description: "Return a fixture output.",
            parameters: { type: "object", properties: { output: { type: "string" } }, required: ["output"] },
            execute: async (_id, { output }) => ({ content: [{ type: "text", text: OUTPUTS[output] }], details: {} }),
        }],
    });
    assert.deepEqual(extensionsResult.errors, []);
    const notices = [];
    const errors = [];
    const chat = [];
    session.subscribe((event) => {
        const redraws = event.type === "compaction_end" ? event.result : event.type === "entry_appended" && event.entry.type === "compaction";
        if (redraws) chat.push("redraw");
    });
    await session.bindExtensions({
        mode: "tui",
        uiContext: {
            notify(message, type) {
                notices.push({ message, type });
                chat.push("notice");
            },
        },
        onError: (error) => { errors.push(error); },
    });
    t.after(async () => {
        await session.abort();
        session.dispose();
    });
    const requests = [];
    return {
        session, notices,
        /** Redraws of the chat by Pi's interactive mode, which remove earlier notices, and the notices, in order. */
        chat,
        events, scoring, requests, sessionManager, fauxState: faux.state,
        get compactions() { return sessionManager.getBranch().filter(({ type }) => type === "compaction"); },
        /** Sends one prompt. Each response answers one chat-model request in order, including Pi's summary requests. */
        async prompt(text, ...responses) {
            const first = requests.length;
            faux.setResponses(responses.map((response) => (context) => {
                requests.push(JSON.stringify(context.messages));
                return response;
            }));
            await session.prompt(text);
            await session.waitForIdle();
            assert.deepEqual(errors, []);
            assert.equal(requests.length - first, responses.length, "each scripted response answered one request");
            return requests.slice(first);
        },
        respond: (...responses) => faux.setResponses(responses),
    };
}

async function waitFor(condition) {
    const deadline = Date.now() + 3_000;
    while (!condition()) {
        assert.ok(Date.now() < deadline, "the condition holds in time");
        await new Promise((resolve) => setTimeout(resolve, 10));
    }
}

let calls = 0;
const call = (output) => fauxAssistantMessage(fauxToolCall("fixture", { output }, { id: `call-${++calls}` }), { stopReason: "toolUse" });
const reply = (text) => fauxAssistantMessage(text);
const kindOf = (entry) => entry.details.decisionCompaction.kind;

test("compaction in the middle of a task keeps the task running on the trimmed session", async (t) => {
    const pi = await startPi(t);
    const requests = await pi.prompt("Find the bug.", call("large"), call("small"), reply("Fixed."));
    assert.equal(pi.compactions.length, 1);
    assert.equal(kindOf(pi.compactions[0]), "decision");
    assert.ok(requests[1].includes("300 LARGE"));
    assert.ok(!requests[2].includes("300 LARGE"));
    for (const text of ["What follows is not a summary.", "[user] Find the bug.", "1 tool call omitted (fixture)", "200 SMALL"]) assert.ok(requests[2].includes(text), text);
    assert.equal(pi.session.getLastAssistantText(), "Fixed.");
    assert.deepEqual(pi.notices, []);
});

test("a failed scoring request does not stop the task either", async (t) => {
    const pi = await startPi(t, { failure: "HTTP 429" });
    const requests = await pi.prompt("Find the bug.", call("large"), call("small"), reply("PI SUMMARY"), reply("Fixed."));
    assert.equal(pi.scoring.length, 2);
    assert.equal(kindOf(pi.compactions[0]), "pi");
    assert.ok(requests[3].includes("PI SUMMARY") && !requests[3].includes("300 LARGE"));
    assert.equal(pi.session.getLastAssistantText(), "Fixed.");
    assert.deepEqual(pi.chat, ["redraw", "notice"]);
});

test("Pi's session cost counts the decision model after a compaction, a fallback and /compact", async (t) => {
    const usage = usageOf({ input: 100, cost: 0.25 });
    for (const failure of [undefined, "HTTP 429"]) {
        const pi = await startPi(t, { failure, usage });
        const summary = failure ? [reply("PI SUMMARY")] : [];
        await pi.prompt("Find the bug.", call("large"), call("small"), ...summary, reply("Fixed."));
        assert.equal(pi.scoring.length, 2);
        assert.equal(pi.session.getSessionStats().cost, 0.5);
        await pi.prompt("Again.", call("small"), reply("Done."));
        // Pi can ask for a summary of the history and one of the split turn.
        pi.respond(...summary, ...summary);
        await pi.session.compact();
        assert.equal(pi.scoring.length, 4);
        assert.equal(pi.session.getSessionStats().cost, 1);
        assert.equal(pi.compactions.length, 2);
        await waitFor(() => pi.notices.length === (failure ? 2 : 0));
    }
});

test("the failure warning of the last turn follows the redraw", async (t) => {
    const pi = await startPi(t, { failure: "HTTP 429" });
    await pi.prompt("Find the bug.", call("large"), reply("Looking."));
    await pi.prompt("details ".repeat(2_500), reply("Fixed."), reply("PI SUMMARY"));
    assert.deepEqual(pi.chat, ["redraw", "notice"]);
});

test("the failure warning of /compact follows the redraw, or the failure of Pi compaction", async (t) => {
    const pi = await startPi(t, { failure: "HTTP 429" });
    await pi.prompt("Find the bug.", call("large"), reply("Fixed."));
    pi.respond(fauxAssistantMessage("", { stopReason: "error", errorMessage: "bad request" }));
    await assert.rejects(pi.session.compact(), /bad request/);
    assert.deepEqual(pi.chat, ["notice"]);
    pi.respond(reply("PI SUMMARY"));
    await pi.session.compact();
    await waitFor(() => pi.notices.length === 2);
    assert.deepEqual(pi.chat, ["notice", "redraw", "notice"]);
});

test("Escape during a turn-end compaction stops the task, and the next completed turn compacts", async (t) => {
    let started;
    const scoringStarted = new Promise((resolve) => { started = resolve; });
    let held = true;
    const hold = () => {
        if (!held) return undefined;
        held = false;
        started();
        return new Promise(() => {});
    };
    const pi = await startPi(t, { hold });
    pi.respond(call("large"), call("small"), reply("Fixed."));
    // The longer prompt puts the second turn clearly above the trigger.
    const run = pi.session.prompt("details ".repeat(500));
    await scoringStarted;
    await pi.session.abort();
    await run;
    // Pi can still hand the aborted request to the provider, so the missing answer shows that the task stopped.
    assert.notEqual(pi.session.getLastAssistantText(), "Fixed.");
    assert.equal(pi.compactions.length, 0);
    assert.equal(pi.scoring.length, 2);
    await pi.prompt("Continue.", reply("Done."));
    assert.equal(pi.compactions.length, 1);
    assert.equal(kindOf(pi.compactions[0]), "decision");
    assert.equal(pi.scoring.length, 4);
    assert.deepEqual(pi.notices, []);
});

test("without the enabled setting only /compact runs", async (t) => {
    const pi = await startPi(t, { enabled: false });
    await pi.prompt("Find the bug.", call("large"), call("small"), reply("Fixed."));
    assert.equal(pi.compactions.length, 0);
    await pi.session.compact();
    assert.equal(kindOf(pi.compactions[0]), "decision");
});

test("a recoverable length stop is compacted by the extension and retried once by Pi", async (t) => {
    const pi = await startPi(t);
    const cut = fauxAssistantMessage("PARTIAL", { stopReason: "length" });
    await pi.prompt("Find the bug.", call("large"), reply("Looking."));
    assert.equal(pi.compactions.length, 0);
    // The long prompt puts the length stop above the trigger, where turn_end would compact.
    const [, retried] = await pi.prompt("details ".repeat(2_500), cut, reply("Fixed."));
    assert.deepEqual(pi.events.map(({ type, reason, willRetry }) => [type, reason, willRetry]), [["session_compact", "overflow", true]]);
    assert.equal(kindOf(pi.compactions[0]), "decision");
    assert.ok(!retried.includes("PARTIAL") && !retried.includes("300 LARGE"));
    assert.equal(pi.session.getLastAssistantText(), "Fixed.");
});

/** A saved session whose last response reported `tokens` of context. */
function resumed(tokens) {
    return (dir) => {
        const manager = SessionManager.create(join(dir, "project"), join(dir, "sessions"));
        const usage = (totalTokens) => ({ input: totalTokens, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } });
        const assistant = (content, stopReason, total) => manager.appendMessage({ role: "assistant", content, api: "faux", provider: "fixture", model: "chat", usage: usage(total), stopReason, timestamp: Date.now() });
        manager.appendMessage({ role: "user", content: "Earlier request.", timestamp: Date.now() });
        assistant([{ type: "toolCall", id: "old", name: "fixture", arguments: { output: "large" } }], "toolUse", 100);
        manager.appendMessage({ role: "toolResult", toolCallId: "old", toolName: "fixture", content: [{ type: "text", text: OUTPUTS.large }], isError: false, timestamp: Date.now() });
        assistant([{ type: "text", text: "Earlier answer." }], "stop", tokens);
        return manager;
    };
}

for (const mode of ["decision", "fallback", "cancel"]) {
    test(`an explicit context overflow follows the ${mode} recovery path`, async (t) => {
        const pi = await startPi(t, {
            manager: resumed(15_000),
            failure: mode === "fallback" ? "HTTP 429" : undefined,
            hold: mode === "cancel" ? () => pi.session.abortCompaction() : undefined,
        });
        const overflow = fauxAssistantMessage("FAILED ATTEMPT", { stopReason: "error", errorMessage: "prompt is too long" });
        const responses = mode === "cancel" ? [] : [...(mode === "fallback" ? [reply("PI SUMMARY")] : []), reply("Fixed.")];
        const requests = await pi.prompt("Continue.", overflow, ...responses);
        assert.equal(pi.fauxState.callCount, 1 + responses.length, "no additional summary or retry requests");
        const branch = pi.sessionManager.getBranch();
        const attempt = branch.find((entry) => entry.message?.stopReason === "error");
        assert.ok(attempt);
        assert.deepEqual(branch.filter(({ type }) => type === "context_edit").map(({ targetId, replacement }) => [targetId, replacement]), [[attempt.id, null]]);
        assert.equal(pi.scoring.length, mode === "cancel" ? 1 : 2);
        assert.ok(!pi.scoring[0].includes("FAILED ATTEMPT"));
        assert.equal(pi.events.length, 1);
        const [event] = pi.events;
        assert.equal(event.reason, "overflow");
        if (mode === "cancel") {
            assert.equal(event.type, "session_compact_failed");
            assert.equal(event.aborted, true);
            assert.equal(event.willRetry, false);
            assert.equal(pi.compactions.length, 0);
            assert.deepEqual(pi.notices, []);
            const projection = JSON.stringify(pi.sessionManager.buildSessionProjection().messages);
            assert.ok(projection.includes("300 LARGE") && projection.includes("Continue.") && !projection.includes("FAILED ATTEMPT"));
            return;
        }
        assert.equal(event.type, "session_compact");
        assert.equal(event.willRetry, true);
        assert.equal(event.fromExtension, mode === "decision");
        assert.equal(pi.compactions.length, 1);
        const retry = requests.at(-1);
        assert.ok(!retry.includes("300 LARGE") && !retry.includes("FAILED ATTEMPT") && retry.includes("Continue."));
        if (mode === "decision") {
            assert.equal(kindOf(pi.compactions[0]), "decision");
            assert.ok(retry.includes("What follows is not a summary."));
            assert.deepEqual(pi.notices, []);
        } else {
            assert.ok(!requests[1].includes("FAILED ATTEMPT"));
            assert.ok(retry.includes("PI SUMMARY"));
            assert.deepEqual(pi.chat, ["redraw", "notice"]);
            assert.match(pi.notices[0].message, /HTTP 429/);
        }
        assert.equal(pi.session.getLastAssistantText(), "Fixed.");
    });
}

test("a session resumed above Pi's threshold and the trigger compacts before the prompt is sent", async (t) => {
    const pi = await startPi(t, { manager: resumed(40_000), reserveTokens: 70_000 });
    const [request] = await pi.prompt("Continue.", reply("Done."));
    assert.deepEqual(pi.events.map(({ type, reason }) => [type, reason]), [["session_compact", "threshold"]]);
    assert.ok(request.includes("What follows is not a summary.") && !request.includes("300 LARGE"));
});

test("a session resumed above the trigger but below Pi's threshold compacts after its first completed turn", async (t) => {
    const pi = await startPi(t, { manager: resumed(25_000) });
    const [first, second] = await pi.prompt("Continue.", call("small"), reply("Done."));
    assert.ok(first.includes("300 LARGE"), "the prompt is sent before any compaction");
    assert.ok(second.includes("What follows is not a summary.") && !second.includes("300 LARGE"));
    assert.equal(kindOf(pi.compactions[0]), "decision");
});

test("Pi's threshold never compacts below the trigger", async (t) => {
    const pi = await startPi(t, { manager: resumed(15_000), reserveTokens: 90_000 });
    await pi.prompt("Continue.", reply("Done."));
    assert.equal(pi.compactions.length, 0);
    assert.ok(pi.events.length > 0 && pi.events.every(({ type, reason, aborted }) => type === "session_compact_failed" && reason === "threshold" && aborted));
});

test("/compact runs Pi compaction when nothing would be cut", async (t) => {
    const pi = await startPi(t, { decide: () => ({ needed: 1 }), keepShare: 0.99 });
    await pi.prompt("Look.", call("small"), reply("First."));
    await pi.prompt("Again.", reply("Second."));
    const summaries = [];
    pi.respond((context) => {
        summaries.push(JSON.stringify(context.messages));
        return reply("PI SUMMARY");
    });
    await pi.session.compact("Keep the AUTH findings.");
    assert.equal(summaries.length, 1);
    assert.ok(summaries[0].includes("Additional focus: Keep the AUTH findings."));
    assert.ok(pi.compactions[0].summary.includes("PI SUMMARY"));
    assert.deepEqual(pi.notices, []);
});

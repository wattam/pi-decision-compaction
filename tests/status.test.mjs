import assert from "node:assert/strict";
import test from "node:test";
import extension from "../index.ts";
import { chatModel, createContext, createHost, createRegistry, createSession, decisionModel, STATUS_EVENT } from "./helpers.mjs";

/** All replies of the extension to one status request. */
async function statusReplies(t, { settings = {}, persisted = true, ...context } = {}) {
    const ctx = createContext(createSession(t, { persisted }), context);
    const host = createHost(settings).load(extension);
    await host.emit({ type: "session_start", reason: "startup" }, ctx);
    const replies = [];
    host.pi.events.emit(STATUS_EVENT, { ctx, reply: (status) => { replies.push(status); } });
    return replies;
}

test("a status request gets one synchronous reply with the configured trigger and kept limit", async (t) => {
    const settings = { decisionCompaction: { triggerTokens: 100_000, keepShare: 0.5 } };
    assert.deepEqual(await statusReplies(t, { settings }), [{ mode: "decision", trigger: 100_000, limit: 50_000 }]);
});

test("the status reports Pi compaction without a usable decision model or a saved session", async (t) => {
    const registry = createRegistry({ model: decisionModel({ contextWindow: 65_536 }) });
    assert.deepEqual(await statusReplies(t, { registry }), [{ mode: "pi", trigger: 200_000 }]);
    assert.deepEqual(await statusReplies(t, { persisted: false }), [{ mode: "pi", trigger: 200_000 }]);
});

test("the status has no trigger when automatic compaction cannot run", async (t) => {
    const [disabled] = await statusReplies(t, { settings: { compaction: { enabled: false } } });
    assert.equal(disabled.trigger, undefined);
    const [small] = await statusReplies(t, { model: chatModel({ contextWindow: 5_000 }), settings: { compaction: { reserveTokens: 5_000 } } });
    assert.equal(small.trigger, undefined);
});

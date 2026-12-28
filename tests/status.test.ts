import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";
import extension from "../index.ts";
import type { CompactionStatus } from "../status.ts";
import {
    chatModel, createContext, createHost, createRegistry, createSession, decisionModel, STATUS_EVENT, usageOf, type ContextOptions, type FakeContext, type FakeHost, type TestRegistry, type TestSession, type TestSettings,
} from "./helpers.ts";

interface StatusOptions extends ContextOptions {
    settings?: TestSettings;
    persisted?: boolean;
    session?: TestSession;
}

/** All replies of the extension to one status request. */
async function statusReplies(
    t: TestContext, { settings = {}, persisted = true, session = createSession(t, { persisted }), ...context }: StatusOptions = {},
): Promise<CompactionStatus[]> {
    const ctx: FakeContext = createContext(session, context);
    const host: FakeHost = createHost(settings).load(extension);
    await host.emit({ type: "session_start", reason: "startup" }, ctx);
    const replies: CompactionStatus[] = [];
    host.pi.events.emit(STATUS_EVENT, { ctx, reply: (status: CompactionStatus): void => { replies.push(status); } });
    return replies;
}

test("a status request gets one synchronous reply with the configured trigger and kept limit", async (t: TestContext): Promise<void> => {
    const settings: TestSettings = { decisionCompaction: { triggerTokens: 100_000, keepShare: 0.5 } };
    assert.deepEqual(await statusReplies(t, { settings }), [{ mode: "decision", trigger: 100_000, limit: 50_000 }]);
});

test("the kept limit leaves out the system prompt and the tools", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.system(39_988);
    session.user("");
    session.assistant("Hello.", { usage: usageOf({ input: 10_000 }) });
    const settings: TestSettings = { decisionCompaction: { triggerTokens: 109_997, keepShare: 0.5 } };
    assert.deepEqual(await statusReplies(t, { session, settings }), [{ mode: "decision", trigger: 109_997, limit: 50_000 }]);
});

test("the status reports Pi compaction without a usable decision model, and decision compaction for an unsaved session", async (t: TestContext): Promise<void> => {
    const registry: TestRegistry = createRegistry({ model: decisionModel({ contextWindow: 65_536 }) });
    assert.deepEqual(await statusReplies(t, { registry }), [{ mode: "pi", trigger: 200_000 }]);
    assert.deepEqual(await statusReplies(t, { persisted: false }), [{ mode: "decision", trigger: 200_000, limit: 70_000 }]);
});

test("the status has no trigger when automatic compaction cannot run", async (t: TestContext): Promise<void> => {
    const [disabled]: CompactionStatus[] = await statusReplies(t, { settings: { compaction: { enabled: false } } });
    assert.equal(disabled.trigger, undefined);
    const [small]: CompactionStatus[] = await statusReplies(t, { model: chatModel({ contextWindow: 5_000 }), settings: { compaction: { reserveTokens: 5_000 } } });
    assert.equal(small.trigger, undefined);
});

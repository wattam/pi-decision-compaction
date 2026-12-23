import assert from "node:assert/strict";
import extension from "../index.ts";
import { join, resolve } from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";
import { inheritFileOps, rebuildPreparation, runPiCompaction } from "../pi-compaction.ts";
import { applyDrafts, chatModel, createContext, createHost, createRegistry, createSession, lines } from "./helpers.mjs";

// Pi does not export prepareCompaction, so the reference comes from its file.
const reference = join(resolve(import.meta.dirname, ".."), "node_modules/@earendil-works/pi-coding-agent/dist/core/compaction/compaction.js");
const { prepareCompaction } = await import(pathToFileURL(reference));
const limits = (keepRecentTokens) => ({ enabled: true, reserveTokens: 5_000, keepRecentTokens });
const sorted = (fileOps) => Object.fromEntries(Object.entries(fileOps).map(([kind, paths]) => [kind, [...paths].sort()]));

function assertMatchesPi(session, keepRecentTokens) {
    const expected = prepareCompaction(session.branch(), limits(keepRecentTokens));
    assert.ok(expected, "Pi can prepare this session");
    assert.deepEqual(rebuildPreparation(session.branch(), [], limits(keepRecentTokens), expected.tokensBefore), expected);
    return expected;
}

/** Two user turns. The second one is large enough to be the cut point for `keepRecentTokens: 100`. */
function twoTurns(session) {
    session.user("first request");
    session.tool("read", { path: "read.ts" }, "content");
    session.tool("edit", { path: "edited.ts" }, "ok");
    session.assistant("First answer.");
    const second = session.user("second request ".repeat(60));
    session.assistant("Second answer.");
    return second;
}

test("a plain session is prepared like Pi does", (t) => {
    const session = createSession(t);
    const second = twoTurns(session);
    const { firstKeptEntryId, isSplitTurn } = assertMatchesPi(session, 100);
    assert.equal(firstKeptEntryId, second);
    assert.equal(isSplitTurn, false);
});

test("a split turn is prepared like Pi does", (t) => {
    const session = createSession(t);
    twoTurns(session);
    session.user("third request");
    for (let index = 0; index < 5; index++) session.tool("read", { path: `split${index}.ts` }, lines(20, "SPLIT"));
    const { isSplitTurn, turnPrefixMessages } = assertMatchesPi(session, 1_000);
    assert.equal(isSplitTurn, true);
    assert.ok(turnPrefixMessages.length > 0);
});

test("a session with an earlier Pi summary is prepared like Pi does", (t) => {
    const session = createSession(t);
    const second = twoTurns(session);
    session.manager.appendCompaction("EARLIER SUMMARY", second, 10, { readFiles: ["old.ts"], modifiedFiles: ["changed.ts"] }, false);
    session.tool("read", { path: "later.ts" }, lines(20, "LATER"));
    session.user("third request ".repeat(60));
    session.assistant("Third answer.");
    const { previousSummary, fileOps } = assertMatchesPi(session, 100);
    assert.equal(previousSummary, "EARLIER SUMMARY");
    assert.deepEqual(sorted(fileOps), { read: ["later.ts", "old.ts"], written: [], edited: ["changed.ts"] });
});

test("edits, nested tool calls and other context entries are prepared like Pi does", (t) => {
    const session = createSession(t);
    session.user("go");
    const removed = session.tool("read", { path: "removed.ts" }, "REMOVED");
    const replaced = session.tool("read", { path: "replaced.ts" }, "ORIGINAL");
    session.tool("read", { path: "" }, "empty path");
    session.tool("codemode", { code: "x" }, "ok", { nestedCalls: { calls: [
        { name: "write", arguments: { path: "nested.ts" } }, { name: "edit", arguments: { path: "" } },
    ] } });
    session.bash("npm test", "failed", { exitCode: 1 });
    session.bash("cat key", "HIDDEN", { excludeFromContext: true });
    const custom = session.custom("notes", "note");
    session.manager.branchWithSummary(session.manager.getLeafId(), "Left a branch.");
    session.user("next");
    session.assistant("Answer.");
    session.edit(removed.assistant, null);
    session.edit(removed.result, null);
    session.edit(replaced.result, "REPLACED");
    session.edit(custom, "edited note");
    session.user("last request ".repeat(60));
    session.assistant("Last answer.");
    for (const keepRecentTokens of [1, 20, 100]) assertMatchesPi(session, keepRecentTokens);
    const { messagesToSummarize, fileOps } = assertMatchesPi(session, 100);
    const text = JSON.stringify(messagesToSummarize);
    assert.ok(text.includes("REPLACED") && text.includes("edited note"));
    assert.ok(!text.includes("REMOVED") && !text.includes("ORIGINAL"));
    assert.deepEqual(sorted(fileOps), { read: ["replaced.ts"], written: ["nested.ts"], edited: [] });
});

test("draft edits are applied like saved ones without touching the session", (t) => {
    const session = createSession(t);
    session.user("go");
    const { result } = session.tool("read", { path: "a.ts" }, "ORIGINAL");
    session.user("last request ".repeat(60));
    session.assistant("Answer.");
    const count = session.entries().length;
    const drafts = [{ type: "custom_message", customType: "harness", content: "status", display: false }, { type: "context_edit", targetId: result, replacement: { content: "DRAFT" } }];
    const rebuilt = rebuildPreparation(session.branch(), drafts, limits(100), 77);
    assert.equal(session.entries().length, count);
    applyDrafts(session.manager, drafts.slice(1));
    assert.deepEqual(rebuilt, { ...prepareCompaction(session.branch(), limits(100)), tokensBefore: 77 });
    assert.ok(JSON.stringify(rebuilt.messagesToSummarize).includes("DRAFT"));
});

test("a later edit does not change an earlier summary or its file lists", (t) => {
    const session = createSession(t);
    session.user("go");
    const { result } = session.tool("read", { path: "a.ts" }, "ORIGINAL");
    const kept = session.user("continue");
    session.manager.appendCompaction("SUMMARY OF ORIGINAL", kept, 10, { readFiles: ["a.ts"], modifiedFiles: [] }, false);
    session.assistant("Working.");
    session.user("last request ".repeat(60));
    session.assistant("Answer.");
    const drafts = [{ type: "context_edit", targetId: result, replacement: null }];
    const { previousSummary, fileOps } = rebuildPreparation(session.branch(), drafts, limits(100), 1);
    assert.equal(previousSummary, "SUMMARY OF ORIGINAL");
    assert.deepEqual([...fileOps.read], ["a.ts"]);
});

test("nothing is prepared right after a compaction or without messages to summarize", (t) => {
    const session = createSession(t);
    const only = session.user("go");
    assert.equal(rebuildPreparation(session.branch(), [], limits(100), 1), undefined);
    session.assistant("Answer.");
    session.manager.appendCompaction("SUMMARY", only, 10);
    assert.equal(rebuildPreparation(session.branch(), [], limits(1), 1), undefined);
});

const ownCompaction = (session, kept) => session.manager.appendCompaction("TRIMMED", kept, 10, {
    readFiles: ["early.ts", "a.ts"], modifiedFiles: ["changed.ts"], decisionCompaction: { version: 1, kind: "decision", archive: "/archive", cut: {} },
}, true);

test("file lists of this extension's last compaction are carried on without duplicates", (t) => {
    const session = createSession(t);
    session.user("go");
    const kept = session.user("continue");
    ownCompaction(session, kept);
    session.tool("read", { path: "a.ts" }, "again");
    session.user("last request ".repeat(60));
    session.assistant("Answer.");
    const rebuilt = rebuildPreparation(session.branch(), [], limits(100), 1);
    assert.deepEqual(sorted(rebuilt.fileOps), { read: ["a.ts", "early.ts"], written: [], edited: ["changed.ts"] });
    const preparation = prepareCompaction(session.branch(), limits(100));
    const { fileOps } = preparation;
    assert.deepEqual(sorted(fileOps), { read: ["a.ts"], written: [], edited: [] });
    inheritFileOps(session.branch(), preparation);
    assert.deepEqual(sorted(fileOps), { read: ["a.ts", "early.ts"], written: [], edited: ["changed.ts"] });
});

test("file lists of another extension's compaction are not inherited", (t) => {
    const session = createSession(t);
    const kept = session.user("go");
    session.manager.appendCompaction("OTHER", kept, 10, { readFiles: ["other.ts"], modifiedFiles: [] }, true);
    const fileOps = { read: new Set(), written: new Set(), edited: new Set() };
    inheritFileOps(session.branch(), { fileOps });
    assert.equal(fileOps.read.size, 0);
});

test("files of shell commands are collected, also from codemode scripts", (t) => {
    const session = createSession(t);
    session.user("go");
    session.tool("bash", { command: "cd src && cat a.ts b.ts && sed -i 's/x/y/' b.ts" }, "ok");
    session.tool("bash", { command: "echo 'unclosed > c.ts" }, "error");
    session.tool("bash", { command: "npm test && rm passed.ts" }, "ok");
    session.tool("bash", { command: "npm test && rm failed.ts" }, "failed", { isError: true });
    session.tool("codemode", { code: "x" }, "ok", { nestedCalls: { calls: [
        { name: "bash", arguments: { command: "cat > nested.ts <<'E'\ntext\nE" } },
        { name: "bash", arguments: { command: "npm test && rm nested-passed.ts" }, status: "ok" }, { name: "bash", arguments: { command: "npm test && rm nested-failed.ts" }, status: "error" },
        { name: "bash", arguments: { command: 1 } }, { name: "bash", arguments: undefined },
    ] } });
    session.user("next request ".repeat(60));
    session.assistant("Answer.");
    const { fileOps } = rebuildPreparation(session.branch(), [], limits(100), 1);
    assert.deepEqual(sorted(fileOps), { read: ["src/a.ts", "src/b.ts"], written: [], edited: ["nested-passed.ts", "nested.ts", "passed.ts", "src/b.ts"] });
});

const FALLBACK = { reason: "test" };

async function compactWith(t, { settings = {}, summarize, model, signal } = {}) {
    const session = createSession(t);
    twoTurns(session);
    const registry = createRegistry({ summarize });
    const ctx = createContext(session, { registry });
    if (model === null) ctx.model = undefined;
    const preparation = rebuildPreparation(session.branch(), [], limits(100), 1);
    return { registry, preparation, run: () => runPiCompaction(createHost(settings).pi, ctx, preparation, signal, FALLBACK) };
}

test("Pi compaction returns a draft with the summary, usage, file lists and marker", async (t) => {
    const { signal } = new AbortController();
    const { registry, preparation, run } = await compactWith(t, { signal });
    const draft = await run();
    assert.equal(draft.type, "compaction");
    assert.ok(draft.summary.startsWith("PI SUMMARY"));
    assert.equal(draft.firstKeptEntryId, preparation.firstKeptEntryId);
    assert.equal(draft.usage.cost.total, 0.5);
    assert.deepEqual(draft.details, { readFiles: ["read.ts"], modifiedFiles: ["edited.ts"], decisionCompaction: { version: 1, kind: "pi", reason: "test" } });
    assert.equal(registry.summaries.length, 1);
    assert.equal(registry.summaries[0].model.id, chatModel().id);
    assert.equal(registry.summaries[0].options.signal, signal);
});

test("the chat-model request follows Pi's timeout and retry settings", async (t) => {
    for (const [settings, expected] of [
        [{}, { timeoutMs: 300_000, maxRetries: undefined, maxRetryDelayMs: 60_000 }],
        [{ httpIdleTimeoutMs: 0 }, { timeoutMs: 2_147_483_647, maxRetries: undefined, maxRetryDelayMs: 60_000 }],
        [{ httpIdleTimeoutMs: 1_234 }, { timeoutMs: 1_234, maxRetries: undefined, maxRetryDelayMs: 60_000 }],
        [{ httpIdleTimeoutMs: 0, retry: { provider: { timeoutMs: 5, maxRetries: 4, maxRetryDelayMs: 7 } } }, { timeoutMs: 5, maxRetries: 4, maxRetryDelayMs: 7 }],
    ]) {
        const { registry, run } = await compactWith(t, { settings });
        await run();
        const { timeoutMs, maxRetries, maxRetryDelayMs } = registry.summaries[0].options;
        assert.deepEqual({ timeoutMs, maxRetries, maxRetryDelayMs }, expected);
    }
});

test("transient chat-model errors are retried only when Pi's retry setting allows it", async (t) => {
    const failOnce = () => {
        let calls = 0;
        return () => (calls++ === 0 ? { stopReason: "error", errorMessage: "overloaded" } : "PI SUMMARY");
    };
    const retried = await compactWith(t, { settings: { retry: { enabled: true, maxRetries: 1, baseDelayMs: 1 } }, summarize: failOnce() });
    assert.ok((await retried.run()).summary.startsWith("PI SUMMARY"));
    assert.equal(retried.registry.summaries.length, 2);
    const single = await compactWith(t, { settings: { retry: { enabled: false } }, summarize: failOnce() });
    await assert.rejects(single.run(), /overloaded/);
    assert.equal(single.registry.summaries.length, 1);
});

test("Pi compaction fails without a chat model", async (t) => {
    const { run } = await compactWith(t, { model: null });
    await assert.rejects(run(), { message: "No model selected" });
});

for (const [name, fromHook, marker] of [["this extension", true, { decisionCompaction: { version: 1, kind: "pi" } }], ["Pi", false, {}]]) {
    test(`a summary with new messages has one set of file lists after a compaction by ${name}`, async (t) => {
        const session = createSession(t);
        session.user("go");
        const kept = session.user("continue");
        const lists = "\n\n<read-files>\na.ts\n</read-files>\n\n<modified-files>\nc.ts\n</modified-files>";
        session.manager.appendCompaction(`EARLIER${lists}`, kept, 10, { readFiles: ["a.ts"], modifiedFiles: ["c.ts"], ...marker }, fromHook);
        session.tool("read", { path: "b.ts" }, "content");
        session.user("last request ".repeat(60));
        session.assistant("Answer.");
        const rebuilt = rebuildPreparation(session.branch(), [], limits(100), 1);
        const prepared = prepareCompaction(session.branch(), limits(100));
        inheritFileOps(session.branch(), prepared);
        for (const preparation of [rebuilt, prepared]) {
            assert.ok(preparation.messagesToSummarize.length > 0);
            const registry = createRegistry();
            const { summary } = await runPiCompaction(createHost().pi, createContext(session, { registry }), preparation, undefined, FALLBACK);
            const request = JSON.stringify(registry.summaries[0].context.messages);
            assert.ok(request.includes("EARLIER") && !request.includes("<read-files>") && !request.includes("<modified-files>"));
            assert.equal(summary, "PI SUMMARY\n\n<read-files>\na.ts\nb.ts\n</read-files>\n\n<modified-files>\nc.ts\n</modified-files>");
        }
    });
}

for (const source of ["turn_end", "session_before_compact"]) {
    test(`${source} replaces only exact inherited file lists when Pi copies a split-turn summary`, async (t) => {
        const lists = "\n\n<read-files>\na.ts\nb.ts\n</read-files>\n\n<modified-files>\nc.ts\n</modified-files>";
        const body = `Quoted example:${lists}\nEnd of example.`;
        for (const suffix of [lists, lists.replace("a.ts", "other.ts")]) {
            const session = createSession(t);
            const kept = session.user("continue");
            session.manager.appendCompaction(body + suffix, kept, 10, {
                readFiles: ["a.ts", "b.ts"], modifiedFiles: ["c.ts"], decisionCompaction: { version: 1, kind: "decision" },
            }, true);
            session.tool("edit", { path: "a.ts" }, "ok");
            session.assistant("answer".repeat(100));
            const host = createHost({ decisionModel: undefined, compaction: limits(1) }).load(extension);
            const ctx = createContext(session, { tokens: 200_000 });
            await host.emit({ type: "session_start" }, ctx);
            const preparation = prepareCompaction(session.branch(), limits(1));
            assert.ok(preparation.isSplitTurn && preparation.turnPrefixMessages.length && !preparation.messagesToSummarize.length);
            let draft;
            if (source === "turn_end") {
                [draft] = (await host.turnEnd(session, ctx)).drafts;
            } else {
                const signal = new AbortController().signal;
                assert.equal(await host.emit({ type: source, reason: "manual", preparation, branchEntries: session.branch(), signal }, ctx), undefined);
                draft = await runPiCompaction(host.pi, ctx, preparation, signal, FALLBACK);
            }
            const history = suffix === lists ? body : body + suffix;
            const updated = "\n\n<read-files>\nb.ts\n</read-files>\n\n<modified-files>\na.ts\nc.ts\n</modified-files>";
            assert.equal(draft.summary, `${history}\n\n---\n\n**Turn Context (split turn):**\n\nPI SUMMARY${updated}`);
            assert.deepEqual(draft.details.readFiles, ["b.ts"]);
            assert.deepEqual(draft.details.modifiedFiles, ["a.ts", "c.ts"]);
        }
    });
}

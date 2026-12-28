import assert from "node:assert/strict";
import extension from "../index.ts";
import { join, resolve } from "node:path";
import test, { type TestContext } from "node:test";
import { pathToFileURL } from "node:url";
import type { NestedToolCalls, SimpleStreamOptions } from "@earendil-works/pi-ai";
import type { CompactionEntryDraft, FileOperations, SessionBeforeCompactEvent, SessionBoundaryDraft, SessionEntry } from "@earendil-works/pi-coding-agent";
import type { CompactionLimits } from "../config.ts";
import { fileLists, type Fallback, type FileLists } from "../decision-compaction.ts";
import { inheritFileOps, rebuildPreparation, runPiCompaction } from "../pi-compaction.ts";
import {
    applyDrafts, chatModel, compactionOf, createContext, createHost, createRegistry, createSession, lines, type FakeContext, type FakeHost, type Reply, type Summarize, type TestRegistry, type TestSession, type TestSettings,
    type ToolIds,
} from "./helpers.ts";

type Preparation = SessionBeforeCompactEvent["preparation"];

// Pi does not export prepareCompaction, so the reference comes from its file.
const reference: string = join(resolve(import.meta.dirname, ".."), "node_modules/@earendil-works/pi-coding-agent/dist/core/compaction/compaction.js");
const { prepareCompaction: prepare }: { prepareCompaction: (entries: SessionEntry[], settings: CompactionLimits) => Preparation | undefined } = await import(pathToFileURL(reference).href);

/** Pi's preparation of a session that has something to compact. */
function prepareCompaction(entries: SessionEntry[], settings: CompactionLimits): Preparation {
    const preparation: Preparation | undefined = prepare(entries, settings);
    assert.ok(preparation, "Pi can prepare this session");
    return preparation;
}

/** The rebuilt preparation of such a session. */
function rebuild(entries: SessionEntry[], drafts: SessionBoundaryDraft[], settings: CompactionLimits, tokensBefore: number): Preparation {
    const preparation: Preparation | undefined = rebuildPreparation(entries, drafts, settings, tokensBefore);
    assert.ok(preparation, "the extension can prepare this session");
    return preparation;
}

const limits: (keepRecentTokens: number) => CompactionLimits = (keepRecentTokens: number): CompactionLimits => ({ enabled: true, reserveTokens: 5_000, keepRecentTokens });
const sorted: (fileOps: FileOperations) => Record<string, string[]> = (fileOps: FileOperations): Record<string, string[]> => Object.fromEntries(
    Object.entries(fileOps).map(([kind, paths]: [string, Set<string>]): [string, string[]] => [kind, [...paths].sort()]),
);

function assertMatchesPi(session: TestSession, keepRecentTokens: number): Preparation {
    const expected: Preparation = prepareCompaction(session.branch(), limits(keepRecentTokens));
    assert.deepEqual(rebuildPreparation(session.branch(), [], limits(keepRecentTokens), expected.tokensBefore), expected);
    return expected;
}

/** Two user turns. The second one is large enough to be the cut point for `keepRecentTokens: 100`. */
function twoTurns(session: TestSession): string {
    session.user("first request");
    session.tool("read", { path: "read.ts" }, "content");
    session.tool("edit", { path: "edited.ts" }, "ok");
    session.assistant("First answer.");
    const second: string = session.user("second request ".repeat(60));
    session.assistant("Second answer.");
    return second;
}

test("a plain session is prepared like Pi does", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const second: string = twoTurns(session);
    const { firstKeptEntryId, isSplitTurn }: Preparation = assertMatchesPi(session, 100);
    assert.equal(firstKeptEntryId, second);
    assert.equal(isSplitTurn, false);
});

test("a split turn is prepared like Pi does", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    twoTurns(session);
    session.user("third request");
    for (let index: number = 0; index < 5; index++) session.tool("read", { path: `split${index}.ts` }, lines(20, "SPLIT"));
    const { isSplitTurn, turnPrefixMessages }: Preparation = assertMatchesPi(session, 1_000);
    assert.equal(isSplitTurn, true);
    assert.ok(turnPrefixMessages.length > 0);
});

test("a session with an earlier Pi summary is prepared like Pi does", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const second: string = twoTurns(session);
    session.manager.appendCompaction("EARLIER SUMMARY", second, 10, { readFiles: ["old.ts"], modifiedFiles: ["changed.ts"] }, false);
    session.tool("read", { path: "later.ts" }, lines(20, "LATER"));
    session.user("third request ".repeat(60));
    session.assistant("Third answer.");
    const { previousSummary, fileOps }: Preparation = assertMatchesPi(session, 100);
    assert.equal(previousSummary, "EARLIER SUMMARY");
    assert.deepEqual(sorted(fileOps), { read: ["later.ts", "old.ts"], written: [], edited: ["changed.ts"] });
});

test("edits, nested tool calls and other context entries are prepared like Pi does", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    session.user("go");
    const removed: ToolIds = session.tool("read", { path: "removed.ts" }, "REMOVED");
    const replaced: ToolIds = session.tool("read", { path: "replaced.ts" }, "ORIGINAL");
    session.tool("read", { path: "" }, "empty path");
    session.tool("codemode", { code: "x" }, "ok", { nestedCalls: { calls: [
        { name: "write", arguments: { path: "nested.ts" } }, { name: "edit", arguments: { path: "" } },
    ] } as unknown as NestedToolCalls });
    session.bash("npm test", "failed", { exitCode: 1 });
    session.bash("cat key", "HIDDEN", { excludeFromContext: true });
    const custom: string = session.custom("notes", "note");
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
    const { messagesToSummarize, fileOps }: Preparation = assertMatchesPi(session, 100);
    const text: string = JSON.stringify(messagesToSummarize);
    assert.ok(text.includes("REPLACED") && text.includes("edited note"));
    assert.ok(!text.includes("REMOVED") && !text.includes("ORIGINAL"));
    assert.deepEqual(sorted(fileOps), { read: ["replaced.ts"], written: ["nested.ts"], edited: [] });
});

test("draft edits are applied like saved ones without touching the session", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    session.user("go");
    const { result }: ToolIds = session.tool("read", { path: "a.ts" }, "ORIGINAL");
    session.user("last request ".repeat(60));
    session.assistant("Answer.");
    const count: number = session.entries().length;
    const drafts: SessionBoundaryDraft[] = [{ type: "custom_message", customType: "harness", content: "status", display: false }, { type: "context_edit", targetId: result, replacement: { content: "DRAFT" } }];
    const rebuilt: Preparation = rebuild(session.branch(), drafts, limits(100), 77);
    assert.equal(session.entries().length, count);
    applyDrafts(session.manager, drafts.slice(1));
    assert.deepEqual(rebuilt, { ...prepareCompaction(session.branch(), limits(100)), tokensBefore: 77 });
    assert.ok(JSON.stringify(rebuilt.messagesToSummarize).includes("DRAFT"));
});

test("a later edit does not change an earlier summary or its file lists", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    session.user("go");
    const { result }: ToolIds = session.tool("read", { path: "a.ts" }, "ORIGINAL");
    const kept: string = session.user("continue");
    session.manager.appendCompaction("SUMMARY OF ORIGINAL", kept, 10, { readFiles: ["a.ts"], modifiedFiles: [] }, false);
    session.assistant("Working.");
    session.user("last request ".repeat(60));
    session.assistant("Answer.");
    const drafts: SessionBoundaryDraft[] = [{ type: "context_edit", targetId: result, replacement: null }];
    const { previousSummary, fileOps }: Preparation = rebuild(session.branch(), drafts, limits(100), 1);
    assert.equal(previousSummary, "SUMMARY OF ORIGINAL");
    assert.deepEqual([...fileOps.read], ["a.ts"]);
});

test("nothing is prepared right after a compaction or without messages to summarize", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const only: string = session.user("go");
    assert.equal(rebuildPreparation(session.branch(), [], limits(100), 1), undefined);
    session.assistant("Answer.");
    session.manager.appendCompaction("SUMMARY", only, 10);
    assert.equal(rebuildPreparation(session.branch(), [], limits(1), 1), undefined);
});

const ownCompaction: (session: TestSession, kept: string) => string = (session: TestSession, kept: string): string => session.manager.appendCompaction("TRIMMED", kept, 10, {
    readFiles: ["early.ts", "a.ts"], modifiedFiles: ["changed.ts"], decisionCompaction: { version: 1, kind: "decision", archive: "/archive", cut: {} },
}, true);

test("file lists of this extension's last compaction are carried on without duplicates", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    session.user("go");
    const kept: string = session.user("continue");
    ownCompaction(session, kept);
    session.tool("read", { path: "a.ts" }, "again");
    session.user("last request ".repeat(60));
    session.assistant("Answer.");
    const rebuilt: Preparation = rebuild(session.branch(), [], limits(100), 1);
    assert.deepEqual(sorted(rebuilt.fileOps), { read: ["a.ts", "early.ts"], written: [], edited: ["changed.ts"] });
    const preparation: Preparation = prepareCompaction(session.branch(), limits(100));
    const { fileOps }: Preparation = preparation;
    assert.deepEqual(sorted(fileOps), { read: ["a.ts"], written: [], edited: [] });
    inheritFileOps(session.branch(), preparation);
    assert.deepEqual(sorted(fileOps), { read: ["a.ts", "early.ts"], written: [], edited: ["changed.ts"] });
});

test("file lists of another extension's compaction are not inherited", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const kept: string = session.user("go");
    session.manager.appendCompaction("OTHER", kept, 10, { readFiles: ["other.ts"], modifiedFiles: [] }, true);
    const fileOps: FileOperations = { read: new Set(), written: new Set(), edited: new Set() };
    inheritFileOps(session.branch(), { fileOps } as Preparation);
    assert.equal(fileOps.read.size, 0);
});

test("files of shell commands are collected, also from codemode scripts", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    session.user("go");
    session.tool("bash", { command: "cd src && cat a.ts b.ts && sed -i 's/x/y/' b.ts" }, "ok");
    session.tool("bash", { command: "echo 'unclosed > c.ts" }, "error");
    session.tool("bash", { command: "npm test && rm passed.ts" }, "ok");
    session.tool("bash", { command: "npm test && rm failed.ts" }, "failed", { isError: true });
    session.tool("codemode", { code: "x" }, "ok", { nestedCalls: { calls: [
        { name: "bash", arguments: { command: "cat > nested.ts <<'E'\ntext\nE" } },
        { name: "bash", arguments: { command: "npm test && rm nested-passed.ts" }, status: "ok" }, { name: "bash", arguments: { command: "npm test && rm nested-failed.ts" }, status: "error" },
        { name: "bash", arguments: { command: 1 } }, { name: "bash", arguments: undefined },
    ] } as unknown as NestedToolCalls });
    session.user("next request ".repeat(60));
    session.assistant("Answer.");
    const { fileOps }: Preparation = rebuild(session.branch(), [], limits(100), 1);
    assert.deepEqual(sorted(fileOps), { read: ["src/a.ts", "src/b.ts"], written: [], edited: ["nested-passed.ts", "nested.ts", "passed.ts", "src/b.ts"] });
});

const FALLBACK: Fallback = { reason: "test" };

interface CompactOptions {
    settings?: TestSettings;
    summarize?: Summarize;
    model?: null;
    signal?: AbortSignal;
}

interface CompactRun {
    registry: TestRegistry;
    preparation: Preparation;
    run(): Promise<CompactionEntryDraft>;
}

async function compactWith(t: TestContext, { settings = {}, summarize, model, signal }: CompactOptions = {}): Promise<CompactRun> {
    const session: TestSession = createSession(t);
    twoTurns(session);
    const registry: TestRegistry = createRegistry({ summarize });
    const ctx: FakeContext = createContext(session, { registry });
    if (model === null) ctx.model = undefined;
    const preparation: Preparation = rebuild(session.branch(), [], limits(100), 1);
    return { registry, preparation, run: (): Promise<CompactionEntryDraft> => runPiCompaction(createHost(settings).pi, ctx, preparation, signal, FALLBACK) };
}

test("Pi compaction returns a draft with the summary, usage, file lists and marker", async (t: TestContext): Promise<void> => {
    const { signal }: AbortController = new AbortController();
    const { registry, preparation, run }: CompactRun = await compactWith(t, { signal });
    const draft: CompactionEntryDraft = await run();
    assert.equal(draft.type, "compaction");
    assert.ok(draft.summary.startsWith("PI SUMMARY"));
    assert.equal(draft.firstKeptEntryId, preparation.firstKeptEntryId);
    assert.equal(draft.usage?.cost.total, 0.5);
    assert.deepEqual(draft.details, { readFiles: ["read.ts"], modifiedFiles: ["edited.ts"], decisionCompaction: { version: 2, kind: "pi", reason: "test" } });
    assert.equal(registry.summaries.length, 1);
    assert.equal(registry.summaries[0].model.id, chatModel().id);
    assert.equal(registry.summaries[0].options.signal, signal);
});

test("the chat-model request follows Pi's timeout and retry settings", async (t: TestContext): Promise<void> => {
    const cases: [TestSettings, Pick<SimpleStreamOptions, "timeoutMs" | "maxRetries" | "maxRetryDelayMs">][] = [
        [{}, { timeoutMs: 300_000, maxRetries: undefined, maxRetryDelayMs: 60_000 }],
        [{ httpIdleTimeoutMs: 0 }, { timeoutMs: 2_147_483_647, maxRetries: undefined, maxRetryDelayMs: 60_000 }],
        [{ httpIdleTimeoutMs: 1_234 }, { timeoutMs: 1_234, maxRetries: undefined, maxRetryDelayMs: 60_000 }],
        [{ httpIdleTimeoutMs: 0, retry: { provider: { timeoutMs: 5, maxRetries: 4, maxRetryDelayMs: 7 } } }, { timeoutMs: 5, maxRetries: 4, maxRetryDelayMs: 7 }],
    ];
    for (const [settings, expected] of cases) {
        const { registry, run }: CompactRun = await compactWith(t, { settings });
        await run();
        const { timeoutMs, maxRetries, maxRetryDelayMs }: SimpleStreamOptions = registry.summaries[0].options;
        assert.deepEqual({ timeoutMs, maxRetries, maxRetryDelayMs }, expected);
    }
});

test("transient chat-model errors are retried only when Pi's retry setting allows it", async (t: TestContext): Promise<void> => {
    const failOnce: () => Summarize = (): Summarize => {
        let calls: number = 0;
        return (): Reply => (calls++ === 0 ? { stopReason: "error", errorMessage: "overloaded" } : "PI SUMMARY");
    };
    const retried: CompactRun = await compactWith(t, { settings: { retry: { enabled: true, maxRetries: 1, baseDelayMs: 1 } }, summarize: failOnce() });
    assert.ok((await retried.run()).summary.startsWith("PI SUMMARY"));
    assert.equal(retried.registry.summaries.length, 2);
    const single: CompactRun = await compactWith(t, { settings: { retry: { enabled: false } }, summarize: failOnce() });
    await assert.rejects(single.run(), /overloaded/);
    assert.equal(single.registry.summaries.length, 1);
});

test("Pi compaction fails without a chat model", async (t: TestContext): Promise<void> => {
    const { run }: CompactRun = await compactWith(t, { model: null });
    await assert.rejects(run(), { message: "No model selected" });
});

const bothLists: string = "\n\n<read-files>\na.ts\n</read-files>\n\n<modified-files>\nc.ts\n</modified-files>";
const authors: [name: string, fromHook: boolean, marker: object, lists: string, previous: string][] = [
    ["this extension", true, { decisionCompaction: { version: 1, kind: "pi" } }, bothLists, "<previous-summary>\nEARLIER\n</previous-summary>"],
    ["Pi", false, {}, bothLists, "<previous-summary>\nEARLIER\n</previous-summary>"],
    [
        "a decision compaction in the new form", true, { decisionCompaction: { version: 2, kind: "decision" } },
        "\n\n<modified-files>\nc.ts\n</modified-files>\n\n</transcript>", "<previous-summary>\nEARLIER\n\n</transcript>\n</previous-summary>",
    ],
];
for (const [name, fromHook, marker, lists, previous] of authors) {
    test(`a summary with new messages has one set of file lists after a compaction by ${name}`, async (t: TestContext): Promise<void> => {
        const session: TestSession = createSession(t);
        session.user("go");
        const kept: string = session.user("continue");
        session.manager.appendCompaction(`EARLIER${lists}`, kept, 10, { readFiles: ["a.ts"], modifiedFiles: ["c.ts"], ...marker }, fromHook);
        session.tool("read", { path: "b.ts" }, "content");
        session.user("last request ".repeat(60));
        session.assistant("Answer.");
        const rebuilt: Preparation = rebuild(session.branch(), [], limits(100), 1);
        const prepared: Preparation = prepareCompaction(session.branch(), limits(100));
        inheritFileOps(session.branch(), prepared);
        for (const preparation of [rebuilt, prepared]) {
            assert.ok(preparation.messagesToSummarize.length > 0);
            const registry: TestRegistry = createRegistry();
            const { summary }: CompactionEntryDraft = await runPiCompaction(createHost().pi, createContext(session, { registry }), preparation, undefined, FALLBACK);
            const request: string = JSON.stringify(registry.summaries[0].context.messages);
            assert.ok(request.includes(JSON.stringify(previous).slice(1, -1)));
            assert.ok(request.includes("EARLIER") && !request.includes("<read-files>") && !request.includes("<modified-files>"));
            assert.equal(summary, "PI SUMMARY\n\n<read-files>\na.ts\nb.ts\n</read-files>\n\n<modified-files>\nc.ts\n</modified-files>");
        }
    });
}

const sources: ("turn_end" | "session_before_compact")[] = ["turn_end", "session_before_compact"];
for (const source of sources) {
    test(`${source} replaces only exact inherited file lists when Pi copies a split-turn summary`, async (t: TestContext): Promise<void> => {
        const lists: string = "\n\n<read-files>\na.ts\nb.ts\n</read-files>\n\n<modified-files>\nc.ts\n</modified-files>";
        const body: string = `Quoted example:${lists}\nEnd of example.`;
        const other: string = lists.replace("a.ts", "other.ts");
        const modified: string = "\n\n<modified-files>\nc.ts\n</modified-files>";
        const end: string = "\n\n</transcript>";
        const open: string = `Introduction\n\n<transcript>\n\n<session>\n[user] <summary>x</summary> <session> <transcript>${modified}\n</session>`;
        const cases: [summary: string, history: string, version: 1 | 2][] = [
            [body + lists, body, 1],
            [body + other, body + other, 1],
            [open + modified + end, open + end, 2],
            [open + modified.replace("c.ts", "other.ts") + end, open + modified.replace("c.ts", "other.ts") + end, 2],
        ];
        for (const [summary, history, version] of cases) {
            const session: TestSession = createSession(t);
            const kept: string = session.user("continue");
            session.manager.appendCompaction(summary, kept, 10, {
                readFiles: ["a.ts", "b.ts"], modifiedFiles: ["c.ts"], decisionCompaction: { version, kind: "decision" },
            }, true);
            session.tool("edit", { path: "a.ts" }, "ok");
            session.assistant("answer".repeat(100));
            const host: FakeHost = createHost({ decisionModel: undefined, compaction: limits(1) }).load(extension);
            const ctx: FakeContext = createContext(session, { tokens: 200_000 });
            await host.emit({ type: "session_start" }, ctx);
            const preparation: Preparation = prepareCompaction(session.branch(), limits(1));
            assert.ok(preparation.isSplitTurn && preparation.turnPrefixMessages.length && !preparation.messagesToSummarize.length);
            let draft: CompactionEntryDraft;
            if (source === "turn_end") {
                draft = compactionOf((await host.turnEnd(session, ctx)).drafts[0]);
            } else {
                const signal: AbortSignal = new AbortController().signal;
                assert.equal(await host.emit({ type: source, reason: "manual", preparation, branchEntries: session.branch(), signal }, ctx), undefined);
                draft = await runPiCompaction(host.pi, ctx, preparation, signal, FALLBACK);
            }
            const updated: string = "\n\n<read-files>\nb.ts\n</read-files>\n\n<modified-files>\na.ts\nc.ts\n</modified-files>";
            assert.equal(draft.summary, `${history}\n\n---\n\n**Turn Context (split turn):**\n\nPI SUMMARY${updated}`);
            const { readFiles, modifiedFiles }: FileLists = fileLists(draft.details);
            assert.deepEqual(readFiles, ["b.ts"]);
            assert.deepEqual(modifiedFiles, ["a.ts", "c.ts"]);
        }
    });
}

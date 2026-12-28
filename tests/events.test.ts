import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";
import { getCurrentSystemMessage, type AssistantMessage, type ClassifierResult, type Message, type SystemMessage, type ToolCall, type Usage } from "@earendil-works/pi-ai";
import {
    estimateTokens, type CompactionResult, type ExtensionAPI, type ExtensionFactory, type FileOperations, type SessionBeforeCompactEvent, type SessionBeforeCompactResult, type SessionBoundaryDraft, type SessionEntry, type TurnEndEvent,
    type UsageRecord,
} from "@earendil-works/pi-coding-agent";
import { combineUsage } from "../classifier.ts";
import type { DecisionModel } from "../config.ts";
import type { Fallback, SavedDetails } from "../decision-compaction.ts";
import extension from "../index.ts";
import type { AgentMessage } from "../transcript.ts";
import harness from "./fixtures/harness.ts";
import {
    answers, assertWithinLimits, byUnit, captureStderr, chatModel, compactionOf, createContext, createHost, createRegistry, createSession, DECISION_MODEL, decisionModel, lines, longSession, newestSize, partialBatch,
    promptly, resultOf, settle, SMALL_TRIGGER, spaceOf, turnEndEvent, usageOf, type ChatModel, type ContextOptions, type FakeContext, type FakeHost, type HostEvent, type LongSession, type Notice, type OwnCompaction, type PartialBatch,
    type RecordedRequest, type Reply, type TestClassifierContext, type TestRegistry, type TestSession, type TestSettings, type ToolIds, type TurnEndOverrides, type TurnEndRun,
} from "./helpers.ts";

const TRIGGER: number = SMALL_TRIGGER.decisionCompaction.triggerTokens;
const LIMIT: number = Math.floor(0.35 * TRIGGER) * 2;
const failing: (usage?: Usage) => TestRegistry = (usage?: Usage): TestRegistry => createRegistry({ classify: (model: DecisionModel): ClassifierResult => resultOf(model, {}, { stopReason: "error", errorMessage: "HTTP 429", usage }) });
const unusable: () => TestRegistry = (): TestRegistry => createRegistry({ model: decisionModel({ contextWindow: 65_536 }) });

type NoteDraft = Extract<SessionBoundaryDraft, { type: "custom_message" }>;
type CompactReason = SessionBeforeCompactEvent["reason"];
type Preparation = Pick<SessionBeforeCompactEvent["preparation"], "tokensBefore" | "fileOps" | "messagesToSummarize" | "turnPrefixMessages">;
/** The fields of Pi's event that the extension reads. */
type CompactEvent = Omit<SessionBeforeCompactEvent, "preparation"> & { preparation: Preparation };

interface StartOptions extends ContextOptions {
    session?: TestSession;
    registry?: TestRegistry;
    settings?: TestSettings;
    factories?: ExtensionFactory[];
}

interface Started {
    ctx: FakeContext;
    host: FakeHost;
    registry: TestRegistry;
    session: TestSession;
    turnEnd(overrides?: TurnEndOverrides): Promise<TurnEndRun>;
}

interface CompactOverrides {
    reason?: CompactReason;
    tokensBefore?: number;
    signal?: AbortSignal;
    customInstructions?: string;
    preparation?: Preparation;
}

/** The compactions that Pi's threshold check does not start. */
const UNBLOCKED: CompactReason[] = ["manual", "overflow"];

/** Loads the extension for a long session at its trigger. Startup notices are dropped. */
async function start(
    t: TestContext,
    { session = longSession(t), registry = createRegistry(), settings = {}, tokens = TRIGGER, model, usageWindow, signal, hasUI, factories = [extension] }: StartOptions = {},
): Promise<Started> {
    const ctx: FakeContext = createContext(session, { registry, tokens, model, usageWindow, signal, hasUI });
    const host: FakeHost = createHost({ ...SMALL_TRIGGER, ...settings, compaction: { keepRecentTokens: 1_000, ...settings.compaction } });
    for (const factory of factories) host.load(factory);
    await host.emit({ type: "session_start", reason: "startup" }, ctx);
    ctx.notices.length = 0;
    return { ctx, host, registry, session, turnEnd: (overrides?: TurnEndOverrides): Promise<TurnEndRun> => host.turnEnd(session, ctx, overrides) };
}

const fileOps: () => FileOperations = (): FileOperations => ({ read: new Set(), written: new Set(), edited: new Set() });

/** Pi's own compaction request. `tokensBefore` defaults to the trigger. */
function beforeCompact(
    { host, ctx, session }: Started, { reason = "threshold", tokensBefore = TRIGGER, signal = new AbortController().signal, ...overrides }: CompactOverrides = {},
): Promise<{ result: SessionBeforeCompactResult | undefined; event: CompactEvent }> {
    const preparation: Preparation = { tokensBefore, fileOps: fileOps(), messagesToSummarize: [], turnPrefixMessages: [] };
    const event: CompactEvent = { type: "session_before_compact", reason, willRetry: reason === "overflow", signal, branchEntries: session.branch(), preparation, ...overrides };
    return host.emit({ ...event }, ctx).then((result: SessionBeforeCompactResult | undefined): { result: SessionBeforeCompactResult | undefined; event: CompactEvent } => ({ result, event }));
}

/** The turn that follows a compaction. Pi has redrawn the chat by then. */
const nextTurn: (run: Started) => Promise<unknown> = ({ host, ctx }: Started): Promise<unknown> => host.emit({ type: "turn_start", turnIndex: 1, timestamp: 1 }, ctx);

const kindOf: (draft: SessionBoundaryDraft | CompactionResult | undefined) => string | undefined = (draft: SessionBoundaryDraft | CompactionResult | undefined): string | undefined => (
    draft && compactionOf(draft).details.decisionCompaction.kind
);

test("a completed turn exactly at the trigger compacts and one below it does not", async (t: TestContext): Promise<void> => {
    const at: Started = await start(t);
    const { drafts }: TurnEndRun = await at.turnEnd();
    assert.deepEqual(drafts.map(({ type }: SessionBoundaryDraft): string => type), ["compaction"]);
    assert.equal(kindOf(drafts[0]), "decision");
    assert.deepEqual(at.ctx.notices, []);
    const below: Started = await start(t, { tokens: TRIGGER - 1 });
    assert.deepEqual((await below.turnEnd()).drafts, []);
    assert.equal(below.registry.requests.length, 0);
});

test("the trigger ignores Pi's own threshold in both directions", async (t: TestContext): Promise<void> => {
    const later: Started = await start(t, { settings: { compaction: { reserveTokens: 1_000 } } });
    assert.equal((await later.turnEnd()).drafts.length, 1);
    const earlier: Started = await start(t, { settings: { compaction: { reserveTokens: 995_000 } }, tokens: TRIGGER - 1 });
    assert.deepEqual((await earlier.turnEnd()).drafts, []);
});

for (const [name, factories] of Object.entries({ before: [harness, extension], after: [extension, harness] })) {
    test(`earlier drafts are kept and the task continues when the harness runs ${name} the extension`, async (t: TestContext): Promise<void> => {
        const run: Started = await start(t, { factories });
        const note: NoteDraft = { type: "custom_message", customType: "notes", content: "earlier note", display: true };
        const { drafts, results }: TurnEndRun = await run.turnEnd({ drafts: [note] });
        assert.equal(drafts[0], note);
        assert.equal(drafts.filter(({ type }: SessionBoundaryDraft): boolean => type === "compaction").length, 1);
        assert.equal(drafts.filter((draft: SessionBoundaryDraft): boolean => "customType" in draft && draft.customType === "harness").length, 1);
        assert.equal(drafts.length, 3);
        for (const result of results) assert.ok(result && !("continue" in result));
        const { summary, firstKeptEntryId }: OwnCompaction = compactionOf(drafts.find(({ type }: SessionBoundaryDraft): boolean => type === "compaction"));
        const messages: SessionBoundaryDraft[] = drafts.filter(({ type }: SessionBoundaryDraft): boolean => type === "custom_message");
        assert.ok(summary.length + newestSize(run.session, firstKeptEntryId, messages) <= LIMIT);
    });
}

test("an earlier handler's continuation survives compaction", async (t: TestContext): Promise<void> => {
    const earlier: ExtensionFactory = (pi: ExtensionAPI): void => { pi.on("turn_end", (): { continue: true } => ({ continue: true })); };
    const run: Started = await start(t, { factories: [earlier, extension] });
    const result: TurnEndRun = await run.turnEnd();
    assert.equal(kindOf(result.drafts[0]), "decision");
    assert.ok(!("continue" in (result.results[1] ?? {})));
    assert.equal(result.continue, true);
});

test("exactly 500 characters are reserved in either harness order and none for manual compaction", async (t: TestContext): Promise<void> => {
    t.mock.timers.enable({ apis: ["Date"], now: 1_800_000_000_000 });
    const session: TestSession = createSession(t);
    const user: string = session.user("go");
    const candidate: string = "K".repeat(2_000);
    const keep: ToolIds = session.tool("read", { path: "keep" }, candidate);
    session.tool("read", { path: "drop" }, "D".repeat(800));
    const last: ToolIds = session.tool("bash", { command: "test" }, "T".repeat(3_000));
    const note: NoteDraft = { type: "custom_message", customType: "notes", content: "n".repeat(160), display: true };
    const registry: TestRegistry = createRegistry({ decide: byUnit({ [keep.result]: { needed: 1 } }) });
    const manual: Started = await start(t, { session, registry });
    // Measure the fixed text, file lists and cut note once. Only user text grows.
    const baseline: OwnCompaction = compactionOf((await beforeCompact(manual, { reason: "manual" })).result?.compaction);
    assert.equal(baseline.firstKeptEntryId, last.assistant);
    assert.ok(baseline.summary.includes(candidate));
    const free: number = LIMIT - baseline.summary.length - newestSize(session, last.assistant);
    for (const order of ["manual", "before", "after"]) {
        const factories: ExtensionFactory[] = order === "before" ? [harness, extension] : [extension, harness];
        const run: Started = await start(t, { session, registry, factories });
        let extra: number = 0;
        if (order !== "manual") {
            const { drafts }: TurnEndRun = await run.turnEnd({ drafts: [note] });
            const index: number = drafts.findIndex(({ type }: SessionBoundaryDraft): boolean => type === "compaction");
            assert.equal(index, order === "before" ? 2 : 1);
            extra = 500 + drafts.slice(0, index).reduce((sum: number, draft: SessionBoundaryDraft): number => sum + spaceOf({ role: "custom", content: (draft as NoteDraft).content } as AgentMessage), 0);
        }
        for (const over of [0, 1]) {
            session.edit(user, "go" + "u".repeat(free - extra + over));
            const compact: OwnCompaction = order === "manual"
                ? compactionOf((await beforeCompact(manual, { reason: "manual" })).result?.compaction)
                : compactionOf((await run.turnEnd({ drafts: [note] })).drafts.find(({ type }: SessionBoundaryDraft): boolean => type === "compaction"));
            assert.equal(kindOf(compact), "decision");
            assert.equal(compact.firstKeptEntryId, last.assistant);
            assert.equal(compact.summary.includes(candidate), over === 0, `${order}: ${over} characters over`);
        }
        session.edit(user, "go");
    }
});

test("messages of earlier handlers count toward the trigger", async (t: TestContext): Promise<void> => {
    const run: Started = await start(t, { tokens: TRIGGER - 25 });
    const note: (length: number) => NoteDraft = (length: number): NoteDraft => ({ type: "custom_message", customType: "notes", content: "n".repeat(length), display: true });
    assert.equal((await run.turnEnd({ drafts: [note(96)] })).drafts.length, 1);
    assert.equal((await run.turnEnd({ drafts: [note(100)] })).drafts.length, 2);
});

/** Session messages with two system messages, and the estimate that folds them into one. */
function projected(session: TestSession, drafts: SessionBoundaryDraft[]): { context: TurnEndEvent["context"]; estimate: number } {
    const { context }: TurnEndEvent = turnEndEvent(session, drafts);
    const contextMessages: AgentMessage[] = [
        { role: "system", content: "prompt ".repeat(50), sections: { tools: "old ".repeat(100) }, timestamp: 1 }, ...context.contextMessages, { role: "system", content: "", sections: { tools: "new" }, timestamp: 2 },
    ];
    const system: SystemMessage | undefined = getCurrentSystemMessage(contextMessages as Message[]);
    assert.ok(system);
    const messages: AgentMessage[] = [system, ...contextMessages.filter(({ role }: AgentMessage): boolean => role !== "system")];
    return { context: { ...context, contextMessages }, estimate: messages.reduce((sum: number, message: AgentMessage): number => sum + estimateTokens(message), 0) };
}

test("a draft edit replaces Pi's estimate with one that counts the effective system message once", async (t: TestContext): Promise<void> => {
    const session: LongSession = longSession(t);
    const drafts: SessionBoundaryDraft[] = [
        { type: "context_edit", targetId: session.tools[0].result, replacement: { content: "short" } }, { type: "custom_message", customType: "notes", content: "n".repeat(400), display: true },
    ];
    const { context, estimate }: { context: TurnEndEvent["context"]; estimate: number } = projected(session, drafts);
    const cases: [triggerTokens: number, compacted: boolean][] = [[estimate, true], [estimate + 1, false]];
    for (const [triggerTokens, compacted] of cases) {
        const run: Started = await start(t, { session, tokens: 900_000, settings: { decisionCompaction: { triggerTokens } } });
        const result: TurnEndRun = await run.turnEnd({ drafts, context });
        assert.equal(result.drafts.some(({ type }: SessionBoundaryDraft): boolean => type === "compaction"), compacted, `trigger ${triggerTokens}`);
    }
});

test("an unknown context size is estimated from the projected messages", async (t: TestContext): Promise<void> => {
    const session: LongSession = longSession(t);
    const { context, estimate }: { context: TurnEndEvent["context"]; estimate: number } = projected(session, []);
    const cases: [triggerTokens: number, compacted: boolean][] = [[estimate, true], [estimate + 1, false]];
    for (const [triggerTokens, compacted] of cases) {
        const run: Started = await start(t, { session, tokens: null, settings: { decisionCompaction: { triggerTokens } } });
        assert.equal((await run.turnEnd({ context })).drafts.length === 1, compacted, `trigger ${triggerTokens}`);
    }
});

interface LengthStop {
    output: number;
    toolResult?: boolean;
    model?: string;
}

/** A long session whose last response stopped at a length limit. */
function lengthStop(t: TestContext, { output, toolResult = false, model = "chat" }: LengthStop): LongSession {
    const session: LongSession = longSession(t);
    const content: AssistantMessage["content"] = [{ type: "text", text: "Partial answer" }, ...(toolResult ? [{ type: "toolCall", id: "cut", name: "read", arguments: { path: "a" } } satisfies ToolCall] : [])];
    session.assistant(content, { stopReason: "length", model, usage: usageOf({ output }) });
    if (toolResult) session.result("cut", "read", "ok");
    return session;
}

test("only a recoverable length stop is left to Pi's overflow recovery", async (t: TestContext): Promise<void> => {
    const chat: ChatModel = chatModel({ maxTokens: 1_000 });
    const router: ChatModel = chatModel({ id: "router", api: "pi-virtual", maxTokens: 0 });
    const models: ChatModel[] = [chat, router];
    const cases: [name: string, stop: LengthStop, model: ChatModel, compacted: boolean][] = [
        ["below the output limit", { output: 999 }, chat, false],
        ["below the output limit of the model behind a virtual one", { output: 999 }, router, false],
        ["at the output limit", { output: 1_000 }, chat, true],
        ["at the output limit behind a virtual model", { output: 1_000 }, router, true],
        ["with tool results", { output: 999, toolResult: true }, chat, true],
        ["from another model", { output: 999, model: "previous" }, chat, true],
    ];
    for (const [name, stop, model, compacted] of cases) {
        const run: Started = await start(t, { session: lengthStop(t, stop), model, registry: createRegistry({ models }) });
        assert.equal((await run.turnEnd()).drafts.length === 1, compacted, name);
    }
});

function entryOf(session: TestSession, id: string): SessionEntry {
    const entry: SessionEntry | undefined = session.entry(id);
    assert.ok(entry);
    return entry;
}

test("length recovery ignores responses at or before the latest active compaction", async (t: TestContext): Promise<void> => {
    for (const offset of [-1, 0, 1]) {
        const session: LongSession = longSession(t);
        const compact: () => string = (): string => session.manager.appendCompaction("earlier", session.tools[0].assistant, 1);
        const previous: string = compact();
        const latest: string = compact();
        const time: number = Date.parse(entryOf(session, latest).timestamp);
        entryOf(session, previous).timestamp = new Date(time - 100).toISOString();
        const foreign: string = compact();
        entryOf(session, foreign).timestamp = new Date(time + 100).toISOString();
        session.manager.branch(latest);
        session.assistant("Partial answer", { timestamp: time + offset, stopReason: "length", usage: usageOf({ output: 10 }) });
        const run: Started = await start(t, { session });
        assert.equal((await run.turnEnd()).drafts.length, offset <= 0 ? 1 : 0, `offset ${offset}`);
        run.ctx.tokens = TRIGGER - 1;
        assert.deepEqual((await run.turnEnd()).drafts, []);
    }
});

test("a response hidden by a draft edit is not left to Pi's recovery", async (t: TestContext): Promise<void> => {
    const session: LongSession = lengthStop(t, { output: 999 });
    const run: Started = await start(t, { session, model: chatModel({ maxTokens: 1_000 }), settings: { decisionCompaction: { triggerTokens: 100 } } });
    const targetId: string | null = session.manager.getLeafId();
    assert.ok(targetId);
    const drafts: SessionBoundaryDraft[] = [{ type: "context_edit", targetId, replacement: null }];
    assert.deepEqual((await run.turnEnd({ drafts })).drafts.map(({ type }: SessionBoundaryDraft): string => type), ["context_edit", "compaction"]);
});

test("nothing starts after a completed turn when automatic compaction cannot run", async (t: TestContext): Promise<void> => {
    const cases: [name: string, options: StartOptions, overrides?: TurnEndOverrides][] = [
        ["disabled", { settings: { compaction: { enabled: false } } }],
        ["trigger not positive", { model: chatModel({ contextWindow: 5_000 }), settings: { compaction: { reserveTokens: 5_000 } } }],
        ["window unknown", { model: chatModel({ contextWindow: 0 }) }],
        ["aborted turn", {}, { outcome: "aborted" }],
        ["failed turn", {}, { outcome: "error" }],
        ["compacted by another handler", {}, { drafts: [{ type: "compaction", summary: "other", firstKeptEntryId: null }] }],
    ];
    for (const [name, options, overrides] of cases) {
        const run: Started = await start(t, options);
        const { drafts }: TurnEndRun = await run.turnEnd(overrides);
        assert.deepEqual(drafts, overrides?.drafts ?? [], name);
        assert.equal(run.registry.requests.length + run.registry.summaries.length, 0, name);
        assert.deepEqual(run.ctx.notices, [], name);
    }
});

test("a failed request warns once and starts Pi compaction at the same point", async (t: TestContext): Promise<void> => {
    const run: Started = await start(t, { registry: failing() });
    const { drafts }: TurnEndRun = await run.turnEnd();
    assert.equal(run.registry.requests.length, 2);
    assert.equal(kindOf(drafts[0]), "pi");
    assert.ok(compactionOf(drafts[0]).summary.includes("PI SUMMARY"));
    assert.equal(compactionOf(drafts[0]).usage?.cost.total, 0.5);
    assert.deepEqual(run.ctx.notices, [], "the redraw after the compaction would remove a warning shown now");
    await nextTurn(run);
    await nextTurn(run);
    assert.deepEqual(run.ctx.notices, [{ message: "pi-decision-compaction: HTTP 429; fell back to Pi compaction.", type: "warning" }]);
});

test("the selected classifier ID and window govern decision request splitting", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    // Escaping makes the request larger than the smaller window allows without reaching the question limit.
    session.tool("read", { path: "big" }, lines(4_000, "\\".repeat(80)));
    session.assistant("Done.");
    for (const contextWindow of [262_144, 524_288]) {
        const id: string = `fixture/decider-${contextWindow}`;
        const registry: TestRegistry = createRegistry({ model: decisionModel({ id, contextWindow }) });
        const settings: TestSettings = { decisionModel: DECISION_MODEL, decisionCompaction: { triggerTokens: TRIGGER, decisionModel: id } };
        const run: Started = await start(t, { session, registry, settings });
        assert.equal(kindOf((await run.turnEnd()).drafts[0]), "decision");
        assert.ok(contextWindow === 262_144 ? registry.requests.length > 2 : registry.requests.length === 2);
        assertWithinLimits(registry.requests, contextWindow, id);
        for (const { model } of registry.requests) assert.equal(model.id, id);
        const asked: string[] = registry.requests.flatMap(({ questions }: RecordedRequest): string[] => Object.keys(questions));
        assert.equal(asked.length, 400, "every question is asked in two orders");
        assert.equal(new Set(asked).size, 200);
    }
});

/** A session that needs several scoring requests. Escaping doubles the serialized size, so even a two-worker scheduler needs at least two batches. */
function splitSession(t: TestContext): TestSession {
    const session: TestSession = createSession(t);
    session.user("go");
    for (let i: number = 0; i < 4; i++) session.tool("read", { path: String(i) }, `${i}${"\\".repeat(300_000)}`);
    session.assistant("Done.");
    return session;
}

test("a failed request discards partial scores and starts Pi compaction without waiting for siblings", async (t: TestContext): Promise<void> => {
    const session: TestSession = splitSession(t);
    const batch: PartialBatch = partialBatch(t, { dead: 1 });
    const run: Started = await start(t, { session, registry: batch.registry });
    const { drafts }: TurnEndRun = await promptly(run.turnEnd());
    assert.deepEqual(drafts.map(kindOf), ["pi"]);
    assert.ok(compactionOf(drafts[0]).summary.includes("PI SUMMARY"));
    await batch.checkCancellation();
    await nextTurn(run);
    assert.deepEqual(run.ctx.notices, [{ type: "warning", message: `pi-decision-compaction: ${batch.reason}; fell back to Pi compaction.` }]);
});

test("without a UI the failure warning goes to stderr", async (t: TestContext): Promise<void> => {
    const run: Started = await start(t, { registry: failing(), hasUI: false });
    assert.equal(await captureStderr((): Promise<TurnEndRun> => run.turnEnd()), "pi-decision-compaction: HTTP 429; fell back to Pi compaction.\n");
});

test("a Pi compaction that fails or is cancelled at turn end shows the failure warning at once", async (t: TestContext): Promise<void> => {
    const warning: string = "pi-decision-compaction: HTTP 429; fell back to Pi compaction.";
    for (const cancelled of [false, true]) {
        const controller: AbortController = new AbortController();
        const registry: TestRegistry = failing();
        const { streamSimple }: TestRegistry = createRegistry({
            summarize(): Reply {
                if (cancelled) controller.abort();
                return { stopReason: cancelled ? "aborted" : "error", errorMessage: "bad request" };
            },
        });
        const run: Started = await start(t, { registry: Object.assign(registry, { streamSimple }), signal: controller.signal });
        assert.deepEqual((await run.turnEnd()).drafts, []);
        assert.deepEqual(run.ctx.notices[0], { message: warning, type: "warning" });
        assert.deepEqual(run.ctx.notices.slice(1).map(({ type }: Notice): string | undefined => type), cancelled ? [] : ["error"]);
    }
});

test("Pi compaction runs silently when decision compaction does not apply", async (t: TestContext): Promise<void> => {
    const crowded: LongSession = longSession(t);
    crowded.user("u".repeat(LIMIT));
    crowded.assistant("Done.");
    const uncut: TestRegistry = createRegistry({ decide: (): { needed: number } => ({ needed: 1 }) });
    const cases: [reason: string, options: StartOptions, asked: boolean][] = [
        ["nothing would be cut", { registry: uncut, tokens: 100_000, settings: { decisionCompaction: { triggerTokens: 100_000 } } }, true],
        ["the result is over the limit", { session: crowded }, true],
        ["no usable decision model", { registry: unusable() }, false],
    ];
    for (const [reason, options, asked] of cases) {
        const session: TestSession = options.session ?? longSession(t);
        const run: Started = await start(t, { ...options, session });
        const [draft]: SessionBoundaryDraft[] = (await run.turnEnd()).drafts;
        assert.equal(kindOf(draft), "pi", reason);
        assert.equal(savedFallback(draft).reason, reason);
        assert.deepEqual(run.ctx.notices, [], reason);
        assert.equal(run.registry.requests.length, asked ? 2 : 0, reason);
    }
});

test("a --no-session session is compacted by decision at the same trigger", async (t: TestContext): Promise<void> => {
    const run: Started = await start(t, { session: longSession(t, { persisted: false }) });
    assert.deepEqual((await run.turnEnd()).drafts.map(kindOf), ["decision"]);
    assert.equal(run.registry.requests.length, 2);
    assert.deepEqual(run.ctx.notices, []);
    assert.equal(kindOf((await beforeCompact(run, { reason: "manual" })).result?.compaction), "decision");
    run.ctx.tokens = TRIGGER - 1;
    assert.deepEqual((await run.turnEnd()).drafts, []);
});

type SavedCompaction = [summary: string, version: 1 | 2, kind: "decision" | "pi"];

test("only the latest compaction in the new form is sent without Pi's wrapper", async (t: TestContext): Promise<void> => {
    const current: SavedCompaction = ["NEW", 2, "decision"];
    const fallback: SavedCompaction = ["PI", 2, "pi"];
    const cases: [name: string, saved: SavedCompaction[], shown: string, unwrapped: boolean][] = [
        ["new form", [current], "NEW", true],
        ["text changed by another extension", [current], "CHANGED", false],
        ["saved before the change", [["OLD", 1, "decision"]], "OLD", false],
        ["Pi fallback", [fallback], "PI", false],
        ["Pi fallback after the new form", [current, fallback], "PI", false],
    ];
    for (const [name, saved, shown, unwrapped] of cases) {
        const session: LongSession = longSession(t);
        for (const [summary, version, kind] of saved) session.manager.appendCompaction(summary, session.last.assistant, 10, { decisionCompaction: { version, kind } }, true);
        const { host, ctx }: Started = await start(t, { session, registry: unusable() });
        const messages: AgentMessage[] = [
            { role: "system", content: "prompt", timestamp: 1 },
            { role: "compactionSummary", summary: shown, tokensBefore: 10, timestamp: 5 },
            { role: "user", content: "next", timestamp: 6 },
            { role: "system", content: "later", timestamp: 7 },
        ];
        const result: { messages?: AgentMessage[] } | undefined = (await host.emit({ type: "context_with_system", messages }, ctx)) as { messages?: AgentMessage[] } | undefined;
        const sent: AgentMessage = unwrapped ? { role: "user", content: [{ type: "text", text: "NEW" }], timestamp: 5 } : messages[1];
        assert.deepEqual(result?.messages ?? messages, [messages[0], sent, ...messages.slice(2)], name);
    }
});

test("nothing happens when neither compaction has anything to compact", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    session.manager.appendCompaction("SUMMARY", session.assistant("Answer."), 10);
    const run: Started = await start(t, { session });
    assert.deepEqual((await run.turnEnd()).drafts, []);
    assert.deepEqual(run.ctx.notices, []);
    assert.equal(run.registry.summaries.length, 0);
});

test("a failed Pi compaction reports the error and blocks Pi's check until a turn starts or the run settles", async (t: TestContext): Promise<void> => {
    const releases: HostEvent[] = [{ type: "turn_start", turnIndex: 1, timestamp: 1 }, { type: "agent_settled", aborted: false }];
    for (const release of releases) {
        const registry: TestRegistry = createRegistry({ model: decisionModel({ contextWindow: 65_536 }), summarize: (): Reply => ({ stopReason: "error", errorMessage: "bad request" }) });
        const run: Started = await start(t, { registry });
        const count: number = run.session.entries().length;
        assert.deepEqual((await run.turnEnd()).drafts, []);
        assert.equal(run.session.entries().length, count);
        assert.equal(run.ctx.notices.length, 1);
        assert.equal(run.ctx.notices[0].type, "error");
        assert.match(run.ctx.notices[0].message, /^pi-decision-compaction: Pi compaction failed: .*bad request/);
        assert.deepEqual((await beforeCompact(run)).result, { cancel: true });
        for (const reason of UNBLOCKED) assert.equal((await beforeCompact(run, { reason })).result, undefined, reason);
        await run.host.emit(release, run.ctx);
        assert.equal((await beforeCompact(run)).result, undefined, release.type);
    }
});

interface Aborted {
    stopReason: "aborted";
}

test("Escape after a completed turn cancels both compactions without a message", async (t: TestContext): Promise<void> => {
    for (const step of ["decision", "pi"]) {
        const controller: AbortController = new AbortController();
        const aborted: Aborted = { stopReason: "aborted" };
        const abort: () => Aborted = (): Aborted => {
            controller.abort();
            return aborted;
        };
        const registry: TestRegistry = step === "decision"
            ? createRegistry({ classify: (model: DecisionModel): ClassifierResult => resultOf(model, {}, abort()) })
            : createRegistry({ model: decisionModel({ contextWindow: 65_536 }), summarize: abort });
        const run: Started = await start(t, { registry, signal: controller.signal });
        assert.deepEqual((await run.turnEnd()).drafts, [], step);
        assert.deepEqual(run.ctx.notices, [], step);
        assert.equal(registry.summaries.length, step === "decision" ? 0 : 1);
        assert.deepEqual((await beforeCompact(run)).result, { cancel: true }, step);
    }
});

test("Pi's threshold check is cancelled below the trigger and used at or above it", async (t: TestContext): Promise<void> => {
    const run: Started = await start(t);
    assert.deepEqual((await beforeCompact(run, { tokensBefore: TRIGGER - 1 })).result, { cancel: true });
    assert.equal(run.registry.requests.length, 0);
    // Pi reports even an extension cancellation before another attempt can start.
    await run.host.emit({ type: "session_compact_failed", reason: "threshold", aborted: true, willRetry: false, fromExtension: false }, run.ctx);
    assert.deepEqual((await beforeCompact(run)).result, { cancel: true });
    assert.equal(run.registry.requests.length, 0);
    await run.host.emit({ type: "turn_start", turnIndex: 1, timestamp: 1 }, run.ctx);
    const { result }: { result: SessionBeforeCompactResult | undefined; event: CompactEvent } = await beforeCompact(run);
    const compaction: OwnCompaction = compactionOf(result?.compaction);
    assert.equal(kindOf(compaction), "decision");
    assert.equal(result?.compaction?.tokensBefore, TRIGGER);
    assert.ok(compaction.summary.length + newestSize(run.session, compaction.firstKeptEntryId) <= LIMIT);
});

test("/compact and overflow recovery are never cancelled for size", async (t: TestContext): Promise<void> => {
    const run: Started = await start(t);
    for (const reason of UNBLOCKED) {
        const { result }: { result: SessionBeforeCompactResult | undefined; event: CompactEvent } = await beforeCompact(run, { reason, tokensBefore: 100 });
        const compaction: OwnCompaction = compactionOf(result?.compaction);
        assert.equal(kindOf(compaction), "decision", reason);
        assert.equal(result?.compaction?.tokensBefore, 100);
    }
});

test("without a trigger Pi's check is cancelled and /compact uses Pi compaction", async (t: TestContext): Promise<void> => {
    const run: Started = await start(t, { model: chatModel({ contextWindow: 5_000 }), settings: { compaction: { reserveTokens: 5_000 } } });
    assert.deepEqual((await beforeCompact(run, { tokensBefore: 900_000 })).result, { cancel: true });
    for (const reason of UNBLOCKED) assert.equal((await beforeCompact(run, { reason })).result, undefined);
    assert.equal(run.registry.requests.length, 0);
});

test("/compact still works when automatic compaction is disabled", async (t: TestContext): Promise<void> => {
    const run: Started = await start(t, { settings: { compaction: { enabled: false } } });
    assert.equal(kindOf((await beforeCompact(run, { reason: "manual" })).result?.compaction), "decision");
});

test("/compact instructions are part of the scoring request", async (t: TestContext): Promise<void> => {
    const run: Started = await start(t);
    await beforeCompact(run, { reason: "manual", customInstructions: "Keep the AUTH findings." });
    assert.ok(run.registry.requests.length > 0);
    for (const { state } of run.registry.requests) assert.ok(state.includes("Keep the AUTH findings."));
});

test("a failed decision compaction leaves Pi's own compaction running with the inherited file lists", async (t: TestContext): Promise<void> => {
    for (const decisionCompaction of [{ version: 1, kind: "decision", archive: "/archive", cut: {} }, { version: 2, kind: "decision" }]) {
        const session: LongSession = longSession(t);
        session.manager.appendCompaction("TRIMMED", session.last.assistant, 10, { readFiles: ["early.ts"], modifiedFiles: ["changed.ts"], decisionCompaction }, true);
        session.assistant("More work.");
        const run: Started = await start(t, { session, registry: failing() });
        const { result, event }: { result: SessionBeforeCompactResult | undefined; event: CompactEvent } = await beforeCompact(run, { reason: "overflow" });
        assert.equal(result, undefined);
        assert.deepEqual(event.preparation.fileOps, { read: new Set(["early.ts"]), written: new Set(), edited: new Set(["changed.ts"]) });
    }
});

test("files of shell commands reach the lists of the compaction that Pi continues", async (t: TestContext): Promise<void> => {
    const run: Started = await start(t, { registry: unusable() });
    const messages: (command: string) => AgentMessage[] = (command: string): AgentMessage[] => [{ role: "assistant", content: [{ type: "toolCall", id: command, name: "bash", arguments: { command } }] } as unknown as AssistantMessage];
    const preparation: Preparation = { tokensBefore: TRIGGER, fileOps: fileOps(), messagesToSummarize: messages("cat src/a.ts"), turnPrefixMessages: messages("rm src/b.ts") };
    assert.equal((await beforeCompact(run, { reason: "manual", preparation })).result, undefined);
    assert.deepEqual(preparation.fileOps, { read: new Set(["src/a.ts"]), written: new Set(), edited: new Set(["src/b.ts"]) });
});

/** The record of a Pi compaction that the extension ran. */
function savedFallback(draft: SessionBoundaryDraft): Fallback {
    const saved: SavedDetails = compactionOf(draft).details.decisionCompaction;
    assert.ok(saved.kind === "pi");
    return saved;
}

const COST: Usage = usageOf({ input: 100, output: 10, cost: 0.25 });
/** The usage of a session that fits one request, which is sent in two orders. */
const BOTH: Usage = combineUsage(COST, COST) ?? assert.fail("two usages have a sum");

test("a decision compaction carries its usage and its record at both events", async (t: TestContext): Promise<void> => {
    const run: Started = await start(t, { registry: createRegistry({
        classify: (model: DecisionModel, { questions }: TestClassifierContext): ClassifierResult => resultOf(model, answers(questions, (): { dead: number } => ({ dead: 1 })), { usage: COST }),
    }) });
    const [draft]: SessionBoundaryDraft[] = (await run.turnEnd()).drafts;
    const { result }: { result: SessionBeforeCompactResult | undefined; event: CompactEvent } = await beforeCompact(run, { reason: "manual" });
    const compaction: OwnCompaction = compactionOf(result?.compaction);
    for (const { usage, details } of [compactionOf(draft), compaction]) {
        assert.ok(usage);
        assert.equal(usage.cost.total, 0.5);
        assert.equal(usage.input, 200);
        const saved: SavedDetails = details.decisionCompaction;
        assert.ok(saved.kind === "decision" && saved.attempt?.scores);
        assert.deepEqual(Object.keys(saved).sort(), ["attempt", "kind", "version"]);
        assert.equal(saved.version, 2);
        const { attempt }: Extract<SavedDetails, { kind: "decision" }> = saved;
        assert.deepEqual([attempt.model, attempt.requests, attempt.usage], [DECISION_MODEL, 2, usage]);
        assert.ok(Number.isInteger(attempt.durationMs) && attempt.durationMs >= 0);
        assert.deepEqual(Object.keys(saved.attempt.scores.byId), Object.keys(run.registry.requests[0].questions));
    }
    assert.deepEqual(run.host.usages, [], "the compaction entry already counts the usage");
});

test("the usage of a failed attempt is added to the Pi compaction after it", async (t: TestContext): Promise<void> => {
    const run: Started = await start(t, { registry: failing(COST) });
    const [draft]: SessionBoundaryDraft[] = (await run.turnEnd()).drafts;
    const { usage }: OwnCompaction = compactionOf(draft);
    assert.ok(usage);
    // The fake chat model reports 7 input and 3 output tokens for 0.5.
    assert.deepEqual([usage.input, usage.output, usage.totalTokens, usage.cost.total], [207, 23, 230, 1]);
    const { reason, attempt }: Fallback = savedFallback(draft);
    assert.ok(attempt?.usage);
    assert.equal(reason, "HTTP 429");
    assert.deepEqual([attempt.model, attempt.requests, attempt.usage.cost.total, "scores" in attempt], [DECISION_MODEL, 2, 0.5, false]);
    assert.deepEqual(run.host.usages, []);
});

test("usage without a compaction entry of this extension is recorded on its own", async (t: TestContext): Promise<void> => {
    const record: (note: string, usage?: Usage) => UsageRecord[] = (note: string, usage: Usage = BOTH): UsageRecord[] => [{ kind: "decision_compaction", provider: "openrouter", model: DECISION_MODEL, usage, note }];
    const continued: Started = await start(t, { registry: failing(COST) });
    assert.equal((await beforeCompact(continued, { reason: "manual" })).result, undefined);
    assert.deepEqual(continued.host.usages, record("HTTP 429"));

    const { streamSimple }: TestRegistry = createRegistry({ summarize: (): Reply => ({ stopReason: "error", errorMessage: "bad request" }) });
    const failed: Started = await start(t, { registry: Object.assign(failing(COST), { streamSimple }) });
    assert.deepEqual((await failed.turnEnd()).drafts, []);
    assert.deepEqual(failed.host.usages, record("HTTP 429"));

    const controller: AbortController = new AbortController();
    const registry: TestRegistry = createRegistry({
        async classify(model: DecisionModel, { questions }: TestClassifierContext): Promise<ClassifierResult> {
            if (registry.requests.length === 1) return resultOf(model, answers(questions, (): { dead: number } => ({ dead: 1 })), { usage: COST });
            await settle();
            controller.abort();
            return resultOf(model, {}, { stopReason: "aborted" });
        },
    });
    const cancelled: Started = await start(t, { session: splitSession(t), registry, signal: controller.signal });
    assert.deepEqual((await cancelled.turnEnd()).drafts, []);
    assert.deepEqual(cancelled.host.usages, record("cancelled", COST));
});

test("a turn-end Pi compaction keeps the file lists of the earlier decision compaction", async (t: TestContext): Promise<void> => {
    const session: LongSession = longSession(t);
    const first: Started = await start(t, { session });
    const { summary, firstKeptEntryId, details }: OwnCompaction = compactionOf((await first.turnEnd()).drafts[0]);
    session.manager.appendCompaction(summary, firstKeptEntryId, 10, details, true);
    session.tool("edit", { path: "src/file1.ts" }, "ok");
    session.tool("read", { path: "src/new.ts" }, lines(60, "NEW"));
    session.assistant("Done.");
    const second: Started = await start(t, { session, registry: failing(), settings: { compaction: { keepRecentTokens: 1 } } });
    const [draft]: SessionBoundaryDraft[] = (await second.turnEnd()).drafts;
    assert.equal(kindOf(draft), "pi");
    assert.deepEqual(compactionOf(draft).details.readFiles, [0, 2, 3, 4, 5].map((index: number): string => `src/file${index}.ts`).concat("src/new.ts"));
    assert.deepEqual(compactionOf(draft).details.modifiedFiles, ["src/file1.ts"]);
});

test("cancelling a compaction that Pi started applies neither compaction", async (t: TestContext): Promise<void> => {
    const controller: AbortController = new AbortController();
    const registry: TestRegistry = createRegistry({
        classify(model: DecisionModel): ClassifierResult {
            controller.abort();
            return resultOf(model, {}, { stopReason: "aborted" });
        },
    });
    const run: Started = await start(t, { registry });
    assert.deepEqual((await beforeCompact(run, { reason: "manual", signal: controller.signal })).result, { cancel: true });
    assert.deepEqual(run.ctx.notices, []);
});

test("only a failed threshold compaction blocks the next threshold check", async (t: TestContext): Promise<void> => {
    const run: Started = await start(t);
    const failed: (reason: CompactReason) => Promise<unknown> = (reason: CompactReason): Promise<unknown> => run.host.emit(
        { type: "session_compact_failed", reason, aborted: false, willRetry: false, fromExtension: false, errorMessage: "failed" }, run.ctx,
    );
    for (const reason of UNBLOCKED) await failed(reason);
    assert.equal(kindOf((await beforeCompact(run)).result?.compaction), "decision");
    await failed("threshold");
    assert.deepEqual((await beforeCompact(run)).result, { cancel: true });
    assert.equal(kindOf((await beforeCompact(run, { reason: "overflow" })).result?.compaction), "decision");
});

test("Pi fallback uses the current model's keepRecentTokens override at the cut point", async (t: TestContext): Promise<void> => {
    const session: LongSession = longSession(t);
    const compaction: { keepRecentTokens: number; modelOverrides: { "fixture/chat": { keepRecentTokens: number } } } = { keepRecentTokens: 1, modelOverrides: { "fixture/chat": { keepRecentTokens: 2_000 } } };
    const run: Started = await start(t, { session, settings: { compaction }, registry: unusable() });
    // One large result is about 1,500 Pi tokens. Crossing 2,000 in the preceding result retains the next call.
    const overridden: OwnCompaction = compactionOf((await run.turnEnd()).drafts[0]);
    assert.equal(kindOf(overridden), "pi");
    assert.equal(overridden.firstKeptEntryId, session.tools[5].assistant);
    run.ctx.model = chatModel({ id: "other" });
    const ordinary: OwnCompaction = compactionOf((await run.turnEnd()).drafts[0]);
    assert.equal(ordinary.firstKeptEntryId, session.last.assistant);
    assert.equal(run.registry.summaries.at(-1)?.model.id, "other");
});

test("a virtual selection uses the routed usage window for the trigger", async (t: TestContext): Promise<void> => {
    const model: ChatModel = chatModel({ api: "pi-virtual", id: "router" });
    const run: Started = await start(t, { model, usageWindow: 8_000, settings: { compaction: { reserveTokens: 2_000 } }, tokens: 5_999 });
    assert.deepEqual((await run.turnEnd()).drafts, []);
    run.ctx.tokens = 6_000;
    assert.equal(kindOf((await run.turnEnd()).drafts[0]), "decision");
});

test("the trigger follows a model switch", async (t: TestContext): Promise<void> => {
    const run: Started = await start(t, { settings: { compaction: { reserveTokens: 2_000 } }, tokens: 6_000 });
    assert.deepEqual((await run.turnEnd()).drafts, []);
    run.ctx.model = chatModel({ contextWindow: 8_000 });
    assert.equal((await run.turnEnd()).drafts.length, 1);
});

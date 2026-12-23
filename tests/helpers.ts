import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { TestContext } from "node:test";
import type {
    Api, AssistantMessage, ClassifierAnswer, ClassifierChoiceAnswer, ClassifierChoiceQuestion, ClassifierResult, Context, ImageContent, Model, ModelsClassifierOptions, SimpleStreamOptions, SystemMessage, TextContent,
    ThinkingContent, ToolCall, ToolResultMessage, Usage, UserMessage,
} from "@earendil-works/pi-ai";
import {
    createEventBus, SessionManager,
    type CompactionEntryDraft, type CompactionResult, type ContextEditableContent, type ContextUsage, type ExtensionAPI, type ExtensionContext, type ExtensionEvent, type ExtensionFactory, type ProjectedSessionEntry,
    type SessionBeforeCompactResult, type SessionBoundaryDraft, type SessionEntry, type SessionHeader, type SessionMessageEntry, type SessionProjection, type ToolDefinition, type TurnEndEvent, type TurnEndEventResult, type UsageRecord,
} from "@earendil-works/pi-coding-agent";
import type { DecisionRequest, Questions, Scores } from "../classifier.ts";
import type { DecisionModel, ModelRegistry } from "../config.ts";
import type { FileLists, SavedDetails } from "../decision-compaction.ts";
import type { AgentMessage } from "../transcript.ts";

export type BashMessage = Extract<AgentMessage, { role: "bashExecution" }>;
export type ChatModel = Model<Api>;
/** Pi's settings with those of this extension. The latter can be invalid. */
export type TestSettings = ReturnType<ExtensionAPI["getSettings"]> & { decisionModel?: string; decisionCompaction?: unknown };
/** Probabilities by label. */
export type LabelScores = Scores[string];
/** Scores one question of the decision model. */
export type Decide = (question: ClassifierChoiceQuestion, id: string) => LabelScores;

export interface Workspace {
    dir: string;
    agentDir: string;
    archiveDir: string;
}

/** The IDs of a tool call and its result. */
export interface ToolIds {
    assistant: string;
    callId: string;
    call: string;
    result: string;
}

export type ToolExtra = Partial<ToolResultMessage> & { text?: string };

export interface TestSession extends Workspace {
    manager: SessionManager;
    archiveFile: string;
    system(chars: number, extra?: Partial<SystemMessage>): string;
    user(content: UserMessage["content"]): string;
    assistant(content: string | AssistantMessage["content"], extra?: Partial<AssistantMessage>): string;
    result(callId: string, name: string, content: string | ToolResultMessage["content"], extra?: Partial<ToolResultMessage>): string;
    tool(name: string, args: ToolCall["arguments"], output: string | ToolResultMessage["content"], extra?: ToolExtra): ToolIds;
    bash(command: string, output: string, extra?: Partial<BashMessage>): string;
    custom(customType: string, content: string): string;
    edit(targetId: string, content: ContextEditableContent | null): string;
    entry(id: string): SessionEntry | undefined;
    entries(): SessionEntry[];
    branch(): SessionEntry[];
}

export interface LongSession extends TestSession {
    tools: ToolIds[];
    last: ToolIds;
}

export interface SessionOptions {
    persisted?: boolean;
}

/** The request of this extension to the decision model. */
export interface TestClassifierContext {
    state: { session: string };
    questions: Questions;
}

export type RequestOptions = ModelsClassifierOptions & { signal: AbortSignal };
export type Classify = (model: DecisionModel, context: TestClassifierContext, options: RequestOptions) => ClassifierResult | Promise<ClassifierResult>;
export type Reply = string | Partial<AssistantMessage>;
export type Summarize = (options: SimpleStreamOptions) => Reply | Promise<Reply>;

export interface RecordedRequest extends DecisionRequest {
    model: DecisionModel;
    options: RequestOptions;
}

export interface RecordedSummary {
    model: ChatModel;
    context: Context;
    options: SimpleStreamOptions;
}

export type TestRegistry = ModelRegistry & { requests: RecordedRequest[]; summaries: RecordedSummary[] };

export interface RegistryOptions {
    decide?: Decide;
    classify?: Classify;
    summarize?: Summarize;
    model?: DecisionModel;
    configured?: boolean;
    models?: ChatModel[];
}

export interface Notice {
    message: string;
    type?: "info" | "warning" | "error";
}

export interface FakeContext extends ExtensionContext {
    notices: Notice[];
    tokens: number | null;
}

export interface ContextOptions {
    registry?: ModelRegistry;
    model?: ChatModel;
    tokens?: number | null;
    usageWindow?: number;
    hasUI?: boolean;
    signal?: AbortSignal;
}

/** An event that can lack fields which the extension does not read. */
export type HostEvent = ExtensionEvent | { type: ExtensionEvent["type"]; [field: string]: unknown };
type Handler = (event: unknown, ctx: ExtensionContext) => unknown;
export type TurnEndOverrides = Partial<TurnEndEvent> & { drafts?: SessionBoundaryDraft[] };

export interface TurnEndRun {
    drafts: SessionBoundaryDraft[];
    results: (TurnEndEventResult | undefined)[];
    continue: boolean;
}

export interface FakeHost {
    settings: TestSettings;
    tools: Map<string, ToolDefinition>;
    usages: UsageRecord[];
    pi: ExtensionAPI;
    load(factory: ExtensionFactory): FakeHost;
    emit(event: HostEvent, ctx: ExtensionContext): Promise<SessionBeforeCompactResult | undefined>;
    turnEnd(session: TestSession, ctx: ExtensionContext, overrides?: TurnEndOverrides): Promise<TurnEndRun>;
}

export interface StalledRequest {
    signal: AbortSignal;
    reject: (reason: Error) => void;
}

export interface PartialBatch {
    registry: TestRegistry;
    reason: string;
    checkCancellation(): Promise<void>;
}

export const DECISION_MODEL: string = "fixture/decider";
export const STATUS_EVENT: string = "pi-decision-compaction:status";
/** A valid 1x1 PNG. */
export const PNG: string = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
export const image: ImageContent = { type: "image", data: PNG, mimeType: "image/png" };
const NO_COST: Usage["cost"] = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 };

export function usageOf({ input = 0, output = 0, cacheRead = 0, cacheWrite = 0, cost = 0 }: Partial<Omit<Usage, "cost">> & { cost?: number } = {}): Usage {
    return { input, output, cacheRead, cacheWrite, totalTokens: input + output + cacheRead + cacheWrite, cost: { ...NO_COST, total: cost } };
}

const originalAgentDir: string | undefined = process.env.PI_CODING_AGENT_DIR;

/** Points Pi's agent directory at a temporary directory for one test. */
export function workspace(t: TestContext): Workspace {
    const dir: string = mkdtempSync(join(tmpdir(), "pi-decision-compaction-test-"));
    const agentDir: string = join(dir, "agent");
    mkdirSync(agentDir);
    process.env.PI_CODING_AGENT_DIR = agentDir;
    t.after((): void => {
        if (originalAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
        else process.env.PI_CODING_AGENT_DIR = originalAgentDir;
        rmSync(dir, { recursive: true, force: true });
    });
    return { dir, agentDir, archiveDir: join(agentDir, "decision-compaction") };
}

/** Lines of exactly 100 characters including the line end, so 20 lines are one 2,000-character piece. The last line has no line end. */
export function lines(count: number, tag: string, from: number = 1): string {
    return Array.from({ length: count }, (_: unknown, index: number): string => `${String(from + index).padStart(3, "0")} ${tag} `.padEnd(99, "x")).join("\n");
}

/** A real Pi session with short helpers that append entries and return their IDs. */
export function createSession(t: TestContext, { persisted = true }: SessionOptions = {}): TestSession {
    const paths: Workspace = workspace(t);
    const manager: SessionManager = persisted ? SessionManager.create(paths.dir, join(paths.dir, "sessions")) : SessionManager.inMemory(paths.dir);
    let calls: number = 0;
    const session: TestSession = {
        ...paths,
        manager,
        archiveFile: join(paths.archiveDir, `${manager.getSessionId()}.txt`),
        /** A system message of `chars` characters, without tools. */
        system: (chars: number, extra: Partial<SystemMessage> = {}): string => manager.appendMessage({ role: "system", content: "s".repeat(chars), timestamp: Date.now(), ...extra }),
        user: (content: UserMessage["content"]): string => manager.appendMessage({ role: "user", content, timestamp: Date.now() }),
        assistant: (content: string | AssistantMessage["content"], extra: Partial<AssistantMessage> = {}): string => manager.appendMessage({
            role: "assistant", content: typeof content === "string" ? [{ type: "text", text: content }] : content,
            api: "fixture", provider: "fixture", model: "chat", usage: usageOf(), stopReason: "stop", timestamp: Date.now(), ...extra,
        }),
        result: (callId: string, name: string, content: string | ToolResultMessage["content"], extra: Partial<ToolResultMessage> = {}): string => manager.appendMessage({
            role: "toolResult", toolCallId: callId, toolName: name, isError: false, timestamp: Date.now(),
            content: typeof content === "string" ? [{ type: "text", text: content }] : content, ...extra,
        }),
        /** Appends one assistant tool call and its result. */
        tool(name: string, args: ToolCall["arguments"], output: string | ToolResultMessage["content"], { text, ...extra }: ToolExtra = {}): ToolIds {
            const callId: string = `call-${++calls}`;
            const content: AssistantMessage["content"] = [...(text === undefined ? [] : [{ type: "text" as const, text }]), { type: "toolCall", id: callId, name, arguments: args }];
            const assistant: string = session.assistant(content, { stopReason: "toolUse" });
            return { assistant, callId, call: `${assistant}.c1`, result: session.result(callId, name, output, extra) };
        },
        bash: (command: string, output: string, extra: Partial<BashMessage> = {}): string => manager.appendMessage({
            role: "bashExecution", command, output, exitCode: 0, cancelled: false, truncated: false, timestamp: Date.now(), ...extra,
        }),
        custom: (customType: string, content: string): string => manager.appendCustomMessageEntry(customType, content, false),
        edit: (targetId: string, content: ContextEditableContent | null): string => manager.appendContextEdit(targetId, content === null ? null : { content }),
        entry: (id: string): SessionEntry | undefined => manager.getEntry(id),
        entries: (): SessionEntry[] => manager.getEntries(),
        branch: (): SessionEntry[] => manager.getBranch(),
    };
    return session;
}

export function chatModel(overrides: Partial<ChatModel> = {}): ChatModel {
    return { type: "chat", id: "chat", name: "Chat", provider: "fixture", api: "fixture", baseUrl: "http://127.0.0.1", input: ["text"], reasoning: false, cost: NO_COST, contextWindow: 1_000_000, maxTokens: 64_000, ...overrides };
}

export function decisionModel(overrides: Partial<DecisionModel> = {}): DecisionModel {
    return { type: "classifier", id: DECISION_MODEL, name: "Decider", provider: "openrouter", api: "typesafe-system-one", baseUrl: "http://127.0.0.1", input: ["text"], cost: NO_COST, contextWindow: 262_144, ...overrides };
}

/** The size limit from the plan: the serialized body plus answer room within 90% of the window, at 3 characters per token. */
export function assertWithinLimits(requests: DecisionRequest[], window: number, modelId: string = DECISION_MODEL): void {
    for (const { state, questions } of requests) {
        const body: number = JSON.stringify({ model: modelId, state: { session: state }, questions }).length;
        const answerRoom: number = Object.values(questions).reduce((sum: number, { criteria }: ClassifierChoiceQuestion): number => sum + (32 + 16 * Object.keys(criteria).length) * 3, 0);
        assert.ok(body + answerRoom <= Math.floor(window * 0.9) * 3, `${body} + ${answerRoom} characters`);
        const count: number = Object.keys(questions).length;
        assert.ok(count >= 1 && count <= 256, `${count} questions`);
    }
}

/** A valid classifier answer. Labels that `scores` leaves out get probability 0. */
export function answer(question: ClassifierChoiceQuestion, scores: LabelScores): ClassifierChoiceAnswer {
    const probabilities: LabelScores = Object.fromEntries(Object.keys(question.criteria).map((label: string): [string, number] => [label, scores[label] ?? 0]));
    const choice: string = Object.keys(probabilities).reduce((best: string, label: string): string => (probabilities[label] > probabilities[best] ? label : best));
    return { type: "choice", choice, probabilities, confidence: probabilities[choice] };
}

export function answers(questions: Questions, decide: Decide): Record<string, ClassifierAnswer> {
    return Object.fromEntries(Object.entries(questions).map(([id, question]: [string, ClassifierChoiceQuestion]): [string, ClassifierAnswer] => [id, answer(question, decide(question, id))]));
}

/** The part, message, output or call ID that a scoring question names. */
export function unitOf({ instructions }: ClassifierChoiceQuestion): string {
    const match: RegExpExecArray | null = /\bpart (\S+) of /.exec(instructions) ?? /\b(?:input of tool call|tool output|assistant's message|extension message|left branch) ([^\s:]+)/.exec(instructions);
    assert.ok(match, `the question names a unit: ${instructions}`);
    return match[1];
}

/** Scores units by ID. The map may be filled after the session is built. Other units are not needed. */
export function byUnit(scores: Scores = {}, fallback: LabelScores = { dead: 1 }): Decide {
    return (question: ClassifierChoiceQuestion): LabelScores => scores[unitOf(question)] ?? fallback;
}

export function resultOf(model: DecisionModel, given: Record<string, ClassifierAnswer>, overrides: Partial<ClassifierResult> = {}): ClassifierResult {
    return { api: model.api, provider: model.provider, model: model.id, answers: given, stopReason: "stop", timestamp: Date.now(), ...overrides };
}

/**
 * A model registry with a fake decision model and a fake chat model.
 * `decide` scores one question. `classify` replaces the whole response. `summarize` returns the chat model's text or message.
 */
export function createRegistry(
    { decide = byUnit(), classify, summarize = (): Reply => "PI SUMMARY", model = decisionModel(), configured = true, models = [] }: RegistryOptions = {},
): TestRegistry {
    const requests: RecordedRequest[] = [];
    const summaries: RecordedSummary[] = [];
    // Only what the extension uses.
    const registry: Pick<TestRegistry, "requests" | "summaries"> & Record<"find" | "findOfType" | "getProviderAuthStatus" | "classify" | "streamSimple", unknown> = {
        requests,
        summaries,
        find: (provider: string, id: string): ChatModel | undefined => models.find((candidate: ChatModel): boolean => candidate.provider === provider && candidate.id === id),
        findOfType: (type: string, provider: string, id: string): DecisionModel | undefined => (type === "classifier" && provider === "openrouter" && model?.id === id ? model : undefined),
        getProviderAuthStatus: (provider: string): { configured: boolean } => ({ configured: provider === "openrouter" && configured }),
        async classify(used: DecisionModel, context: TestClassifierContext, options: RequestOptions): Promise<ClassifierResult> {
            registry.requests.push({ model: used, state: context.state.session, questions: context.questions, options });
            return classify ? classify(used, context, options) : resultOf(used, answers(context.questions, decide));
        },
        streamSimple(used: ChatModel, context: Context, options: SimpleStreamOptions): { result(): Promise<AssistantMessage> } {
            registry.summaries.push({ model: used, context, options });
            return {
                async result(): Promise<AssistantMessage> {
                    const reply: Reply = await summarize(options);
                    return {
                        role: "assistant", api: used.api, provider: used.provider, model: used.id, usage: usageOf({ input: 7, output: 3, cost: 0.5 }), stopReason: "stop", timestamp: Date.now(),
                        content: typeof reply === "string" ? [{ type: "text", text: reply }] : [], ...(typeof reply === "string" ? {} : reply),
                    };
                },
            };
        },
    };
    return registry as unknown as TestRegistry;
}

export function createContext(
    session: TestSession, { registry = createRegistry(), model = chatModel(), tokens = 0, usageWindow, hasUI = true, signal = new AbortController().signal }: ContextOptions = {},
): FakeContext {
    const notices: Notice[] = [];
    // Only what the extension uses.
    const context: Pick<FakeContext, "notices" | "hasUI" | "model" | "signal" | "tokens" | "cwd" | "sessionManager" | "modelRegistry" | "getContextUsage"> & { ui: Pick<FakeContext["ui"], "notify"> } = {
        notices, hasUI, model, signal, tokens, cwd: session.dir,
        sessionManager: session.manager,
        modelRegistry: registry,
        ui: { notify: (message: string, type?: Notice["type"]): void => { notices.push({ message, type }); } },
        getContextUsage(this: FakeContext): ContextUsage | undefined {
            const contextWindow: number | undefined = usageWindow ?? this.model?.contextWindow;
            return contextWindow !== undefined && contextWindow > 0 ? { tokens: this.tokens, contextWindow, percent: null } : undefined;
        },
    };
    return context as FakeContext;
}

/** A stand-in for Pi's extension host that runs handlers in load order. */
export function createHost(settings: TestSettings = {}): FakeHost {
    const handlers: Map<string, Handler[]> = new Map();
    const host: FakeHost = {
        settings: { decisionModel: DECISION_MODEL, ...settings },
        tools: new Map(),
        /** Records given to `pi.appendUsage()`. */
        usages: [],
        load(factory: ExtensionFactory): FakeHost {
            factory(host.pi);
            return host;
        },
        async emit(event: HostEvent, ctx: ExtensionContext): Promise<SessionBeforeCompactResult | undefined> {
            let result: SessionBeforeCompactResult | undefined;
            for (const handler of handlers.get(event.type) ?? []) result = ((await handler(event, ctx)) as SessionBeforeCompactResult | undefined) ?? result;
            return result;
        },
        /** Runs `turn_end` like Pi: each handler sees the drafts of the earlier ones. */
        async turnEnd(session: TestSession, ctx: ExtensionContext, { drafts = [], ...overrides }: TurnEndOverrides = {}): Promise<TurnEndRun> {
            const results: (TurnEndEventResult | undefined)[] = [];
            let shouldContinue: boolean = overrides.continue ?? false;
            for (const handler of handlers.get("turn_end") ?? []) {
                const result: TurnEndEventResult | undefined = (await handler({ ...turnEndEvent(session, drafts), ...overrides, continue: shouldContinue }, ctx)) as TurnEndEventResult | undefined;
                results.push(result);
                drafts = result?.entries ?? drafts;
                shouldContinue = result?.continue ?? shouldContinue;
            }
            return { drafts, results, continue: shouldContinue };
        },
        // Only what the extension uses.
        pi: {
            events: createEventBus(),
            on: (name: string, handler: Handler): void => { handlers.set(name, [...(handlers.get(name) ?? []), handler]); },
            registerTool: (tool: ToolDefinition): void => { host.tools.set(tool.name, tool); },
            appendUsage: (record: UsageRecord): void => { host.usages.push(record); },
            getSettings: (): TestSettings => host.settings,
            getThinkingLevel: (): ReturnType<ExtensionAPI["getThinkingLevel"]> => "off",
        } as unknown as ExtensionAPI,
    };
    return host;
}

/** A compaction of this extension with the details that it saves. */
export interface OwnCompaction extends CompactionEntryDraft {
    firstKeptEntryId: string;
    details: FileLists & { decisionCompaction: SavedDetails };
}

/** Narrows what the extension returned to its compaction. */
export function compactionOf(draft: SessionBoundaryDraft | CompactionResult | undefined): OwnCompaction {
    assert.ok(draft && "summary" in draft, "the extension returned a compaction");
    return draft as OwnCompaction;
}

export function applyDrafts(manager: SessionManager, drafts: SessionBoundaryDraft[]): void {
    for (const draft of drafts) {
        if (draft.type === "custom_message") manager.appendCustomMessageEntry(draft.customType, draft.content, draft.display, draft.details);
        else if (draft.type === "context_edit") manager.appendContextEdit(draft.targetId, draft.replacement);
        else if (draft.type === "compaction") manager.appendCompaction(draft.summary, draft.firstKeptEntryId, 1, draft.details, true, draft.usage);
        else manager.appendCustomEntry(draft.customType, draft.data);
    }
}

/** The projection Pi shows to `turn_end` handlers: the active branch plus earlier drafts. */
export function preview(session: TestSession, drafts: SessionBoundaryDraft[]): SessionProjection {
    const header: SessionHeader | null = session.manager.getHeader();
    assert.ok(header);
    const manager: SessionManager = SessionManager.inMemory(session.dir, undefined, [header, ...session.branch()]);
    applyDrafts(manager, drafts);
    return manager.buildSessionProjection();
}

type ToolResultEntry = SessionMessageEntry & { message: ToolResultMessage };

/** The event for the last assistant message of the session and its tool results. */
export function turnEndEvent(session: TestSession, drafts: SessionBoundaryDraft[]): TurnEndEvent {
    const branch: SessionEntry[] = session.branch();
    const last: number = branch.findLastIndex((entry: SessionEntry): boolean => entry.type === "message" && entry.message.role === "assistant");
    const response: SessionEntry | undefined = branch[last];
    assert.ok(response?.type === "message");
    const results: ToolResultEntry[] = branch.slice(last + 1).filter((entry: SessionEntry): entry is ToolResultEntry => entry.type === "message" && entry.message.role === "toolResult");
    const { entries, messages }: SessionProjection = preview(session, drafts);
    return {
        type: "turn_end", turnIndex: 0, outcome: "completed", continue: false, entries: drafts,
        message: response.message, messageEntryId: response.id,
        toolResults: results.map((entry: ToolResultEntry): ToolResultMessage => entry.message), toolResultEntryIds: results.map((entry: ToolResultEntry): string => entry.id),
        context: { contextEntries: entries, contextMessages: messages, llmMessages: [], pendingMessages: [], canContinue: true },
    };
}

/** Characters a message counts toward the kept-size limit, written from the spec. */
export function spaceOf(message: AgentMessage): number {
    if (message.role === "system" || (message.role === "bashExecution" && message.excludeFromContext)) return 0;
    if (message.role === "bashExecution") {
        const parts: string[] = message.output ? [message.output] : [];
        if (message.cancelled) parts.push("(command cancelled)");
        else if (typeof message.exitCode === "number" && message.exitCode !== 0) parts.push(`Command exited with code ${message.exitCode}`);
        if (message.truncated) {
            if (message.fullOutputPath) parts.push(`[Output truncated. Full output: ${message.fullOutputPath}]`);
            else if (message.fullOutputError) parts.push(`[Output truncated. Could not save the full output: ${message.fullOutputError}]`);
            else parts.push("[Output truncated]");
        }
        return 12 + JSON.stringify({ command: message.command }).length + parts.join("\n").length;
    }
    if (message.role === "branchSummary") return 12 + message.summary.length;
    assert.ok(message.role !== "compactionSummary");
    if (typeof message.content === "string") return 12 + message.content.length;
    const blocks: (TextContent | ThinkingContent | ToolCall | ImageContent)[] = message.content;
    return blocks.reduce((sum: number, block: TextContent | ThinkingContent | ToolCall | ImageContent): number => sum + (
        block.type === "text" ? block.text.length
        : block.type === "thinking" ? block.thinking.length
        : block.type === "image" ? 4_500
        : block.name.length + JSON.stringify(block.arguments).length), 12);
}

/** Messages that stay after a compaction that starts keeping at `firstKeptEntryId`, with drafts applied. */
export function newestMessages(session: TestSession, firstKeptEntryId: string, drafts: SessionBoundaryDraft[] = []): AgentMessage[] {
    const { entries }: SessionProjection = preview(session, drafts);
    const start: number = entries.findIndex((entry: ProjectedSessionEntry): boolean => entry.sourceEntry.id === firstKeptEntryId);
    assert.notEqual(start, -1, "the first kept entry is on the active branch");
    return entries.slice(start).flatMap((entry: ProjectedSessionEntry): AgentMessage[] => entry.messages).filter((message: AgentMessage): boolean => message.role !== "compactionSummary");
}

export function newestSize(session: TestSession, firstKeptEntryId: string, drafts?: SessionBoundaryDraft[]): number {
    return newestMessages(session, firstKeptEntryId, drafts).reduce((sum: number, message: AgentMessage): number => sum + spaceOf(message), 0);
}

/** 1-based number of the only archive line that contains `text`. */
export function lineOf(archiveText: string, text: string): number {
    const found: number[] = archiveText.split("\n").flatMap((line: string, index: number): number[] => (line.includes(text) ? [index + 1] : []));
    assert.equal(found.length, 1, `one archive line contains ${JSON.stringify(text)}`);
    return found[0];
}

/** Six large outputs and a small last turn. With a 15,000-token trigger, all scores at 0 leave a result that fits. */
export function longSession(t: TestContext, options?: SessionOptions): LongSession {
    const session: TestSession = createSession(t, options);
    session.user("Fix the login bug.");
    const tools: ToolIds[] = Array.from({ length: 6 }, (_: unknown, index: number): ToolIds => session.tool("read", { path: `src/file${index}.ts` }, lines(60, `OUTPUT${index}`), { text: `Reading file ${index}.` }));
    const last: ToolIds = session.tool("bash", { command: "npm test" }, "all tests pass", { text: "Running the tests." });
    return Object.assign(session, { tools, last });
}

export const SMALL_TRIGGER: { decisionCompaction: { triggerTokens: number } } = { decisionCompaction: { triggerTokens: 15_000 } };

/** Lets pending promise callbacks run without using `setTimeout`. */
export async function settle(): Promise<void> {
    for (let round: number = 0; round < 5; round++) await new Promise<void>((resolve: () => void): void => { setImmediate(resolve); });
}

/** Bound checks that must settle without waiting for a stalled classifier. */
export async function promptly<T>(pending: Promise<T>): Promise<T> {
    let timer: NodeJS.Timeout | undefined;
    const timeout: Promise<never> = new Promise((_: unknown, reject: (reason: Error) => void): void => {
        timer = setTimeout((): void => reject(new Error("still waiting for a stalled request")), 3_000);
    });
    try {
        return await Promise.race([pending, timeout]);
    } finally {
        clearTimeout(timer);
    }
}

/** Complete some work, then fail one request while its siblings ignore cancellation. */
export function partialBatch(t: TestContext, scores: LabelScores): PartialBatch {
    const reason: string = "one request of the batch failed";
    const stalled: StalledRequest[] = [];
    let successes: number = 0;
    const registry: TestRegistry = createRegistry({
        async classify(model: DecisionModel, { questions }: TestClassifierContext, { signal }: RequestOptions): Promise<ClassifierResult> {
            const index: number = registry.requests.length;
            // Allow a scheduler working in pairs to finish its first pair before stalling a sibling.
            if (index === 2) await settle();
            if (index === 1 || (index === 2 && registry.requests.length === 2)) {
                successes++;
                return resultOf(model, answers(questions, (): LabelScores => scores));
            }
            if (index === successes + 2) {
                await settle();
                return resultOf(model, {}, { stopReason: "error", errorMessage: reason });
            }
            return new Promise((_: unknown, reject: StalledRequest["reject"]): void => { stalled.push({ signal, reject }); });
        },
    });
    const release: () => void = (): void => {
        for (const { reject } of stalled.splice(0)) reject(new Error("late failure"));
    };
    t.after(release);
    return {
        registry,
        reason,
        async checkCancellation(): Promise<void> {
            const count: number = registry.requests.length;
            assert.ok(stalled.length > 0);
            assert.ok(stalled.every(({ signal }: StalledRequest): boolean => signal.aborted));
            assert.ok(count <= 8 + successes, "only successful workers may take more work before the failure");
            release();
            await settle();
            assert.equal(registry.requests.length, count);
        },
    };
}

export async function captureStderr(run: () => unknown): Promise<string> {
    const { write }: NodeJS.WriteStream = process.stderr;
    let output: string = "";
    process.stderr.write = (chunk: string | Uint8Array): boolean => {
        output += chunk;
        return true;
    };
    try {
        await run();
    } finally {
        process.stderr.write = write;
    }
    return output;
}

export function hasArchive(session: TestSession): boolean {
    return existsSync(session.archiveDir);
}

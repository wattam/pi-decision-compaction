import assert from "node:assert/strict";
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import test, { type TestContext } from "node:test";
import {
    fauxAssistantMessage, fauxProvider, fauxToolCall, type AnyModel, type AssistantMessage, type ClassifierResult, type FauxProviderHandle, type FauxResponseStep, type Message, type ModelType, type StopReason,
    type TextContent, type TranscriptContext, type Usage,
} from "@earendil-works/pi-ai";
import {
    createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager, type AgentSession, type AgentSessionEvent, type AgentToolResult, type CompactionEntry, type CompactionResult, type ContextEditableContent,
    type ContextEditEntry, type CreateAgentSessionResult, type ExtensionAPI, type ExtensionError, type ExtensionFactory, type ExtensionUIContext, type SessionCompactEvent, type SessionCompactFailedEvent, type SessionEntry,
    type ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import type { DecisionModel } from "../config.ts";
import { ownDetails } from "../decision-compaction.ts";
import extension from "../index.ts";
import { answers, DECISION_MODEL, decisionModel, lines, resultOf, usageOf, workspace, type Decide, type LabelScores, type Notice, type TestClassifierContext, type TestSettings, type Workspace } from "./helpers.ts";

const TRIGGER: number = 20_000;
const OUTPUTS: Record<string, string> = { large: lines(600, "LARGE"), small: lines(200, "SMALL") };
const OUTPUT_TOKENS: number = 1_000;

type CompactionEvent = SessionCompactEvent | SessionCompactFailedEvent;

interface PiOptions {
    decide?: Decide;
    failure?: string;
    usage?: Usage;
    hold?: () => Promise<void> | void;
    reserveTokens?: number;
    enabled?: boolean;
    keepShare?: number;
    manager?: (dir: string) => SessionManager;
    /** Whether a decision model is set. */
    usable?: boolean;
}

interface RunningPi {
    session: AgentSession;
    notices: Notice[];
    chat: string[];
    events: CompactionEvent[];
    scoring: string[];
    requests: string[];
    sessionManager: SessionManager;
    fauxState: FauxProviderHandle["state"];
    readonly compactions: CompactionEntry[];
    prompt(text: string, ...responses: AssistantMessage[]): Promise<string[]>;
    respond(...responses: FauxResponseStep[]): void;
}

/** A real Pi session with the extension, a scripted chat model and a fake decision model. Nothing uses the network. */
async function startPi(
    t: TestContext, { decide = (): LabelScores => ({ dead: 1 }), failure, usage, hold, reserveTokens = 1_000, enabled = true, keepShare = 0.6, manager, usable = true }: PiOptions = {},
): Promise<RunningPi> {
    const { dir, agentDir }: Workspace = workspace(t);
    const cwd: string = join(dir, "project");
    mkdirSync(cwd);
    const settings: TestSettings = {
        decisionModel: usable ? DECISION_MODEL : undefined, decisionCompaction: { triggerTokens: TRIGGER, keepShare },
        compaction: { enabled, reserveTokens, keepRecentTokens: 1_000 }, retry: { enabled: false },
    };
    const settingsManager: SettingsManager = SettingsManager.inMemory(settings);
    const events: CompactionEvent[] = [];
    const observe: ExtensionFactory = (pi: ExtensionAPI): void => {
        pi.on("session_compact", (event: SessionCompactEvent): void => { events.push(event); });
        pi.on("session_compact_failed", (event: SessionCompactFailedEvent): void => { events.push(event); });
    };
    const resourceLoader: DefaultResourceLoader = new DefaultResourceLoader({
        cwd, agentDir, settingsManager, extensionFactories: [extension, observe], noSkills: true, noThemes: true, noPromptTemplates: true, noContextFiles: true,
    });
    await resourceLoader.reload();
    const runtime: ModelRuntime = await ModelRuntime.create({ authPath: join(agentDir, "auth.json"), modelsPath: null, allowModelNetwork: false, refreshOnCreate: false });
    const faux: FauxProviderHandle = fauxProvider({ provider: "fixture", models: [{ id: "chat", contextWindow: 100_000, maxTokens: OUTPUT_TOKENS }] });
    runtime.registerNativeProvider(faux.provider);
    const decider: DecisionModel = decisionModel();
    const scoring: string[] = [];
    const { getModelOfType, getProviderAuthStatus }: ModelRuntime = runtime;
    Object.assign(runtime, {
        getModelOfType: (type: ModelType, provider: string, id: string): AnyModel | undefined => (type === "classifier" && id === DECISION_MODEL ? decider : getModelOfType.call(runtime, type, provider, id)),
        getProviderAuthStatus: (provider: string): ReturnType<ModelRuntime["getProviderAuthStatus"]> => (provider === "openrouter" ? { configured: true } : getProviderAuthStatus.call(runtime, provider)),
        async classify(model: DecisionModel, context: TestClassifierContext): Promise<ClassifierResult> {
            scoring.push(context.state.session);
            await hold?.();
            return failure ? resultOf(model, {}, { stopReason: "error", errorMessage: failure, usage }) : resultOf(model, answers(context.questions, decide), { usage });
        },
    });
    const sessionManager: SessionManager = manager?.(dir) ?? SessionManager.create(cwd, join(dir, "sessions"));
    const { session, extensionsResult }: CreateAgentSessionResult = await createAgentSession({
        cwd, agentDir, settingsManager, resourceLoader, sessionManager, modelRuntime: runtime, model: faux.getModel("chat"), noTools: "builtin",
        customTools: [{
            name: "fixture", label: "fixture", description: "Return a fixture output.",
            parameters: { type: "object", properties: { output: { type: "string" } }, required: ["output"] } as unknown as ToolDefinition["parameters"],
            execute: async (_id: string, { output }: { output: string }): Promise<AgentToolResult<object>> => ({ content: [{ type: "text", text: OUTPUTS[output] }], details: {} }),
        }],
    });
    assert.deepEqual(extensionsResult.errors, []);
    const notices: Notice[] = [];
    const errors: ExtensionError[] = [];
    const chat: string[] = [];
    session.subscribe((event: AgentSessionEvent): void => {
        const redraws: boolean | CompactionResult | undefined = event.type === "compaction_end" ? event.result : event.type === "entry_appended" && event.entry.type === "compaction";
        if (redraws) chat.push("redraw");
    });
    await session.bindExtensions({
        mode: "tui",
        uiContext: {
            notify(message: string, type?: Notice["type"]): void {
                notices.push({ message, type });
                chat.push("notice");
            },
        } as ExtensionUIContext,
        onError: (error: ExtensionError): void => { errors.push(error); },
    });
    t.after(async (): Promise<void> => {
        await session.abort();
        session.dispose();
    });
    const requests: string[] = [];
    return {
        session, notices,
        /** Redraws of the chat by Pi's interactive mode, which remove earlier notices, and the notices, in order. */
        chat,
        events, scoring, requests, sessionManager, fauxState: faux.state,
        get compactions(): CompactionEntry[] { return sessionManager.getBranch().filter((entry: SessionEntry): entry is CompactionEntry => entry.type === "compaction"); },
        /** Sends one prompt. Each response answers one chat-model request in order, including Pi's summary requests. */
        async prompt(text: string, ...responses: AssistantMessage[]): Promise<string[]> {
            const first: number = requests.length;
            faux.setResponses(responses.map((response: AssistantMessage): FauxResponseStep => (context: TranscriptContext): AssistantMessage => {
                requests.push(JSON.stringify(context.messages));
                return response;
            }));
            await session.prompt(text);
            await session.waitForIdle();
            assert.deepEqual(errors, []);
            assert.equal(requests.length - first, responses.length, "each scripted response answered one request");
            return requests.slice(first);
        },
        respond: (...responses: FauxResponseStep[]): void => faux.setResponses(responses),
    };
}

async function waitFor(condition: () => boolean): Promise<void> {
    const deadline: number = Date.now() + 3_000;
    while (!condition()) {
        assert.ok(Date.now() < deadline, "the condition holds in time");
        await new Promise((resolve: (value: unknown) => void): NodeJS.Timeout => setTimeout(resolve, 10));
    }
}

let calls: number = 0;
const call: (output: string) => AssistantMessage = (output: string): AssistantMessage => fauxAssistantMessage(fauxToolCall("fixture", { output }, { id: `call-${++calls}` }), { stopReason: "toolUse" });
const reply: (text: string) => AssistantMessage = (text: string): AssistantMessage => fauxAssistantMessage(text);
const kindOf: (entry: CompactionEntry) => string | undefined = (entry: CompactionEntry): string | undefined => ownDetails(entry)?.kind;

/** The texts of each user message of a recorded request that has content blocks. */
function userTexts(request: string): string[][] {
    return (JSON.parse(request) as Message[]).flatMap((message: Message): string[][] => (message.role === "user" && Array.isArray(message.content)
        ? [message.content.filter((block: Extract<Message, { role: "user" }>["content"][number]): block is TextContent => typeof block === "object" && block.type === "text").map(({ text }: TextContent): string => text)]
        : []));
}

/** Checks that a request has `text` as a whole user message. */
function assertSent(request: string, text: string): void {
    assert.ok(userTexts(request).some((texts: string[]): boolean => texts.length === 1 && texts[0] === text), "the text is one user message");
}

/** Checks that a request has the text of a compaction as a whole user message and nothing in Pi's wrapper. */
function assertUnwrapped(request: string, { summary }: CompactionEntry): void {
    assertSent(request, summary);
    assert.ok(!userTexts(request).flat().some((text: string): boolean => text.includes("<summary>")));
}

const wrapped: (summary: string) => string = (summary: string): string => `The conversation history before this point was compacted into the following summary:\n\n<summary>\n${summary}\n</summary>`;

test("compaction in the middle of a task keeps the task running on the trimmed session", async (t: TestContext): Promise<void> => {
    const pi: RunningPi = await startPi(t);
    const requests: string[] = await pi.prompt("Find the bug.", call("large"), call("small"), reply("Fixed."));
    assert.equal(pi.compactions.length, 1);
    assert.equal(kindOf(pi.compactions[0]), "decision");
    assert.ok(requests[1].includes("300 LARGE"));
    assert.ok(!requests[2].includes("300 LARGE"));
    for (const text of ["compacted into the following transcript.", "[user] Find the bug.", "1 tool call omitted (fixture)", "200 SMALL"]) assert.ok(requests[2].includes(text), text);
    assert.equal(pi.session.getLastAssistantText(), "Fixed.");
    assert.deepEqual(pi.notices, []);
});

test("the model gets exactly the saved text, also after a resume without a decision model", async (t: TestContext): Promise<void> => {
    const pi: RunningPi = await startPi(t);
    const requests: string[] = await pi.prompt("Find the bug.", call("large"), call("small"), reply("Fixed."));
    assertUnwrapped(requests[2], pi.compactions[0]);
    const file: string | undefined = pi.sessionManager.getSessionFile();
    assert.ok(file);
    const later: RunningPi = await startPi(t, { usable: false, manager: (): SessionManager => SessionManager.open(file) });
    const [request]: string[] = await later.prompt("Go on.", reply("Done."));
    assertUnwrapped(request, pi.compactions[0]);
});

test("a compaction saved before the change keeps Pi's wrapper until the next decision compaction", async (t: TestContext): Promise<void> => {
    const old: string = "What follows is not a summary.\n\n<session>\n[user] Old.\n</session>";
    const manager: (dir: string) => SessionManager = (dir: string): SessionManager => {
        const saved: SessionManager = SessionManager.create(join(dir, "project"), join(dir, "sessions"));
        const user: (content: string) => string = (content: string): string => saved.appendMessage({ role: "user", content, timestamp: Date.now() });
        const assistant: (text: string, input: number) => string = (text: string, input: number): string => saved.appendMessage({
            role: "assistant", content: [{ type: "text", text }], api: "faux", provider: "fixture", model: "chat", usage: usageOf({ input }), stopReason: "stop", timestamp: Date.now(),
        });
        user("Old.");
        assistant("Earlier answer.", 0);
        const kept: string = user("Kept.");
        assistant("Ready.", 100);
        saved.appendCompaction(old, kept, 100, { readFiles: [], modifiedFiles: [], decisionCompaction: { version: 1, kind: "decision", archive: "/archive" } }, true);
        return saved;
    };
    const pi: RunningPi = await startPi(t, { manager });
    const [request]: string[] = await pi.prompt("Continue.", reply("Done."));
    assertSent(request, wrapped(old));
    const requests: string[] = await pi.prompt("Find the bug.", call("large"), call("small"), reply("Fixed."));
    assert.equal(pi.compactions.length, 2);
    assert.equal(kindOf(pi.compactions[1]), "decision");
    assertUnwrapped(requests[2], pi.compactions[1]);
});

test("a failed scoring request does not stop the task either", async (t: TestContext): Promise<void> => {
    const pi: RunningPi = await startPi(t, { failure: "HTTP 429" });
    const requests: string[] = await pi.prompt("Find the bug.", call("large"), call("small"), reply("PI SUMMARY"), reply("Fixed."));
    assert.equal(pi.scoring.length, 2);
    assert.equal(kindOf(pi.compactions[0]), "pi");
    assert.ok(requests[3].includes("PI SUMMARY") && !requests[3].includes("300 LARGE"));
    assert.ok(pi.compactions[0].summary.includes("PI SUMMARY"));
    assertSent(requests[3], wrapped(pi.compactions[0].summary));
    assert.equal(pi.session.getLastAssistantText(), "Fixed.");
    assert.deepEqual(pi.chat, ["redraw", "notice"]);
});

test("Pi's session cost counts the decision model after a compaction, a fallback and /compact", async (t: TestContext): Promise<void> => {
    const usage: Usage = usageOf({ input: 100, cost: 0.25 });
    for (const failure of [undefined, "HTTP 429"]) {
        const pi: RunningPi = await startPi(t, { failure, usage });
        const summary: AssistantMessage[] = failure ? [reply("PI SUMMARY")] : [];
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
        await waitFor((): boolean => pi.notices.length === (failure ? 2 : 0));
    }
});

test("the failure warning of the last turn follows the redraw", async (t: TestContext): Promise<void> => {
    const pi: RunningPi = await startPi(t, { failure: "HTTP 429" });
    await pi.prompt("Find the bug.", call("large"), reply("Looking."));
    await pi.prompt("details ".repeat(2_500), reply("Fixed."), reply("PI SUMMARY"));
    assert.deepEqual(pi.chat, ["redraw", "notice"]);
});

test("the failure warning of /compact follows the redraw, or the failure of Pi compaction", async (t: TestContext): Promise<void> => {
    const pi: RunningPi = await startPi(t, { failure: "HTTP 429" });
    await pi.prompt("Find the bug.", call("large"), reply("Fixed."));
    pi.respond(fauxAssistantMessage("", { stopReason: "error", errorMessage: "bad request" }));
    await assert.rejects(pi.session.compact(), /bad request/);
    assert.deepEqual(pi.chat, ["notice"]);
    pi.respond(reply("PI SUMMARY"));
    await pi.session.compact();
    await waitFor((): boolean => pi.notices.length === 2);
    assert.deepEqual(pi.chat, ["notice", "redraw", "notice"]);
});

test("Escape during a turn-end compaction stops the task, and the next completed turn compacts", async (t: TestContext): Promise<void> => {
    let started: () => void = (): void => {};
    const scoringStarted: Promise<void> = new Promise<void>((resolve: () => void): void => { started = resolve; });
    let held: boolean = true;
    const hold: () => Promise<void> | undefined = (): Promise<void> | undefined => {
        if (!held) return undefined;
        held = false;
        started();
        return new Promise<void>((): void => {});
    };
    const pi: RunningPi = await startPi(t, { hold });
    pi.respond(call("large"), call("small"), reply("Fixed."));
    // The longer prompt puts the second turn clearly above the trigger.
    const run: Promise<void> = pi.session.prompt("details ".repeat(500));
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

test("without the enabled setting only /compact runs", async (t: TestContext): Promise<void> => {
    const pi: RunningPi = await startPi(t, { enabled: false });
    await pi.prompt("Find the bug.", call("large"), call("small"), reply("Fixed."));
    assert.equal(pi.compactions.length, 0);
    await pi.session.compact();
    assert.equal(kindOf(pi.compactions[0]), "decision");
});

test("a recoverable length stop is compacted by the extension and retried once by Pi", async (t: TestContext): Promise<void> => {
    const pi: RunningPi = await startPi(t);
    const cut: AssistantMessage = fauxAssistantMessage("PARTIAL", { stopReason: "length" });
    await pi.prompt("Find the bug.", call("large"), reply("Looking."));
    assert.equal(pi.compactions.length, 0);
    // The long prompt puts the length stop above the trigger, where turn_end would compact.
    const [, retried]: string[] = await pi.prompt("details ".repeat(2_500), cut, reply("Fixed."));
    assert.deepEqual(pi.events.map(({ type, reason, willRetry }: CompactionEvent): unknown[] => [type, reason, willRetry]), [["session_compact", "overflow", true]]);
    assert.equal(kindOf(pi.compactions[0]), "decision");
    assert.ok(!retried.includes("PARTIAL") && !retried.includes("300 LARGE"));
    assert.equal(pi.session.getLastAssistantText(), "Fixed.");
});

/** A saved session whose last response reported `tokens` of context. */
function resumed(tokens: number): (dir: string) => SessionManager {
    return (dir: string): SessionManager => {
        const manager: SessionManager = SessionManager.create(join(dir, "project"), join(dir, "sessions"));
        const usage: (totalTokens: number) => Usage = (totalTokens: number): Usage => ({ input: totalTokens, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } });
        const assistant: (content: AssistantMessage["content"], stopReason: StopReason, total: number) => string = (content: AssistantMessage["content"], stopReason: StopReason, total: number): string => manager.appendMessage({
            role: "assistant", content, api: "faux", provider: "fixture", model: "chat", usage: usage(total), stopReason, timestamp: Date.now(),
        });
        manager.appendMessage({ role: "user", content: "Earlier request.", timestamp: Date.now() });
        assistant([{ type: "toolCall", id: "old", name: "fixture", arguments: { output: "large" } }], "toolUse", 100);
        manager.appendMessage({ role: "toolResult", toolCallId: "old", toolName: "fixture", content: [{ type: "text", text: OUTPUTS.large }], isError: false, timestamp: Date.now() });
        assistant([{ type: "text", text: "Earlier answer." }], "stop", tokens);
        return manager;
    };
}

for (const mode of ["decision", "fallback", "cancel"]) {
    test(`an explicit context overflow follows the ${mode} recovery path`, async (t: TestContext): Promise<void> => {
        const pi: RunningPi = await startPi(t, {
            manager: resumed(15_000),
            failure: mode === "fallback" ? "HTTP 429" : undefined,
            hold: mode === "cancel" ? (): void => pi.session.abortCompaction() : undefined,
        });
        const overflow: AssistantMessage = fauxAssistantMessage("FAILED ATTEMPT", { stopReason: "error", errorMessage: "prompt is too long" });
        const responses: AssistantMessage[] = mode === "cancel" ? [] : [...(mode === "fallback" ? [reply("PI SUMMARY")] : []), reply("Fixed.")];
        const requests: string[] = await pi.prompt("Continue.", overflow, ...responses);
        assert.equal(pi.fauxState.callCount, 1 + responses.length, "no additional summary or retry requests");
        const branch: SessionEntry[] = pi.sessionManager.getBranch();
        const attempt: SessionEntry | undefined = branch.find((entry: SessionEntry): boolean => entry.type === "message" && entry.message.role === "assistant" && entry.message.stopReason === "error");
        assert.ok(attempt);
        const edits: ContextEditEntry[] = branch.filter((entry: SessionEntry): entry is ContextEditEntry => entry.type === "context_edit");
        assert.deepEqual(edits.map(({ targetId, replacement }: ContextEditEntry): (string | { content: ContextEditableContent } | null)[] => [targetId, replacement]), [[attempt.id, null]]);
        assert.equal(pi.scoring.length, mode === "cancel" ? 1 : 2);
        assert.ok(!pi.scoring[0].includes("FAILED ATTEMPT"));
        assert.equal(pi.events.length, 1);
        const [event]: CompactionEvent[] = pi.events;
        assert.equal(event.reason, "overflow");
        if (mode === "cancel") {
            assert.ok(event.type === "session_compact_failed");
            assert.equal(event.aborted, true);
            assert.equal(event.willRetry, false);
            assert.equal(pi.compactions.length, 0);
            assert.deepEqual(pi.notices, []);
            const projection: string = JSON.stringify(pi.sessionManager.buildSessionProjection().messages);
            assert.ok(projection.includes("300 LARGE") && projection.includes("Continue.") && !projection.includes("FAILED ATTEMPT"));
            return;
        }
        assert.ok(event.type === "session_compact");
        assert.equal(event.willRetry, true);
        assert.equal(event.fromExtension, mode === "decision");
        assert.equal(pi.compactions.length, 1);
        const retry: string | undefined = requests.at(-1);
        assert.ok(retry);
        assert.ok(!retry.includes("300 LARGE") && !retry.includes("FAILED ATTEMPT") && retry.includes("Continue."));
        if (mode === "decision") {
            assert.equal(kindOf(pi.compactions[0]), "decision");
            assert.ok(retry.includes("compacted into the following transcript."));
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

test("a session resumed above Pi's threshold and the trigger compacts before the prompt is sent", async (t: TestContext): Promise<void> => {
    const pi: RunningPi = await startPi(t, { manager: resumed(40_000), reserveTokens: 70_000 });
    const [request]: string[] = await pi.prompt("Continue.", reply("Done."));
    assert.deepEqual(pi.events.map(({ type, reason }: CompactionEvent): ("session_compact" | "session_compact_failed" | "manual" | "threshold" | "overflow")[] => [type, reason]), [["session_compact", "threshold"]]);
    assert.ok(request.includes("compacted into the following transcript.") && !request.includes("300 LARGE"));
});

for (const tokens of [15_000, 25_000]) {
    test(`before fresh usage, adding ${tokens} tokens ${tokens < TRIGGER ? "skips" : "starts"} pre-request compaction`, async (t: TestContext): Promise<void> => {
        const pi: RunningPi = await startPi(t, {
            reserveTokens: 90_000, usable: false,
            manager(dir: string): SessionManager {
                const manager: SessionManager = resumed(40_000)(dir);
                manager.appendCompaction("Earlier summary.", manager.getLeafId()!, 40_000);
                manager.appendCustomMessageEntry("fixture", lines(tokens / 25, "NEW"), false);
                return manager;
            },
        });
        assert.equal(pi.session.getContextUsage()?.tokens, null);
        pi.respond((): AssistantMessage => reply("New summary."));
        const { agent } = pi.session;
        const message = agent.state.messages.find((item) => item.role === "assistant");
        assert.ok(message);
        const next = await agent.prepareNextTurnWithContext!({ message, toolResults: [], context: agent.state, newMessages: [] });
        if (tokens < TRIGGER) {
            assert.deepEqual(pi.events, []);
        } else {
            assert.equal(pi.events[0]?.type, "session_compact");
            assert.equal(pi.events[0]?.reason, "threshold");
            assert.ok(next?.context?.messages.some((item) => item.role === "compactionSummary" && item.summary === "New summary."));
        }
    });
}

test("a session resumed above the trigger but below Pi's threshold compacts after its first completed turn", async (t: TestContext): Promise<void> => {
    const pi: RunningPi = await startPi(t, { manager: resumed(25_000) });
    const [first, second]: string[] = await pi.prompt("Continue.", call("small"), reply("Done."));
    assert.ok(first.includes("300 LARGE"), "the prompt is sent before any compaction");
    assert.ok(second.includes("compacted into the following transcript.") && !second.includes("300 LARGE"));
    assert.equal(kindOf(pi.compactions[0]), "decision");
});

test("Pi's earlier threshold does not start or cancel compaction below the trigger", async (t: TestContext): Promise<void> => {
    const pi: RunningPi = await startPi(t, { manager: resumed(15_000), reserveTokens: 90_000 });
    await pi.prompt("Continue.", reply("Done."));
    assert.equal(pi.compactions.length, 0);
    assert.deepEqual(pi.events, []);
});

test("/compact runs Pi compaction when nothing would be cut", async (t: TestContext): Promise<void> => {
    const pi: RunningPi = await startPi(t, { decide: (): { needed: number } => ({ needed: 1 }), keepShare: 0.99 });
    await pi.prompt("Look.", call("small"), reply("First."));
    await pi.prompt("Again.", reply("Second."));
    const summaries: string[] = [];
    pi.respond((context: TranscriptContext): AssistantMessage => {
        summaries.push(JSON.stringify(context.messages));
        return reply("PI SUMMARY");
    });
    await pi.session.compact("Keep the AUTH findings.");
    assert.equal(summaries.length, 1);
    assert.ok(summaries[0].includes("Additional focus: Keep the AUTH findings."));
    assert.ok(pi.compactions[0].summary.includes("PI SUMMARY"));
    assert.deepEqual(pi.notices, []);
});

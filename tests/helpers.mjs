import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createEventBus, SessionManager } from "@earendil-works/pi-coding-agent";

export const DECISION_MODEL = "fixture/decider";
export const STATUS_EVENT = "pi-decision-compaction:status";
/** A valid 1x1 PNG. */
export const PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
export const image = { type: "image", data: PNG, mimeType: "image/png" };
const NO_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 };

export function usageOf({ input = 0, output = 0, cacheRead = 0, cacheWrite = 0, cost = 0 } = {}) {
    return { input, output, cacheRead, cacheWrite, totalTokens: input + output + cacheRead + cacheWrite, cost: { ...NO_COST, total: cost } };
}

const originalAgentDir = process.env.PI_CODING_AGENT_DIR;

/** Points Pi's agent directory at a temporary directory for one test. */
export function workspace(t) {
    const dir = mkdtempSync(join(tmpdir(), "pi-decision-compaction-test-"));
    const agentDir = join(dir, "agent");
    mkdirSync(agentDir);
    process.env.PI_CODING_AGENT_DIR = agentDir;
    t.after(() => {
        if (originalAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
        else process.env.PI_CODING_AGENT_DIR = originalAgentDir;
        rmSync(dir, { recursive: true, force: true });
    });
    return { dir, agentDir, archiveDir: join(agentDir, "decision-compaction") };
}

/** Lines of exactly 100 characters including the line end, so 20 lines are one 2,000-character piece. The last line has no line end. */
export function lines(count, tag, from = 1) {
    return Array.from({ length: count }, (_, index) => `${String(from + index).padStart(3, "0")} ${tag} `.padEnd(99, "x")).join("\n");
}

/** A real Pi session with short helpers that append entries and return their IDs. */
export function createSession(t, { persisted = true } = {}) {
    const paths = workspace(t);
    const manager = persisted ? SessionManager.create(paths.dir, join(paths.dir, "sessions")) : SessionManager.inMemory(paths.dir);
    let calls = 0;
    const session = {
        ...paths,
        manager,
        archiveFile: join(paths.archiveDir, `${manager.getSessionId()}.txt`),
        /** A system message of `chars` characters, without tools. */
        system: (chars, extra = {}) => manager.appendMessage({ role: "system", content: "s".repeat(chars), timestamp: Date.now(), ...extra }),
        user: (content) => manager.appendMessage({ role: "user", content, timestamp: Date.now() }),
        assistant: (content, extra = {}) => manager.appendMessage({
            role: "assistant", content: typeof content === "string" ? [{ type: "text", text: content }] : content,
            api: "fixture", provider: "fixture", model: "chat", usage: usageOf(), stopReason: "stop", timestamp: Date.now(), ...extra,
        }),
        result: (callId, name, content, extra = {}) => manager.appendMessage({
            role: "toolResult", toolCallId: callId, toolName: name, isError: false, timestamp: Date.now(),
            content: typeof content === "string" ? [{ type: "text", text: content }] : content, ...extra,
        }),
        /** Appends one assistant tool call and its result. */
        tool(name, args, output, { text, ...extra } = {}) {
            const callId = `call-${++calls}`;
            const content = [...(text === undefined ? [] : [{ type: "text", text }]), { type: "toolCall", id: callId, name, arguments: args }];
            const assistant = session.assistant(content, { stopReason: "toolUse" });
            return { assistant, callId, call: `${assistant}.c1`, result: session.result(callId, name, output, extra) };
        },
        bash: (command, output, extra = {}) => manager.appendMessage({
            role: "bashExecution", command, output, exitCode: 0, cancelled: false, truncated: false, timestamp: Date.now(), ...extra,
        }),
        custom: (customType, content) => manager.appendCustomMessageEntry(customType, content, false),
        edit: (targetId, content) => manager.appendContextEdit(targetId, content === null ? null : { content }),
        entry: (id) => manager.getEntry(id),
        entries: () => manager.getEntries(),
        branch: () => manager.getBranch(),
    };
    return session;
}

export function chatModel(overrides = {}) {
    return { type: "chat", id: "chat", name: "Chat", provider: "fixture", api: "fixture", baseUrl: "http://127.0.0.1", input: ["text"], reasoning: false, cost: NO_COST, contextWindow: 1_000_000, maxTokens: 64_000, ...overrides };
}

export function decisionModel(overrides = {}) {
    return { type: "classifier", id: DECISION_MODEL, name: "Decider", provider: "openrouter", api: "typesafe-system-one", baseUrl: "http://127.0.0.1", input: ["text"], cost: NO_COST, contextWindow: 262_144, ...overrides };
}

/** The size limit from the plan: the serialized body plus answer room within 90% of the window, at 3 characters per token. */
export function assertWithinLimits(requests, window, modelId = DECISION_MODEL) {
    for (const { state, questions } of requests) {
        const body = JSON.stringify({ model: modelId, state: { session: state }, questions }).length;
        const answerRoom = Object.values(questions).reduce((sum, { criteria }) => sum + (32 + 16 * Object.keys(criteria).length) * 3, 0);
        assert.ok(body + answerRoom <= Math.floor(window * 0.9) * 3, `${body} + ${answerRoom} characters`);
        const count = Object.keys(questions).length;
        assert.ok(count >= 1 && count <= 256, `${count} questions`);
    }
}

/** A valid classifier answer. Labels that `scores` leaves out get probability 0. */
export function answer(question, scores) {
    const probabilities = Object.fromEntries(Object.keys(question.criteria).map((label) => [label, scores[label] ?? 0]));
    const choice = Object.keys(probabilities).reduce((best, label) => (probabilities[label] > probabilities[best] ? label : best));
    return { type: "choice", choice, probabilities, confidence: probabilities[choice] };
}

export function answers(questions, decide) {
    return Object.fromEntries(Object.entries(questions).map(([id, question]) => [id, answer(question, decide(question, id))]));
}

/** The part, message, output or call ID that a scoring question names. */
export function unitOf({ instructions }) {
    const match = /\bpart (\S+) of /.exec(instructions) ?? /\b(?:input of tool call|tool output|assistant's message|extension message|left branch) ([^\s:]+)/.exec(instructions);
    assert.ok(match, `the question names a unit: ${instructions}`);
    return match[1];
}

/** Scores units by ID. The map may be filled after the session is built. Other units are not needed. */
export function byUnit(scores = {}, fallback = { dead: 1 }) {
    return (question) => scores[unitOf(question)] ?? fallback;
}

export function resultOf(model, given, overrides = {}) {
    return { api: model.api, provider: model.provider, model: model.id, answers: given, stopReason: "stop", timestamp: Date.now(), ...overrides };
}

/**
 * A model registry with a fake decision model and a fake chat model.
 * `decide` scores one question. `classify` replaces the whole response. `summarize` returns the chat model's text or message.
 */
export function createRegistry({ decide = byUnit(), classify, summarize = () => "PI SUMMARY", model = decisionModel(), configured = true, models = [] } = {}) {
    const registry = {
        requests: [],
        summaries: [],
        find: (provider, id) => models.find((candidate) => candidate.provider === provider && candidate.id === id),
        findOfType: (type, provider, id) => (type === "classifier" && provider === "openrouter" && model?.id === id ? model : undefined),
        getProviderAuthStatus: (provider) => ({ configured: provider === "openrouter" && configured }),
        async classify(used, context, options) {
            registry.requests.push({ model: used, state: context.state.session, questions: context.questions, options });
            return classify ? classify(used, context, options) : resultOf(used, answers(context.questions, decide));
        },
        streamSimple(used, context, options) {
            registry.summaries.push({ model: used, context, options });
            return {
                async result() {
                    const reply = await summarize(options);
                    return {
                        role: "assistant", api: used.api, provider: used.provider, model: used.id, usage: usageOf({ input: 7, output: 3, cost: 0.5 }), stopReason: "stop", timestamp: Date.now(),
                        content: typeof reply === "string" ? [{ type: "text", text: reply }] : [], ...(typeof reply === "string" ? {} : reply),
                    };
                },
            };
        },
    };
    return registry;
}

export function createContext(session, { registry = createRegistry(), model = chatModel(), tokens = 0, usageWindow, hasUI = true, signal = new AbortController().signal } = {}) {
    const notices = [];
    return {
        notices, hasUI, model, signal, tokens, cwd: session.dir,
        sessionManager: session.manager,
        modelRegistry: registry,
        ui: { notify: (message, type) => { notices.push({ message, type }); } },
        getContextUsage() {
            const contextWindow = usageWindow ?? this.model?.contextWindow;
            return contextWindow > 0 ? { tokens: this.tokens, contextWindow, percent: null } : undefined;
        },
    };
}

/** A stand-in for Pi's extension host that runs handlers in load order. */
export function createHost(settings = {}) {
    const handlers = new Map();
    const host = {
        settings: { decisionModel: DECISION_MODEL, ...settings },
        tools: new Map(),
        /** Records given to `pi.appendUsage()`. */
        usages: [],
        load(factory) {
            factory(host.pi);
            return host;
        },
        async emit(event, ctx) {
            let result;
            for (const handler of handlers.get(event.type) ?? []) result = (await handler(event, ctx)) ?? result;
            return result;
        },
        /** Runs `turn_end` like Pi: each handler sees the drafts of the earlier ones. */
        async turnEnd(session, ctx, { drafts = [], ...overrides } = {}) {
            const results = [];
            let shouldContinue = overrides.continue ?? false;
            for (const handler of handlers.get("turn_end") ?? []) {
                const result = await handler({ ...turnEndEvent(session, drafts), ...overrides, continue: shouldContinue }, ctx);
                results.push(result);
                drafts = result?.entries ?? drafts;
                shouldContinue = result?.continue ?? shouldContinue;
            }
            return { drafts, results, continue: shouldContinue };
        },
    };
    host.pi = {
        events: createEventBus(),
        on: (name, handler) => { handlers.set(name, [...(handlers.get(name) ?? []), handler]); },
        registerTool: (tool) => { host.tools.set(tool.name, tool); },
        appendUsage: (record) => { host.usages.push(record); },
        getSettings: () => host.settings,
        getThinkingLevel: () => "off",
    };
    return host;
}

export function applyDrafts(manager, drafts) {
    for (const draft of drafts) {
        if (draft.type === "custom_message") manager.appendCustomMessageEntry(draft.customType, draft.content, draft.display, draft.details);
        else if (draft.type === "context_edit") manager.appendContextEdit(draft.targetId, draft.replacement);
        else if (draft.type === "compaction") manager.appendCompaction(draft.summary, draft.firstKeptEntryId, 1, draft.details, true, draft.usage);
        else manager.appendCustomEntry(draft.customType, draft.data);
    }
}

/** The projection Pi shows to `turn_end` handlers: the active branch plus earlier drafts. */
export function preview(session, drafts) {
    const manager = SessionManager.inMemory(session.dir, undefined, [session.manager.getHeader(), ...session.branch()]);
    applyDrafts(manager, drafts);
    return manager.buildSessionProjection();
}

/** The event for the last assistant message of the session and its tool results. */
export function turnEndEvent(session, drafts) {
    const branch = session.branch();
    const last = branch.findLastIndex((entry) => entry.type === "message" && entry.message.role === "assistant");
    const results = branch.slice(last + 1).filter((entry) => entry.type === "message" && entry.message.role === "toolResult");
    const { entries, messages } = preview(session, drafts);
    return {
        type: "turn_end", turnIndex: 0, outcome: "completed", continue: false, entries: drafts,
        message: branch[last].message, messageEntryId: branch[last].id,
        toolResults: results.map((entry) => entry.message), toolResultEntryIds: results.map((entry) => entry.id),
        context: { contextEntries: entries, contextMessages: messages, llmMessages: [], pendingMessages: [], canContinue: true },
    };
}

/** Characters a message counts toward the kept-size limit, written from the spec. */
export function spaceOf(message) {
    if (message.role === "system" || message.excludeFromContext) return 0;
    if (message.role === "bashExecution") {
        const parts = message.output ? [message.output] : [];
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
    if (typeof message.content === "string") return 12 + message.content.length;
    return message.content.reduce((sum, block) => sum + (
        block.type === "text" ? block.text.length
        : block.type === "thinking" ? block.thinking.length
        : block.type === "image" ? 4_500
        : block.name.length + JSON.stringify(block.arguments).length), 12);
}

/** Messages that stay after a compaction that starts keeping at `firstKeptEntryId`, with drafts applied. */
export function newestMessages(session, firstKeptEntryId, drafts = []) {
    const { entries } = preview(session, drafts);
    const start = entries.findIndex((entry) => entry.sourceEntry.id === firstKeptEntryId);
    assert.notEqual(start, -1, "the first kept entry is on the active branch");
    return entries.slice(start).flatMap((entry) => entry.messages).filter((message) => message.role !== "compactionSummary");
}

export function newestSize(session, firstKeptEntryId, drafts) {
    return newestMessages(session, firstKeptEntryId, drafts).reduce((sum, message) => sum + spaceOf(message), 0);
}

/** 1-based number of the only archive line that contains `text`. */
export function lineOf(archiveText, text) {
    const found = archiveText.split("\n").flatMap((line, index) => (line.includes(text) ? [index + 1] : []));
    assert.equal(found.length, 1, `one archive line contains ${JSON.stringify(text)}`);
    return found[0];
}

/** Six large outputs and a small last turn. With a 15,000-token trigger, all scores at 0 leave a result that fits. */
export function longSession(t, options) {
    const session = createSession(t, options);
    session.user("Fix the login bug.");
    const tools = Array.from({ length: 6 }, (_, index) => session.tool("read", { path: `src/file${index}.ts` }, lines(60, `OUTPUT${index}`), { text: `Reading file ${index}.` }));
    const last = session.tool("bash", { command: "npm test" }, "all tests pass", { text: "Running the tests." });
    return Object.assign(session, { tools, last });
}

export const SMALL_TRIGGER = { decisionCompaction: { triggerTokens: 15_000 } };

/** Lets pending promise callbacks run without using `setTimeout`. */
export async function settle() {
    for (let round = 0; round < 5; round++) await new Promise((resolve) => setImmediate(resolve));
}

/** Bound checks that must settle without waiting for a stalled classifier. */
export async function promptly(pending) {
    let timer;
    const timeout = new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error("still waiting for a stalled request")), 3_000);
    });
    try {
        return await Promise.race([pending, timeout]);
    } finally {
        clearTimeout(timer);
    }
}

/** Complete some work, then fail one request while its siblings ignore cancellation. */
export function partialBatch(t, scores) {
    const reason = "one request of the batch failed";
    const stalled = [];
    let successes = 0;
    const registry = createRegistry({
        async classify(model, { questions }, { signal }) {
            const index = registry.requests.length;
            // Allow a scheduler working in pairs to finish its first pair before stalling a sibling.
            if (index === 2) await settle();
            if (index === 1 || (index === 2 && registry.requests.length === 2)) {
                successes++;
                return resultOf(model, answers(questions, () => scores));
            }
            if (index === successes + 2) {
                await settle();
                return resultOf(model, {}, { stopReason: "error", errorMessage: reason });
            }
            return new Promise((_, reject) => stalled.push({ signal, reject }));
        },
    });
    const release = () => {
        for (const { reject } of stalled.splice(0)) reject(new Error("late failure"));
    };
    t.after(release);
    return {
        registry,
        reason,
        async checkCancellation() {
            const count = registry.requests.length;
            assert.ok(stalled.length > 0);
            assert.ok(stalled.every(({ signal }) => signal.aborted));
            assert.ok(count <= 8 + successes, "only successful workers may take more work before the failure");
            release();
            await settle();
            assert.equal(registry.requests.length, count);
        },
    };
}

export async function captureStderr(run) {
    const { write } = process.stderr;
    let output = "";
    process.stderr.write = (chunk) => {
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

export function hasArchive(session) {
    return existsSync(session.archiveDir);
}

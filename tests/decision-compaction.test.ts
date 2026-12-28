import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";
import type { AssistantMessage, ClassifierAnswer, ClassifierChoiceQuestion, ClassifierResult, NestedToolCalls, TextContent, ThinkingContent, ToolCall, ToolResultMessage } from "@earendil-works/pi-ai";
import type { ProjectedSessionEntry, SessionBoundaryDraft, SessionEntry } from "@earendil-works/pi-coding-agent";
import type { DecisionModel } from "../config.ts";
import { compactByDecision, estimateChat, fileLists, isTranscript, keptSize, ownDetails, withoutFileLists, type Attempt, type ChatEstimate, type DecisionOutcome } from "../decision-compaction.ts";
import type { AgentMessage } from "../transcript.ts";
import {
    answers, byUnit, createContext, createRegistry, createSession, DECISION_MODEL, decisionModel, image, lines, longSession, newestMessages, newestSize, preview, resultOf, unitOf, usageOf, type Decide, type FakeContext,
    type LabelScores, type LongSession, type RecordedRequest, type TestClassifierContext, type TestRegistry, type TestSession, type ToolIds,
} from "./helpers.ts";

type DoneOutcome = Extract<DecisionOutcome, { kind: "done" }>;

interface RunOptions {
    trigger?: number;
    atTurnEnd?: boolean;
    drafts?: SessionBoundaryDraft[];
    decide?: Decide;
    registry?: TestRegistry;
    instructions?: string;
    signal?: AbortSignal;
}

interface Run {
    outcome: DecisionOutcome;
    attempt: Attempt;
    registry: TestRegistry;
    units: string[];
}

const KEEP_SHARE: number = 0.35;
/** Without usage data the chat model counts 2 characters per token. */
const limitOf: (trigger: number) => number = (trigger: number): number => Math.floor(Math.floor(KEEP_SHARE * trigger) * 2);
const harnessDraft: SessionBoundaryDraft = { type: "custom_message", customType: "harness", content: "[harness] status".padEnd(200, "."), display: false };

async function run(
    session: TestSession, { trigger = 15_000, atTurnEnd = true, drafts = [], decide, registry = createRegistry({ decide }), instructions, signal }: RunOptions = {},
): Promise<Run> {
    const ctx: FakeContext = createContext(session, { registry });
    const attempt: Attempt = { model: DECISION_MODEL, requests: 0, durationMs: 0 };
    const outcome: DecisionOutcome = await compactByDecision({ ctx, model: decisionModel(), trigger, keepShare: KEEP_SHARE, atTurnEnd, drafts, instructions, signal, attempt });
    return { outcome, attempt, registry, units: registry.requests.flatMap(({ questions }: RecordedRequest): string[] => Object.values(questions).map(unitOf)) };
}

function save(session: TestSession, { summary, firstKeptEntryId, files }: DoneOutcome): void {
    session.manager.appendCompaction(summary, firstKeptEntryId, 1, { ...files, decisionCompaction: { version: 2, kind: "decision" } }, true);
}

function entry(details: unknown): SessionEntry {
    return { type: "compaction", id: "c", parentId: null, timestamp: "", summary: "", firstKeptEntryId: "a", tokensBefore: 1, details };
}

/** Scores the parts of one tool output with `own` and all other units with `other`. */
function byUnitOf({ result }: ToolIds, own: number, other: number): Decide {
    return (question: ClassifierChoiceQuestion): LabelScores => ({ needed: unitOf(question).startsWith(`${result}.`) ? own : other });
}

test("the kept size stays within the limit at turn_end and for /compact", async (t: TestContext): Promise<void> => {
    const session: LongSession = longSession(t);
    for (const trigger of [13_500, 15_000, 22_500, 30_000, 45_000]) {
        for (const atTurnEnd of [true, false]) {
            const { outcome }: Run = await run(session, { trigger, atTurnEnd, decide: (): { needed: number } => ({ needed: 0.6 }) });
            assert.ok(outcome.kind === "done");
            const size: number = outcome.summary.length + newestSize(session, outcome.firstKeptEntryId) + (atTurnEnd ? 500 : 0);
            assert.ok(size <= limitOf(trigger), `${size} of ${limitOf(trigger)} characters`);
        }
    }
});

test("newest messages count thinking, images, ! commands and drafts of earlier handlers", async (t: TestContext): Promise<void> => {
    const session: LongSession = longSession(t);
    session.tool("read", { path: "more" }, lines(60, "MORE"));
    session.tool("read", { path: "most" }, lines(60, "MOST"));
    session.assistant([{ type: "thinking", thinking: "t".repeat(400) }, { type: "text", text: "Checking." }]);
    session.user([{ type: "text", text: "See this." }, image]);
    session.bash("npm run lint", "e".repeat(400), { exitCode: 1, truncated: true, fullOutputPath: "/tmp/lint.log" });
    session.assistant([{ type: "thinking", thinking: "t".repeat(400) }, { type: "text", text: "Done." }]);
    const drafts: SessionBoundaryDraft[] = [harnessDraft, { type: "custom_message", customType: "notes", content: "n".repeat(3_000), display: true }];
    const trigger: number = 60_000;
    const { outcome }: Run = await run(session, { trigger, drafts, decide: (): { needed: number } => ({ needed: 0.9 }) });
    assert.ok(outcome.kind === "done");
    const roles: string[] = newestMessages(session, outcome.firstKeptEntryId, drafts).map(({ role }: AgentMessage): string => role);
    assert.ok(roles.includes("bashExecution") && roles.filter((role: string): role is "custom" => role === "custom").length === 2, "the counted messages are in the kept part");
    assert.ok(outcome.summary.length + newestSize(session, outcome.firstKeptEntryId, drafts) + 500 <= limitOf(trigger));
});

test("newest messages take up to a quarter of the limit", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const tools: ToolIds[] = Array.from({ length: 20 }, (_: unknown, index: number): ToolIds => session.tool("read", { path: `${index}` }, "o".repeat(900)));
    const { outcome }: Run = await run(session, { trigger: 18_000 });
    assert.ok(outcome.kind === "done");
    const quarter: number = limitOf(18_000) / 4;
    const size: number = newestSize(session, outcome.firstKeptEntryId);
    assert.ok(size <= quarter);
    const kept: number = tools.findIndex(({ assistant }: ToolIds): boolean => assistant === outcome.firstKeptEntryId);
    assert.ok(kept > 0, "the kept part starts at a call");
    assert.ok(newestSize(session, tools[kept - 1].assistant) > quarter, "one more turn would not fit");
});

test("the last turn stays whole when it is larger than a quarter of the limit", async (t: TestContext): Promise<void> => {
    const session: LongSession = longSession(t);
    const last: ToolIds = session.tool("read", { path: "large" }, "L".repeat(5_000), { text: "One more file." });
    const { outcome }: Run = await run(session);
    assert.ok(outcome.kind === "done");
    assert.equal(outcome.firstKeptEntryId, last.assistant);
    assert.ok(outcome.summary.length + newestSize(session, last.assistant) + 500 <= limitOf(15_000));
});

test("no kept result is separated from its call across metadata and edits", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    for (let turn: number = 0; turn < 10; turn++) {
        const ids: string[] = [`left-${turn}`, `right-${turn}`];
        session.assistant(ids.map((id: string): ToolCall => ({ type: "toolCall", id, name: "read", arguments: { path: id } })), { stopReason: "toolUse" });
        const left: string = session.result(ids[0], "read", lines(20, `LEFT${turn}`));
        session.manager.appendLabelChange(left, `label ${turn}`);
        session.edit(left, lines(18, `EDITED${turn}`));
        session.result(ids[1], "read", lines(20, `RIGHT${turn}`));
        session.custom("harness", "[harness] status");
    }
    for (let trigger: number = 9_000; trigger <= 24_000; trigger += 1_000) {
        const { outcome }: Run = await run(session, { trigger });
        assert.ok(outcome.kind === "done", `trigger ${trigger}`);
        const boundary: ProjectedSessionEntry | undefined = preview(session, []).entries.find(({ sourceEntry }: ProjectedSessionEntry): boolean => sourceEntry.id === outcome.firstKeptEntryId);
        assert.ok(boundary && boundary.messages.length > 0, "the boundary itself is visible");
        const kept: AgentMessage[] = newestMessages(session, outcome.firstKeptEntryId);
        assert.notEqual(kept[0].role, "toolResult");
        const calls: Set<string | undefined> = new Set(kept
            .flatMap((message: AgentMessage): (TextContent | ToolCall | ThinkingContent)[] => (message.role === "assistant" ? message.content : []))
            .map((block: TextContent | ToolCall | ThinkingContent): string | undefined => (block.type === "toolCall" ? block.id : undefined)));
        for (const message of kept.filter((candidate: AgentMessage): candidate is ToolResultMessage => candidate.role === "toolResult")) assert.ok(calls.has(message.toolCallId), `trigger ${trigger}: ${message.toolCallId}`);
    }
});

function responseOf(entry: SessionEntry | undefined): AssistantMessage {
    assert.ok(entry?.type === "message" && entry.message.role === "assistant");
    return entry.message;
}

test("a removed call cannot leave an orphan in the newest messages", async (t: TestContext): Promise<void> => {
    const session: LongSession = longSession(t);
    const orphan: ToolIds = session.tool("read", { path: "orphan" }, "orphan output");
    session.edit(orphan.assistant, null);
    session.manager.appendLabelChange(orphan.result, "metadata");
    const hidden: string = session.user("hidden");
    session.edit(hidden, null);
    const last: string = session.assistant("Done.");
    const valid: Run = await run(session);
    assert.ok(valid.outcome.kind === "done");
    assert.equal(valid.outcome.firstKeptEntryId, last);

    // The last visible assistant still has a call, but the result belongs to a removed block.
    const group: string = session.assistant(["gone", "kept"].map((id: string): ToolCall => ({ type: "toolCall", id, name: "read", arguments: { path: id } })), { stopReason: "toolUse" });
    session.result("gone", "read", "orphan");
    session.result("kept", "read", "paired");
    const drafts: SessionBoundaryDraft[] = [{ type: "context_edit", targetId: group, replacement: { content: responseOf(session.entry(group)).content.slice(1) } }];
    assert.equal((await run(session, { drafts })).outcome.kind, "none");
});

test("the text has the fixed introduction, the session and only the modified files", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    session.tool("edit", { path: "src/b.ts", edits: [] }, "ok");
    session.tool("write", { path: "src/new.ts", content: "x" }, "ok");
    session.tool("codemode", { code: "script" }, "ok", { nestedCalls: { calls: [{ name: "read", arguments: { path: "src/nested.ts" } }] } as unknown as NestedToolCalls });
    for (const path of ["src/c.ts", "src/b.ts", "src/a.ts"]) session.tool("read", { path }, lines(60, path));
    const last: ToolIds = session.tool("read", { path: "src/tail.ts" }, "x".repeat(2_600));
    const { outcome }: Run = await run(session);
    assert.ok(outcome.kind === "done");
    assert.equal(outcome.firstKeptEntryId, last.assistant);
    const body: string = [
        "The conversation history before this point was compacted into the following transcript.",
        "",
        "- Tool inputs and outputs were truncated.",
        "- User messages were preserved in full.",
        "- Some assistant and extension messages were removed.",
        "",
        "<transcript>",
        "",
        "<session>",
        "[user] go",
        '[tool_use: edit {"path":"src/b.ts","edits":[]}]', "[tool_result] ok",
        '[tool_use: write {"path":"src/new.ts","content":"x"}]', "[tool_result] ok",
        '[tool_use: codemode {"code":"script"}]', "[tool_result] ok",
        "[… 3 tool calls omitted (read ×3) …]",
        "</session>",
    ].join("\n");
    assert.equal(outcome.summary, `${body}\n\n<modified-files>\nsrc/b.ts\nsrc/new.ts\n</modified-files>\n\n</transcript>`);
    assert.deepEqual(outcome.files, { readFiles: ["src/a.ts", "src/c.ts", "src/nested.ts"], modifiedFiles: ["src/b.ts", "src/new.ts"] });
    save(session, outcome);
    const saved: SessionEntry | undefined = session.branch().at(-1);
    assert.ok(saved?.type === "compaction");
    assert.equal(withoutFileLists(saved), `${body}\n\n</transcript>`);
});

test("without modified files the section is left out with its blank line", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    for (let index: number = 0; index < 4; index++) session.tool("bash", { command: `${index}` }, lines(60, "OUT"));
    session.assistant("Done.");
    const { outcome }: Run = await run(session);
    assert.ok(outcome.kind === "done");
    assert.ok(outcome.summary.endsWith("<session>\n[user] go\n[… 4 tool calls omitted (bash ×4) …]\n</session>\n\n</transcript>"));
});

test("a later compaction asks about every piece again and only its own scores decide", async (t: TestContext): Promise<void> => {
    const session: LongSession = longSession(t);
    const [first, second]: ToolIds[] = session.tools;
    const output: (index: number) => string = (index: number): string => lines(60, `OUTPUT${index}`);
    // Every score of the second scale is below every score of the first.
    const early: RunOptions = { decide: byUnitOf(first, 0.95, 0.8) };
    const late: RunOptions = { decide: byUnitOf(second, 0.7, 0.6) };
    const alone: Run = await run(session, late);
    const earlier: Run = await run(session, early);
    assert.ok(earlier.outcome.kind === "done");
    assert.ok(earlier.outcome.summary.includes(output(0)) && !earlier.outcome.summary.includes(output(1)));
    save(session, earlier.outcome);
    const later: Run = await run(session, late);
    assert.ok(later.outcome.kind === "done");
    assert.ok(later.outcome.summary.includes(output(1)), "a piece cut earlier is restored from the original");
    assert.ok(!later.outcome.summary.includes(output(0)), "a piece kept earlier can be cut");
    assert.deepEqual(later.units, earlier.units);
    assert.deepEqual(later.registry.requests.map(({ state }: RecordedRequest): string => state), alone.registry.requests.map(({ state }: RecordedRequest): string => state));
    assert.deepEqual(later.outcome, alone.outcome);
});

test("only the session content that belongs in the context is used", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    const url: string = "data:image/png;base64,AAAA";
    session.user([{ type: "text", text: "See the picture." }, image]);
    session.custom("harness", "HARNESSLINE");
    session.custom("notes", "NOTE FROM AN EXTENSION");
    session.bash("cat key", "TOPSECRET", { excludeFromContext: true });
    const bash: string = session.bash("npm test", "e".repeat(300), { truncated: true, fullOutputPath: "/tmp/full.log" });
    const media: ToolIds = session.tool("read", { path: "page.html" }, `<img src="${url}">`.padEnd(300, "."));
    const gone: ToolIds = session.tool("read", { path: "gone" }, "GONETEXT");
    const old: ToolIds = session.tool("read", { path: "old" }, "OLDTEXT");
    session.manager.branchWithSummary(session.manager.getLeafId(), "BRANCHSUMMARY");
    for (let index: number = 0; index < 4; index++) session.tool("read", { path: `${index}` }, lines(60, "FILL"));
    session.assistant("Done.");
    session.edit(gone.result, null);
    const drafts: SessionBoundaryDraft[] = [{ type: "context_edit", targetId: old.result, replacement: { content: "NEWTEXT" } }];
    const { outcome, registry }: Run = await run(session, { drafts, decide: byUnit({ [bash]: { needed: 1 }, [media.result]: { needed: 1 } }) });
    assert.ok(outcome.kind === "done");
    const { summary }: DoneOutcome = outcome;
    const states: string = registry.requests.map(({ state }: RecordedRequest): string => state).join("\n");
    for (const text of ["See the picture.\n[image omitted]", "NOTE FROM AN EXTENSION", "NEWTEXT", "BRANCHSUMMARY", "[Output truncated. Full output: /tmp/full.log]"]) {
        assert.ok(summary.includes(text), `the text has ${text}`);
        assert.ok(states.includes(text), `the requests have ${text}`);
    }
    for (const text of ["HARNESSLINE", "TOPSECRET", "GONETEXT", "OLDTEXT", image.data]) assert.ok(!summary.includes(text) && !states.includes(text), text);
    assert.ok(summary.includes(url));
    assert.ok(states.includes("data :image/png;base64,AAAA") && !states.includes(url));
});

test("instructions reach the decision model", async (t: TestContext): Promise<void> => {
    const { registry }: Run = await run(longSession(t), { atTurnEnd: false, instructions: "Keep the AUTH findings." });
    assert.ok(registry.requests.length > 0);
    for (const { state } of registry.requests) assert.ok(state.includes("Keep the AUTH findings."));
});

test("there is no decision compaction without anything to cut, a response or room", async (t: TestContext): Promise<void> => {
    const uncut: LongSession = longSession(t);
    // The newest messages take four of the six large outputs, so two are scored, and everything fits.
    const { outcome, registry }: Run = await run(uncut, { trigger: 100_000, decide: (): { needed: number } => ({ needed: 1 }) });
    assert.deepEqual(outcome, { kind: "none", reason: "nothing would be cut" });
    assert.equal(registry.requests.length, 2);
    const unanswered: TestSession = createSession(t);
    unanswered.user("go");
    assert.deepEqual((await run(unanswered)).outcome, { kind: "none", reason: "no newest messages can stay unchanged" });
    const short: TestSession = createSession(t);
    short.assistant("Done.");
    assert.deepEqual((await run(short)).outcome, { kind: "none", reason: "nothing is before the newest messages" });
    const crowded: LongSession = longSession(t);
    crowded.tool("read", { path: "huge" }, "H".repeat(12_000));
    assert.deepEqual((await run(crowded)).outcome, { kind: "none", reason: "the newest messages leave no room" });
});

test("the attempt holds every score as given with 3 decimals and leaves out missing answers", async (t: TestContext): Promise<void> => {
    const session: LongSession = longSession(t);
    const registry: TestRegistry = createRegistry({
        classify(model: DecisionModel, { questions }: TestClassifierContext): ClassifierResult {
            const given: Record<string, ClassifierAnswer> = answers(questions, (): { needed: number; gist: number; dead: number } => ({ needed: 0.12345, gist: 0.0004, dead: 0.8769 }));
            delete given[Object.keys(questions).sort()[0]];
            return resultOf(model, given, { usage: usageOf({ input: 1_000, cost: 0.25 }) });
        },
    });
    const { outcome, attempt }: Run = await run(session, { registry });
    assert.ok(outcome.kind === "done");
    const [missing, ...asked]: string[] = Object.keys(registry.requests[0].questions).sort();
    assert.equal(registry.requests.length, 2);
    assert.ok(attempt.scores && attempt.usage);
    assert.ok(asked.length > 0 && !(missing in attempt.scores.byId));
    assert.deepEqual(attempt.scores, { labels: ["needed", "gist", "dead"], byId: Object.fromEntries(asked.map((id: string): [string, number[]] => [id, [0.123, 0, 0.877]])) });
    assert.equal(attempt.requests, 2);
    assert.equal(attempt.usage.cost.total, 0.5);
});

test("a cancelled compaction rejects", async (t: TestContext): Promise<void> => {
    const session: LongSession = longSession(t);
    const controller: AbortController = new AbortController();
    const registry: TestRegistry = createRegistry({
        classify(model: DecisionModel): ClassifierResult {
            controller.abort(new Error("cancelled"));
            return resultOf(model, {}, { stopReason: "aborted" });
        },
    });
    await assert.rejects(run(session, { registry, signal: controller.signal }), { message: "cancelled" });
});

test("only valid details of this extension are recognized", (): void => {
    const attempt: Attempt = { model: DECISION_MODEL, requests: 1, durationMs: 5, scores: { labels: ["needed"], byId: { "e.1": [0.1] } } };
    for (const version of [1, 2]) {
        for (const kind of ["decision", "pi"]) assert.deepEqual(ownDetails(entry({ decisionCompaction: { version, kind, attempt } })), { version, kind });
    }
    // Earlier versions saved more fields.
    assert.deepEqual(ownDetails(entry({ decisionCompaction: { version: 1, kind: "decision", archive: "/a", cut: {} } })), { version: 1, kind: "decision" });
    for (const details of [
        undefined, null, "text", [], {}, { decisionCompaction: null }, { decisionCompaction: { version: 3, kind: "decision" } }, { decisionCompaction: { version: "2", kind: "decision" } },
        { decisionCompaction: { version: 2, kind: "other" } },
    ]) assert.equal(ownDetails(entry(details)), undefined, JSON.stringify(details));
    assert.equal(ownDetails({ type: "custom", id: "x", parentId: null, timestamp: "", customType: "x", data: {} }), undefined);
});

test("only a decision compaction in the new form is a transcript", (): void => {
    const cases: [version: number, kind: string, expected: boolean][] = [[2, "decision", true], [1, "decision", false], [1, "pi", false], [2, "pi", false]];
    for (const [version, kind, expected] of cases) assert.equal(isTranscript(entry({ decisionCompaction: { version, kind } })), expected, `${version} ${kind}`);
});

test("file lists are read from untrusted details", (): void => {
    assert.deepEqual(fileLists({ readFiles: ["a", 1, null], modifiedFiles: "b" }), { readFiles: ["a"], modifiedFiles: [] });
    for (const details of [undefined, null, "text", ["a"]]) assert.deepEqual(fileLists(details), { readFiles: [], modifiedFiles: [] });
});

test("a retained call matches only one result when IDs recur after an edit", async (t: TestContext): Promise<void> => {
    const session: LongSession = longSession(t);
    const calls: ToolCall[] = ["a", "b"].map((id: string): ToolCall => ({ type: "toolCall", id, name: "read", arguments: { path: id } }));
    session.assistant(calls);
    session.result("b", "read", "second");
    session.result("a", "read", "first");
    const next: string = session.assistant(calls);
    session.result("b", "read", "other");
    session.result("a", "read", "orphan");
    const { outcome }: Run = await run(session);
    assert.ok(outcome.kind === "done");
    assert.equal(outcome.firstKeptEntryId, session.last.assistant);
    const drafts: SessionBoundaryDraft[] = [{ type: "context_edit", targetId: next, replacement: { content: calls.slice(1) } }];
    assert.equal((await run(session, { drafts })).outcome.kind, "none");
});

/** Appends a user message of 988 characters, which count 1,000, and a response with an empty text, which counts 12. */
function exchange(session: TestSession, usage: Parameters<typeof usageOf>[0], extra?: Partial<AssistantMessage>): void {
    session.user("u".repeat(988));
    session.assistant("", { usage: usageOf(usage), ...extra });
}

test("the estimate compares each response's input and cached tokens with the characters before it", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    session.system(2_000);
    // Output tokens and the response itself are not part of the measured context.
    exchange(session, { input: 100, cacheRead: 700, cacheWrite: 200, output: 9_000 });
    assert.deepEqual(estimateChat(session.branch(), false), { charsPerToken: 3, overhead: 2_000 / 3 });
});

test("the estimate is the median, so that a few unusual responses do not matter", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    session.system(2_000);
    exchange(session, { input: 1_000 });
    exchange(session, { input: 4_012 });
    // 5,024 characters at 2 per token.
    exchange(session, { input: 2_512 });
    assert.equal(estimateChat(session.branch(), false).charsPerToken, 2);
    // 6,036 characters at 4 per token. With an even count the two middle values are averaged.
    exchange(session, { input: 1_509 });
    assert.equal(estimateChat(session.branch(), false).charsPerToken, 2.5);
});

test("failed responses, responses without usage and other models are not measured", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    session.system(2_000);
    exchange(session, { input: 600 }, { model: "older" });
    exchange(session, { input: 1_003 });
    const measured: ChatEstimate = estimateChat(session.branch(), false);
    assert.equal(measured.charsPerToken, 4_012 / 1_003);
    exchange(session, { input: 9 }, { stopReason: "aborted" });
    exchange(session, { input: 9 }, { stopReason: "error" });
    exchange(session, {});
    assert.deepEqual(estimateChat(session.branch(), false), measured);
});

test("a compaction or an edit leaves only later responses to measure", (t: TestContext): void => {
    for (const change of ["compaction", "edit"]) {
        const session: TestSession = createSession(t);
        session.system(2_000);
        const first: string = session.user("u".repeat(5_000));
        session.assistant("", { usage: usageOf({ input: 5_000 }) });
        const kept: string = session.user("k".repeat(988));
        session.assistant("", { usage: usageOf({ input: 6_000 }) });
        // Both leave 2,000 characters before the kept messages: the system prompt, and either the summary or the edited message.
        if (change === "compaction") session.manager.appendCompaction("s".repeat(988), kept, 1, {}, true);
        else session.edit(first, "e".repeat(976));
        assert.deepEqual(estimateChat(session.branch(), false), { charsPerToken: 2, overhead: 1_000 }, `${change} without a later response`);
        // 5,012 characters at 4 per token.
        exchange(session, { input: 1_253 });
        assert.equal(estimateChat(session.branch(), false).charsPerToken, 4, change);
    }
});

test("later system messages count in place or merged, and the overhead is the current system prompt", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    session.system(0, { sections: { rules: "a".repeat(3_000) } });
    session.user("u".repeat(988));
    session.system(0, { sections: { rules: "b".repeat(2_000) } });
    session.assistant("", { usage: usageOf({ input: 1_200 }) });
    assert.deepEqual(estimateChat(session.branch(), true), { charsPerToken: 5, overhead: 400 });
    assert.deepEqual(estimateChat(session.branch(), false), { charsPerToken: 2.5, overhead: 800 });
});

test("implausible usage is clamped", (t: TestContext): void => {
    for (const [input, charsPerToken] of [[1, 6], [1_000_000, 1]]) {
        const session: TestSession = createSession(t);
        session.system(2_000);
        exchange(session, { input });
        assert.deepEqual(estimateChat(session.branch(), false), { charsPerToken, overhead: 2_000 / charsPerToken });
    }
});

test("the conversation keeps its share of the room beside the system prompt", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    session.system(12_000);
    exchange(session, { input: 3_250 });
    const ctx: FakeContext = createContext(session);
    assert.deepEqual(keptSize(ctx, 10_000, 0.5), { tokens: 3_500, chars: 14_000 });
    assert.deepEqual(keptSize(ctx, 2_000, 0.5), { tokens: 0, chars: 0 }, "a trigger below the overhead leaves no room");
});

test("a compaction fills the measured limit of the chat model", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.system(20_000);
    session.user("Fix the login bug.");
    for (let index: number = 0; index < 12; index++) session.tool("read", { path: `${index}` }, lines(60, `OUTPUT${index}`));
    const chars: number = 20_000 + newestSize(session, session.branch()[1].id);
    session.assistant("Done.", { usage: usageOf({ input: chars / 4 }) });
    const { outcome }: Run = await run(session, { trigger: 25_000, atTurnEnd: false, decide: (): { needed: number } => ({ needed: 0.9 }) });
    assert.ok(outcome.kind === "done");
    // The system prompt takes 5,000 tokens, so the conversation keeps 0.35 * 20,000 tokens of 4 characters.
    const size: number = outcome.summary.length + newestSize(session, outcome.firstKeptEntryId);
    assert.ok(size <= 28_000 && size > 28_000 - 2_200, `${size} characters`);
});

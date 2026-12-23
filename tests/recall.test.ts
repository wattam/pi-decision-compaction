import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import test, { type TestContext } from "node:test";
import type { ClassifierAnswer, ClassifierChoiceQuestion, ClassifierResult, ImageContent, TextContent, ToolCall, Usage } from "@earendil-works/pi-ai";
import type { AgentToolResult, ExtensionToolContext, ToolDefinition } from "@earendil-works/pi-coding-agent";
import type { TArray, TObject, TString } from "typebox";
import type { Scores } from "../classifier.ts";
import type { DecisionModel } from "../config.ts";
import { registerRecall } from "../recall.ts";
import { buildArchive } from "../transcript.ts";
import {
    answers, createContext, createHost, createRegistry, createSession, DECISION_MODEL, decisionModel, hasArchive, image, lineOf, lines, partialBatch, promptly, resultOf, settle, usageOf, type Classify, type Decide, type FakeContext,
    type FakeHost, type LabelScores, type PartialBatch, type RecordedRequest, type TestClassifierContext, type TestRegistry, type TestSession, type ToolIds,
} from "./helpers.ts";

const NOTHING: string = "The archive holds nothing more that answers these questions. What there is, is already in your context.";

type RecallParameters = TObject<{ questions: TArray<TString> & { minItems?: number; maxItems?: number } }>;
interface RecallDetails {
    archive: string;
    passages: { id: string; archive: [number, number] }[];
}
type RecallTool = ToolDefinition<RecallParameters, RecallDetails>;
type RecallResult = AgentToolResult<RecallDetails> & { text: string };
type Recall = (questions: string[], signal?: AbortSignal) => Promise<RecallResult>;

interface SetupOptions {
    scores?: Scores;
    decide?: Decide;
    classify?: Classify;
    window?: number;
    registry?: TestRegistry;
}

interface Setup {
    recall: Recall;
    registry: TestRegistry;
    tool: RecallTool;
    host: FakeHost;
}

interface Outputs {
    session: TestSession;
    results: string[];
    archive: string;
}

/** Pi's summary replaces everything so far, so that recall can return it. */
function compacted(session: TestSession, summary: string = "Short summary."): TestSession {
    session.manager.appendCompaction(summary, session.user("continue"), 10);
    return session;
}

/** Scores a passage by a text that its question contains, such as its entry ID or the start of a split piece. */
const byMarker: (scores: Scores) => Decide = (scores: Scores): Decide => ({ instructions }: ClassifierChoiceQuestion): LabelScores => (
    Object.entries(scores).find(([marker]: [string, Record<string, number>]): boolean => instructions.includes(marker))?.[1] ?? { none: 1 }
);

function setup(session: TestSession, { scores = {}, decide = byMarker(scores), classify, window = 262_144, registry = createRegistry({ decide, classify }) }: SetupOptions = {}): Setup {
    const host: FakeHost = createHost();
    registerRecall(host.pi, decisionModel({ contextWindow: window }));
    const tool: RecallTool = host.tools.get("recall") as unknown as RecallTool;
    const ctx: FakeContext = createContext(session, { registry });
    const recall: Recall = async (questions: string[], signal?: AbortSignal): Promise<RecallResult> => {
        const result: AgentToolResult<RecallDetails> = await tool.execute("call", { questions }, signal, undefined, ctx as FakeContext & ExtensionToolContext);
        return { ...result, text: result.content.map((block: TextContent | ImageContent): string => (block.type === "text" ? block.text : "")).join("\n") };
    };
    return { recall, registry, tool, host };
}

/** A compacted session with one short-named tool output per text. */
function outputs(t: TestContext, ...texts: string[]): Outputs {
    const session: TestSession = createSession(t);
    session.user("go");
    const results: string[] = texts.map((text: string, index: number): string => session.tool("read", { path: `f${index}` }, text).result);
    compacted(session);
    return { session, results, archive: buildArchive(session.entries()).text };
}

const range: (line: number) => string = (line: number): string => `archive L${line}–${line}`;
const bodies: (result: RecallResult) => string[] = ({ details }: RecallResult): string[] => details.passages.map(({ id }: { id: string; archive: [number, number] }): string => id);

test("the tool takes 1 to 10 questions and tells the agent when to use it", (t: TestContext): void => {
    const { tool }: Setup = setup(createSession(t));
    const { questions }: { questions: TArray<TString> & { minItems?: number; maxItems?: number } } = tool.parameters.properties;
    assert.deepEqual([questions.minItems, questions.maxItems, questions.items.type], [1, 10, "string"]);
    assert.deepEqual(tool.parameters.required, ["questions"]);
    assert.match(tool.description, /cut from your context/);
    assert.match(tool.description, /call recall before rereading files or guessing/);
    assert.match((tool.promptGuidelines ?? []).join("\n"), /call recall before rereading files or guessing/);
});

test("wrong or blank questions are rejected without a request", async (t: TestContext): Promise<void> => {
    const { recall, registry }: Setup = setup(outputs(t, "ALPHA").session);
    for (const questions of [[], [" "], ["ok", ""], Array(11).fill("q")]) await assert.rejects(recall(questions), { message: "questions must hold 1 to 10 nonblank strings" });
    assert.equal(registry.requests.length, 0);
});

test("only passages with a probability of at least 0.2 are returned, with their archive lines", async (t: TestContext): Promise<void> => {
    const { session, results, archive }: Outputs = outputs(t, "ALPHA result", "BETA result");
    const { recall }: Setup = setup(session, { scores: { [results[0]]: { q1: 0.2 }, [results[1]]: { q1: 0.19 } } });
    const result: RecallResult = await recall(["What is alpha?"]);
    const line: number = lineOf(archive, "ALPHA");
    assert.equal(result.text, `[output ${results[0]} of read {"path":"f0"}; ${range(line)}]\nALPHA result`);
    assert.deepEqual(result.details, { archive: session.archiveFile, passages: [{ id: `${results[0]}.1`, archive: [line, line] }] });
    assert.equal(readFileSync(session.archiveFile, "utf8"), archive);
});

test("at most 3 passages per question are returned, oldest first", async (t: TestContext): Promise<void> => {
    const texts: string[] = ["one", "two", "three", "four", "five"];
    const { session, results, archive }: Outputs = outputs(t, ...texts);
    const scores: Scores = Object.fromEntries([0.5, 0.9, 0.3, 0.8, 0.7].map((q1: number, index: number): [string, { q1: number }] => [results[index], { q1 }]));
    const result: RecallResult = await setup(session, { scores }).recall(["q"]);
    const kept: number[] = [1, 3, 4];
    assert.deepEqual(bodies(result), kept.map((index: number): string => `${results[index]}.1`));
    const archived: string[] = archive.split("\n");
    assert.equal(result.text, kept.map((index: number): string => {
        const line: number = archived.indexOf(texts[index]) + 1;
        return `[output ${results[index]} of read {"path":"f${index}"}; ${range(line)}]\n${texts[index]}`;
    }).join("\n\n"));
});

test("pieces that share an archive line are returned in text order, not by probability", async (t: TestContext): Promise<void> => {
    const long: string = "A".repeat(2_000) + "B".repeat(2_000) + "C".repeat(1_000);
    const fill: Record<string, (session: TestSession) => unknown> = {
        input: (session: TestSession): ToolIds => session.tool("write", { content: long }, "ok"),
        message: (session: TestSession): string => session.user(long),
        edit: (session: TestSession): string => session.edit(session.tool("read", {}, "OLD").result, long),
    };
    for (const [kind, add] of Object.entries(fill)) {
        const session: TestSession = createSession(t);
        add(session);
        compacted(session);
        // The first question selects the last piece, the last question the first one.
        let piece: number = 0;
        const decide: Decide = ({ instructions }: ClassifierChoiceQuestion): LabelScores => (instructions.includes("its lines 1–1") ? { [`q${3 - piece++}`]: 0.9 } : { none: 1 });
        const { details, text }: RecallResult = await setup(session, { decide }).recall(["one", "two", "three"]);
        assert.equal(details.passages.length, 3, kind);
        assert.equal(new Set(details.passages.map(({ archive: [line] }: { id: string; archive: [number, number] }): number => line)).size, 1, "all pieces share their archive line");
        assert.deepEqual(details.passages.map(({ id }: { id: string; archive: [number, number] }): string | undefined => id.at(-1)), ["1", "2", "3"], kind);
        assert.ok(text.indexOf("AAA") < text.indexOf("BBB") && text.indexOf("BBB") < text.indexOf("CCC"), kind);
    }
});

test("passages, labels and scoring requests never hold half a surrogate pair", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    // Different characters, because equal pieces count as duplicates.
    const message: string = `x${"😀".repeat(1_000)}${"😁".repeat(1_000)}${"😂".repeat(1_000)}`;
    session.user(message);
    session.tool("write", { pp: "😀".repeat(100) }, "RESULT");
    compacted(session);
    let piece: number = 0;
    const decide: Decide = ({ instructions }: ClassifierChoiceQuestion): LabelScores => {
        if (instructions.includes("the user's message")) return { [`q${++piece}`]: 0.9 };
        return instructions.includes("Judge output") ? { q5: 0.9 } : { none: 1 };
    };
    const { recall, registry }: Setup = setup(session, { decide });
    const { text }: RecallResult = await recall(Array(5).fill(`x${"😀".repeat(200)}`));
    const texts: string[] = text.split("\n\n").map((block: string): string => block.split("\n")[1]);
    assert.deepEqual([texts.slice(0, 4).join(""), texts[4]], [message, "RESULT"]);
    assert.ok(text.includes(` of write ${JSON.stringify({ pp: "😀".repeat(100) }).slice(0, 159)}; archive`));
    assert.ok(text.isWellFormed());
    for (const { state, questions } of registry.requests) {
        assert.ok(state.isWellFormed());
        for (const { instructions, criteria } of Object.values(questions)) {
            for (const part of [instructions, ...Object.values(criteria)]) assert.ok(part.isWellFormed());
        }
    }
});

test("the best passage is whole beyond the space and only skipped passages of the top 3 are listed", async (t: TestContext): Promise<void> => {
    const { session, results, archive }: Outputs = outputs(t, "A".repeat(2_950), "B".repeat(500), "C".repeat(500), "D".repeat(500));
    const scores: Scores = Object.fromEntries([0.9, 0.8, 0.7, 0.6].map((q1: number, index: number): [string, { q1: number }] => [results[index], { q1 }]));
    const result: RecallResult = await setup(session, { scores }).recall(["q"]);
    assert.deepEqual(bodies(result), [`${results[0]}.1`]);
    assert.ok(result.text.includes("A".repeat(2_950)));
    const skipped: string[] = ["BBB", "CCC"].map((text: string): number => lineOf(archive, text)).map((line: number): string => `L${line}–${line}`);
    assert.ok(result.text.endsWith(`\n\nAlso relevant but not returned for space: archive ${skipped.join(", ")}.`));
});

test("a passage that does not fit is skipped and the next ranks are tried", async (t: TestContext): Promise<void> => {
    const { session, results, archive }: Outputs = outputs(t, "A".repeat(2_000), "B".repeat(1_500), "C".repeat(200), "D".repeat(200));
    const scores: Scores = Object.fromEntries([0.9, 0.8, 0.7, 0.6].map((q1: number, index: number): [string, { q1: number }] => [results[index], { q1 }]));
    const result: RecallResult = await setup(session, { scores }).recall(["q"]);
    assert.deepEqual(bodies(result), [0, 2, 3].map((index: number): string => `${results[index]}.1`));
    assert.ok(!result.text.includes("BB"), "a passage is never shortened");
    assert.ok(result.text.endsWith(`not returned for space: ${range(lineOf(archive, "BBB"))}.`));
});

test("skipped ranges are listed once and leave out passages returned for another question", async (t: TestContext): Promise<void> => {
    const { session, results, archive }: Outputs = outputs(t, "A".repeat(2_950), "B".repeat(500), "C".repeat(2_900));
    const scores: Scores = { [results[0]]: { q1: 0.6 }, [results[1]]: { q1: 0.4, q2: 0.6 }, [results[2]]: { q1: 0.3, q2: 0.3 } };
    const result: RecallResult = await setup(session, { scores }).recall(["one", "two"]);
    assert.deepEqual(bodies(result), [0, 1].map((index: number): string => `${results[index]}.1`));
    assert.ok(result.text.endsWith(`\n\nAlso relevant but not returned for space: ${range(lineOf(archive, "CCC"))}.`));
});

test("distinct skipped pieces of a replacement list the original range once", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    const best: ToolIds = session.tool("read", { path: "first" }, "A".repeat(2_500));
    const edited: ToolIds = session.tool("read", { path: "next" }, "OLD ONE\nOLD TWO");
    session.edit(edited.result, lines(40, "NEW"));
    compacted(session);
    const scores: Scores = { [best.result]: { q1: 1 }, "001 NEW": { q1: 0.8 }, "021 NEW": { q1: 0.7 } };
    const { recall, registry }: Setup = setup(session, { scores });
    const result: RecallResult = await recall(["q"]);
    const asked: string[] = registry.requests.flatMap(({ questions }: RecordedRequest): string[] => Object.values(questions).map(({ instructions }: ClassifierChoiceQuestion): string => instructions));
    for (const marker of ["001 NEW", "021 NEW"]) assert.equal(asked.filter((text: string): boolean => text.includes(marker)).length, 1);
    const start: number = lineOf(readFileSync(session.archiveFile, "utf8"), `[output ${edited.result}]`);
    assert.deepEqual(bodies(result), [`${best.result}.1`]);
    assert.ok(result.text.endsWith(`\n\nAlso relevant but not returned for space: archive L${start}–${start + 2}.`));
});

test("a passage already selected for another question costs nothing", async (t: TestContext): Promise<void> => {
    const texts: string[] = ["A".repeat(2_000), "B".repeat(200), "C".repeat(200), "D".repeat(100), "E".repeat(2_000), "F".repeat(200), "G".repeat(100)];
    const { session, results }: Outputs = outputs(t, ...texts);
    const probabilities: LabelScores[] = [{ q1: 1, q2: 1 }, { q1: 0.9 }, { q1: 0.8 }, { q1: 0.7 }, { q2: 0.9 }, { q2: 0.8 }, { q2: 0.7 }];
    const scores: Scores = Object.fromEntries(results.map((id: string, index: number): [string, Record<string, number>] => [id, probabilities[index]]));
    const result: RecallResult = await setup(session, { scores }).recall(["one", "two"]);
    const kept: number[] = [0, 1, 2, 4, 5];
    assert.deepEqual(bodies(result), kept.map((index: number): string => `${results[index]}.1`));
    assert.deepEqual(result.text.split("\n\n").map((block: string): string => block.split("\n")[1]), kept.map((index: number): string => texts[index]));
});

test("text that is already in the context is not returned", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user([{ type: "text", text: "Look at this picture." }, image]);
    session.tool("read", { path: "a" }, "an output in the context", { text: "Reading the file." });
    session.bash("npm test", "failed", { exitCode: 2, truncated: true, fullOutputPath: "/tmp/full.log" });
    session.custom("notes", "a note from an extension");
    session.manager.branchWithSummary(session.manager.getLeafId(), "Tried a patch.");
    const everything: { decide: () => { q1: number } } = { decide: (): { q1: number } => ({ q1: 1 }) };
    assert.equal((await setup(session, everything).recall(["anything?"])).text, NOTHING);
    compacted(session);
    session.tool("read", { path: "b" }, "a kept output");
    const { text }: RecallResult = await setup(session, everything).recall(["anything?"]);
    assert.ok(text !== NOTHING && !text.includes("a kept output"));
});

test("inputs and outputs of earlier recalls are neither asked about nor sent", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    const original: ToolIds = session.tool("read", { path: "a" }, "ALPHA result");
    session.tool("recall", { questions: ["EARLIER question"] }, "[EARLIER label]\nALPHA result", { text: "Asking the archive." });
    compacted(session);
    const { recall, registry }: Setup = setup(session, { decide: ({ instructions }: ClassifierChoiceQuestion): LabelScores => (instructions.includes("Judge output") ? { q1: 1 } : { none: 1 }) });
    assert.deepEqual(bodies(await recall(["What is alpha?"])), [`${original.result}.1`]);
    for (const { state, questions } of registry.requests) {
        assert.ok(!state.includes("EARLIER") && !JSON.stringify(questions).includes("of recall"));
        assert.ok(state.includes("Asking the archive."), "the assistant's text beside the call stays");
    }
});

test("a passage that an earlier recall brought back into the context is not returned again", async (t: TestContext): Promise<void> => {
    const { session, results }: Outputs = outputs(t, "ALPHA result", "BETA result");
    const { recall }: Setup = setup(session, { scores: { [results[0]]: { q1: 0.9 }, [results[1]]: { q1: 0.8 } } });
    const first: RecallResult = await recall(["q"]);
    assert.deepEqual(bodies(first), results.map((id: string): string => `${id}.1`));
    session.tool("recall", { questions: ["q"] }, first.text.split("\n\n")[0]);
    assert.deepEqual(bodies(await recall(["q"])), [`${results[1]}.1`]);
});

test("of passages with the same text only the newest is asked about, and it takes one place", async (t: TestContext): Promise<void> => {
    const { session, results }: Outputs = outputs(t, "SAME", "SAME", "second", "SAME", "third");
    const scores: Scores = Object.fromEntries([1, 1, 0.5, 0.9, 0.4].map((q1: number, index: number): [string, { q1: number }] => [results[index], { q1 }]));
    const { recall, registry }: Setup = setup(session, { scores });
    assert.deepEqual(bodies(await recall(["q"])), [2, 3, 4].map((index: number): string => `${results[index]}.1`));
    const asked: string[] = registry.requests.flatMap(({ questions }: RecordedRequest): string[] => Object.keys(questions));
    assert.deepEqual(results.map((id: string): boolean => asked.includes(`${id}.1`)), [false, false, true, true, true]);
});

test("every part of a long output can be returned, also the middle of an excerpt", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    const long: string = lines(60, "LONG");
    const { result }: ToolIds = session.tool("read", { path: "a" }, long);
    const excerpt: string = "H".repeat(300) + "MIDDLE".repeat(100) + "T".repeat(300);
    const shortened: string = session.tool("read", { path: "b" }, excerpt).result;
    compacted(session, `${"H".repeat(300)}\n[… lines 1–1 omitted …]\n${"T".repeat(300)}`);
    const archive: string = buildArchive(session.entries()).text;
    const scores: Scores = { [`${result}.3`]: { q1: 0.9 }, "041 LONG": { q1: 0.9 }, [shortened]: { q2: 0.8 } };
    const answer: RecallResult = await setup(session, { scores }).recall(["one", "two"]);
    assert.deepEqual(bodies(answer), [`${result}.3`, `${shortened}.1`]);
    assert.ok(answer.text.includes(`, its lines 41–60; archive L${lineOf(archive, "041 LONG")}–${lineOf(archive, "060 LONG")}]\n${lines(20, "LONG", 41)}`));
    assert.ok(answer.text.includes(excerpt));
});

test("later parts of long messages and tool inputs can be returned", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    const user: string = session.user(lines(60, "SPLIT"));
    const args: { content: string } = { content: "A".repeat(2_000) + "B".repeat(2_000) + "C".repeat(2_000) };
    const write: ToolIds = session.tool("write", args, "ok");
    compacted(session);
    const archive: string = buildArchive(session.entries()).text;
    const { text }: RecallResult = await setup(session, { scores: { "021 SPLIT": { q1: 0.9 }, AAAB: { q2: 0.9 } } }).recall(["one", "two"]);
    const first: number = lineOf(archive, "021 SPLIT");
    assert.ok(text.includes(`[the user's message ${user}, its lines 21–40; archive L${first}–${first + 19}]\n${lines(20, "SPLIT", 21)}`));
    assert.ok(text.includes(`[input of tool call ${write.call}, write`));
    assert.ok(text.includes(JSON.stringify(args).slice(2_000, 4_000)));
});

test("only the active branch without harness lines is searched", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    const start: string = session.user("go");
    session.tool("read", { path: "a" }, "FOREIGN output");
    session.manager.branch(start);
    session.custom("harness", "HARNESSLINE");
    session.tool("read", { path: "b" }, "ACTIVE output");
    compacted(session);
    const { recall, registry }: Setup = setup(session, { decide: (): { q1: number } => ({ q1: 1 }) });
    const { text }: RecallResult = await recall(["q"]);
    assert.ok(text.includes("ACTIVE output"));
    for (const hidden of ["FOREIGN", "HARNESSLINE"]) {
        assert.ok(!text.includes(hidden));
        for (const { state } of registry.requests) assert.ok(!state.includes(hidden));
        assert.ok(readFileSync(session.archiveFile, "utf8").includes(hidden));
    }
});

test("removed content is not returned and replaced content only in its replaced form", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const removed: ToolIds = session.tool("read", { path: "a" }, "REMOVED");
    const replaced: ToolIds = session.tool("read", { path: "b" }, "ORIGINAL one\nORIGINAL two");
    session.edit(removed.result, null);
    session.edit(replaced.result, "REPLACED");
    compacted(session);
    const archive: string = buildArchive(session.entries()).text;
    const { recall, registry }: Setup = setup(session, { scores: { [removed.result]: { q1: 0.9 }, [replaced.result]: { q1: 0.9 } } });
    const { text }: RecallResult = await recall(["q"]);
    const start: number = lineOf(archive, `[output ${replaced.result}]`);
    assert.match(text, new RegExp(`^\\[output ${replaced.result}@[0-9a-f]{12} of read \\{"path":"b"\\}; archive L${start}–${start + 2}\\]\\nREPLACED$`));
    for (const { state } of registry.requests) assert.ok(!state.includes("REMOVED") && !state.includes("ORIGINAL"));
});

test("an output label previews at most 160 characters of the visible call only", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    session.user("go");
    const long: ToolIds = session.tool("read", { path: `LONGPATH${"p".repeat(300)}` }, "FIRST output");
    const edited: ToolIds = session.tool("read", { path: "OLDPATH" }, "SECOND output");
    const removed: ToolIds = session.tool("read", { path: "GONEPATH" }, "THIRD output");
    const missing: string = session.result("missing", "read", "FOURTH output");
    session.edit(edited.assistant, [{ type: "toolCall", id: edited.callId, name: "read", arguments: { path: "NEWPATH" } }]);
    session.edit(removed.assistant, null);
    compacted(session);
    const scores: Scores = Object.fromEntries([long, edited, removed].map(({ result }: ToolIds): [string, { q1: number }] => [result, { q1: 0.9 }]));
    scores[missing] = { q2: 1 };
    const { text }: RecallResult = await setup(session, { scores }).recall(["q", "other"]);
    const preview: string = JSON.stringify({ path: `LONGPATH${"p".repeat(300)}` }).slice(0, 160);
    const labels: string[] = text.split("\n\n").map((block: string): string => block.split("; archive ")[0]);
    assert.deepEqual(labels, [
        `[output ${long.result} of read ${preview}`,
        `[output ${edited.result} of read {"path":"NEWPATH"}`,
        `[output ${removed.result} of read`,
        `[output ${missing} of read`,
    ]);
    assert.deepEqual(text.split("\n\n").map((block: string): string => block.split("\n")[1]), ["FIRST output", "SECOND output", "THIRD output", "FOURTH output"]);
});

test("every request holds the full questions and the evidence of the passages it asks about", async (t: TestContext): Promise<void> => {
    const texts: string[] = Array.from({ length: 12 }, (_: unknown, index: number): string => `${index}: `.padEnd(1_900, "x"));
    const { session, results }: Outputs = outputs(t, ...texts);
    const questions: string[] = [`FIRST ${"long question ".repeat(100)}end`, "SECOND question"];
    const { recall, registry }: Setup = setup(session, { window: 8_000 });
    assert.equal((await recall(questions)).text, NOTHING);
    assert.ok(registry.requests.length > 1);
    const asked: Set<number> = new Set();
    for (const request of registry.requests) {
        for (const question of questions) assert.ok(request.state.includes(question));
        for (const { instructions, criteria } of Object.values(request.questions)) {
            assert.deepEqual(Object.keys(criteria), ["q1", "q2", "none"]);
            const index: number = results.findIndex((id: string): boolean => instructions.includes(id));
            if (index < 0) continue;
            asked.add(index);
            assert.ok(request.state.includes(texts[index]));
        }
    }
    assert.equal(asked.size, texts.length);
});

test("a passage without a valid answer is not returned", async (t: TestContext): Promise<void> => {
    const { session, results }: Outputs = outputs(t, ...Array.from({ length: 10 }, (_: unknown, index: number): string => `RESULT ${index}`));
    const { recall }: Setup = setup(session, {
        classify(model: DecisionModel, { questions }: TestClassifierContext): ClassifierResult {
            const given: Record<string, ClassifierAnswer> = answers(questions, byMarker({ [results[0]]: { q1: 0.9 }, [results[1]]: { q1: 0.5 } }));
            delete given[`${results[0]}.1`];
            return resultOf(model, given);
        },
    });
    assert.deepEqual(bodies(await recall(["q"])), [`${results[1]}.1`]);
});

test("a failed request names the archive", async (t: TestContext): Promise<void> => {
    const { session }: Outputs = outputs(t, "ALPHA");
    const { recall, registry }: Setup = setup(session, { classify: (model: DecisionModel): ClassifierResult => resultOf(model, {}, { stopReason: "error", errorMessage: "HTTP 429" }) });
    await assert.rejects(recall(["q"]), { message: `recall failed: HTTP 429. The full session text is in ${session.archiveFile}; read it by line number.` });
    assert.equal(registry.requests.length, 1);
});

test("the usage of successful and failed calls is recorded for the decision model", async (t: TestContext): Promise<void> => {
    const usage: Usage = usageOf({ input: 100, cost: 0.25 });
    const failure: Partial<ClassifierResult> = { stopReason: "error", errorMessage: "HTTP 429" };
    for (const overrides of [{}, failure]) {
        const { recall, host }: Setup = setup(outputs(t, "ALPHA").session, {
            classify: (model: DecisionModel, { questions }: TestClassifierContext): ClassifierResult => resultOf(model, answers(questions, (): { q1: number } => ({ q1: 1 })), { usage, ...overrides }),
        });
        if (overrides.stopReason) await assert.rejects(recall(["q"]), /HTTP 429/);
        else assert.match((await recall(["q"])).text, /ALPHA/);
        assert.deepEqual(host.usages, [{ kind: "recall", provider: "openrouter", model: DECISION_MODEL, usage }]);
    }
});

test("a failed recall batch returns no partial passages and cancels stalled requests immediately", async (t: TestContext): Promise<void> => {
    const { session }: Outputs = outputs(t, lines(3_000, "BATCH"));
    const batch: PartialBatch = partialBatch(t, { q1: 1 });
    const { recall }: Setup = setup(session, { window: 8_000, registry: batch.registry });
    await assert.rejects(promptly(recall(["q"])), (error: Error): boolean => {
        assert.equal(error.message, `recall failed: ${batch.reason}. The full session text is in ${session.archiveFile}; read it by line number.`);
        return true;
    });
    await batch.checkCancellation();
});

test("a failed archive write is an error with its reason", async (t: TestContext): Promise<void> => {
    const { session }: Outputs = outputs(t, "ALPHA");
    writeFileSync(session.archiveDir, "a file blocks the directory");
    const { recall, registry }: Setup = setup(session);
    await assert.rejects(recall(["q"]), /recall could not write the archive: ./);
    assert.equal(registry.requests.length, 0);
});

test("a --no-session session has no archive to ask", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t, { persisted: false });
    session.user("go");
    const { recall, registry }: Setup = setup(session);
    await assert.rejects(recall(["q"]), { message: "recall has no archive: this session is not saved (--no-session)." });
    assert.equal(registry.requests.length, 0);
    assert.equal(hasArchive(session), false);
});

test("a cancelled call ends with the reason of its signal", async (t: TestContext): Promise<void> => {
    const { recall }: Setup = setup(outputs(t, "ALPHA").session, { classify: (): Promise<ClassifierResult> => new Promise<ClassifierResult>((): void => {}) });
    const controller: AbortController = new AbortController();
    const rejected: Promise<void> = assert.rejects(recall(["q"], controller.signal), (error: unknown): boolean => error === controller.signal.reason);
    await settle();
    controller.abort(new Error("cancelled by the user"));
    await rejected;
});

test("recall consumes previews by ID even when parallel results arrive in reverse order", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    const calls: ToolCall[] = ["a", "b"].map((id: string): ToolCall => ({ type: "toolCall", id, name: "read", arguments: { path: id } }));
    session.assistant(calls);
    const b: string = session.result("b", "read", "second");
    const a: string = session.result("a", "read", "first");
    const removed: string = session.assistant(calls.slice(0, 1));
    const orphan: string = session.result("a", "read", "orphan");
    session.edit(removed, null);
    const { recall, registry }: Setup = setup(compacted(session), { decide: ({ instructions }: ClassifierChoiceQuestion): LabelScores => instructions.includes("Judge output") ? { q1: 1 } : { none: 1 } });
    const { text }: RecallResult = await recall(["what happened?"]);
    const request: RecordedRequest = registry.requests[0];
    for (const visible of [text, request.state, Object.values(request.questions).map(({ instructions }: ClassifierChoiceQuestion): string => instructions).join("\n")]) {
        assert.ok(visible.includes(`output ${a} of read {"path":"a"}`));
        assert.ok(visible.includes(`output ${b} of read {"path":"b"}`));
        assert.ok(visible.includes(`output ${orphan} of read`) && !visible.includes(`output ${orphan} of read {`));
    }
});

test("scoring IDs distinguish same-line passages with identical prefixes without changing returned labels", async (t: TestContext): Promise<void> => {
    const session: TestSession = createSession(t);
    const first: string = "x".repeat(1_999) + "A";
    const second: string = "x".repeat(1_999) + "B";
    const entry: string = session.user(first + second);
    const { recall, registry }: Setup = setup(compacted(session), { decide: ({ instructions }: ClassifierChoiceQuestion): LabelScores => instructions.includes(`[passage ${entry}.2]`) ? { q1: 1 } : { none: 1 } });
    const result: RecallResult = await recall(["which ends in B?"]);
    const [{ questions, state }]: RecordedRequest[] = registry.requests;
    const pieces: [string, string][] = [[`${entry}.1`, first], [`${entry}.2`, second]];
    for (const [id, evidence] of pieces) {
        assert.ok(questions[id].instructions.includes(`[passage ${id}]`));
        assert.ok(state.includes(`[passage ${id}] [the user's message ${entry}, its lines 1–1]\n${evidence}`));
    }
    assert.equal(result.text, `[the user's message ${entry}, its lines 1–1; archive L1–1]\n${second}`);
});

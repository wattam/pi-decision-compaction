import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test, { type TestContext } from "node:test";
import { bashResultBody, messageChars, pieces, readBranch, systemChars, type AgentMessage, type Item, type Part, type Transcript } from "../transcript.ts";
import { createSession, image, lines, spaceOf, type TestSession, type ToolIds } from "./helpers.ts";

type TranscriptEntry = Transcript["entries"][number];
type BashMessage = Parameters<typeof bashResultBody>[0];

function itemsOf(transcript: Transcript, entryId: string): Item[] {
    const found: TranscriptEntry | undefined = transcript.entries.find(({ entry }: TranscriptEntry): boolean => entry.id === entryId);
    assert.ok(found);
    return found.items;
}

test("a body of up to 3,000 characters is one piece", (): void => {
    assert.deepEqual(pieces("x".repeat(3_000), 2_000), [{ from: 0, to: 3_000, lines: [1, 1] }]);
    assert.deepEqual(pieces("one\ntwo\n", 2_000), [{ from: 0, to: 8, lines: [1, 2] }]);
});

test("longer bodies are cut at line ends, and a longer line at the piece size", (): void => {
    assert.deepEqual(pieces(lines(60, "A"), 2_000), [
        { from: 0, to: 2_000, lines: [1, 20] },
        { from: 2_000, to: 4_000, lines: [21, 40] },
        { from: 4_000, to: 5_999, lines: [41, 60] },
    ]);
    assert.deepEqual(pieces("x".repeat(5_000), 2_000).map(({ from, to }: { from: number; to: number; lines: [number, number] }): number[] => [from, to]), [[0, 2_000], [2_000, 4_000], [4_000, 5_000]]);
});

test("pieces keep surrogate pairs whole, always move on and join to the exact body", (): void => {
    const bodies: string[] = ["😀".repeat(3_000), `x${"😀".repeat(3_000)}`, `x${"😀".repeat(1_500)}\n${"y😀".repeat(1_500)}\nend`];
    for (const body of bodies) {
        for (const size of [1, 2, 3, 7, 1_999, 2_000]) {
            const parts: { from: number; to: number; lines: [number, number] }[] = pieces(body, size);
            assert.ok(parts.length > 1);
            assert.equal(parts.map(({ from, to }: { from: number; to: number; lines: [number, number] }): string => body.slice(from, to)).join(""), body);
            for (const { from, to } of parts) assert.ok(to > from && body.slice(from, to).isWellFormed());
        }
    }
    assert.deepEqual(pieces(bodies[1], 2_000).map(({ from, to }: { from: number; to: number; lines: [number, number] }): number[] => [from, to]), [[0, 1_999], [1_999, 3_999], [3_999, 5_999], [5_999, 6_001]]);
});

test("entries become items with their text, without thinking, image data or !! commands", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const user: string = session.user([{ type: "text", text: "Look at this" }, image]);
    const picture: string = session.user([image]);
    const assistant: string = session.assistant([
        { type: "thinking", thinking: "SECRET THOUGHT" }, { type: "text", text: "On it." }, { type: "toolCall", id: "c", name: "read", arguments: { path: "a" } },
    ]);
    const output: string = session.result("c", "read", "one\ntwo\n");
    const long: ToolIds = session.tool("grep", { pattern: "x" }, "found");
    const status: string = session.custom("harness", "[harness] status");
    const bash: string = session.bash("npm test", "failed", { exitCode: 2, truncated: true, fullOutputPath: "/tmp/full.log" });
    session.bash("cat secret", "HIDDEN OUTPUT", { excludeFromContext: true });
    session.assistant([{ type: "thinking", thinking: "SECRET THOUGHT" }]);
    session.custom("other", " ");
    session.manager.appendCompaction("EARLIER SUMMARY", user, 10);
    session.manager.appendModelChange("fixture", "chat");
    const summary: string = session.manager.branchWithSummary(session.manager.getLeafId(), "Tried a patch.");
    const items: Item[] = readBranch(session.branch()).entries.flatMap((entry: TranscriptEntry): Item[] => entry.items);
    assert.deepEqual(items.map((item: Item): (string | undefined)[] => [item.kind, item.id, item.toolName, item.body]), [
        ["user", user, undefined, "Look at this\n[image omitted]"],
        ["user", picture, undefined, "[image omitted]"],
        ["text", assistant, undefined, "On it."],
        ["call", `${assistant}.c1`, "read", '{"path":"a"}'],
        ["result", output, "read", "one\ntwo\n"],
        ["call", long.call, "grep", '{"pattern":"x"}'],
        ["result", long.result, "grep", "found"],
        ["extension", status, undefined, "[harness] status"],
        ["call", `${bash}.c1`, "user_bash", '{"command":"npm test"}'],
        ["result", bash, "user_bash", "failed\nCommand exited with code 2\n[Output truncated. Full output: /tmp/full.log]"],
        ["branch", summary, undefined, "Tried a patch."],
    ]);
});

test("! command output keeps Pi's cancellation, exit-code and truncation notes", (): void => {
    const body: (extra: Partial<BashMessage>) => string = (extra: Partial<BashMessage>): string => bashResultBody({
        role: "bashExecution", command: "x", output: "out", exitCode: 0, cancelled: false, truncated: false, timestamp: 1, ...extra,
    });
    assert.equal(body({}), "out");
    assert.equal(body({ output: "" }), "");
    assert.equal(body({ cancelled: true, exitCode: 1 }), "out\n(command cancelled)");
    assert.equal(body({ exitCode: 3 }), "out\nCommand exited with code 3");
    assert.equal(body({ truncated: true }), "out\n[Output truncated]");
    assert.equal(body({ truncated: true, fullOutputError: "disk full" }), "out\n[Output truncated. Could not save the full output: disk full]");
});

test("messages, tool inputs and outputs have numbered parts that join to their body", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const body: string = lines(60, "PART");
    const input: { content: string } = { content: "w".repeat(5_000) };
    session.user(body);
    session.assistant([{ type: "text", text: body }, { type: "toolCall", id: "c", name: "write", arguments: input }]);
    session.result("c", "write", body);
    session.custom("notes", body);
    session.manager.branchWithSummary(session.manager.getLeafId(), body);
    const items: Item[] = readBranch(session.branch()).entries.flatMap((entry: TranscriptEntry): Item[] => entry.items);
    assert.deepEqual(items.map(({ kind }: Item): Item["kind"] => kind), ["user", "text", "call", "result", "extension", "branch"]);
    for (const item of items) {
        assert.deepEqual(item.parts.map(({ id }: Part): string => id), [1, 2, 3].map((n: number): string => `${item.id}.${n}`));
        assert.equal(item.parts.map(({ from, to }: Part): string => item.body.slice(from, to)).join(""), item.body);
        assert.deepEqual(item.parts.map((part: Part): [number, number] => part.lines), item.kind === "call" ? [[1, 1], [1, 1], [1, 1]] : [[1, 20], [21, 40], [41, 60]]);
    }
});

test("saved and draft edits remove or replace content, and the last edit wins", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const removed: string = session.user("REMOVED");
    const { assistant, result }: ToolIds = session.tool("read", { path: "a" }, "ORIGINAL", { text: "Reading." });
    const plain: string = session.user("untouched");
    session.edit(removed, null);
    session.edit(result, "SAVED");
    const saved: Transcript = readBranch(session.branch());
    assert.deepEqual(itemsOf(saved, removed), []);
    assert.equal(itemsOf(saved, result)[0].body, "SAVED");
    assert.deepEqual(itemsOf(saved, plain).map(({ id, body }: Item): string[] => [id, body]), [[plain, "untouched"]]);
    const drafted: Transcript = readBranch(session.branch(), [
        { type: "context_edit", targetId: result, replacement: { content: "DRAFT" } }, { type: "context_edit", targetId: assistant, replacement: null },
    ]);
    assert.equal(itemsOf(drafted, result)[0].body, "DRAFT");
    assert.deepEqual(itemsOf(drafted, assistant), []);
});

test("replacements get IDs from their content and keep the ID of their entry", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const { result }: ToolIds = session.tool("read", { path: "a" }, "ORIGINAL\nsecond line");
    const empty: string = session.assistant([{ type: "thinking", thinking: "hm" }]);
    const draft: (targetId: string, content: string) => Transcript = (targetId: string, content: string): Transcript => readBranch(session.branch(), [{ type: "context_edit", targetId, replacement: { content } }]);
    const hash: string = createHash("sha256").update(JSON.stringify([{ type: "text", text: lines(40, "NEW") }]), "utf8").digest("hex").slice(0, 12);
    const [item]: Item[] = itemsOf(draft(result, lines(40, "NEW")), result);
    assert.equal(item.id, `${result}@${hash}`);
    assert.equal(item.entryId, result);
    assert.deepEqual(item.parts.map(({ id }: Part): string => id), [`${result}@${hash}.1`, `${result}@${hash}.2`]);
    assert.notEqual(itemsOf(draft(result, "OTHER"), result)[0].id, item.id);
    session.edit(result, lines(40, "NEW"));
    assert.equal(itemsOf(readBranch(session.branch()), result)[0].id, item.id);
    assert.equal(itemsOf(draft(empty, "Now visible."), empty)[0].body, "Now visible.");
});

test("only the active branch is read and harness lines are hidden", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const first: string = session.user("first");
    const second: string = session.user("second");
    const foreign: string = session.user("foreign");
    session.manager.branch(second);
    const third: string = session.user("third");
    const status: string = session.custom("harness", "[harness] status");
    const other: string = session.custom("notes", "from an extension");
    const transcript: Transcript = readBranch(session.branch());
    assert.deepEqual(transcript.entries.map(({ entry }: TranscriptEntry): string => entry.id), [first, second, third, status, other]);
    assert.ok(!transcript.entries.some(({ entry }: TranscriptEntry): boolean => entry.id === foreign));
    assert.deepEqual(transcript.entries.filter(({ hidden }: TranscriptEntry): boolean => hidden).map(({ entry }: TranscriptEntry): string => entry.id), [status]);
});

test("an earlier compaction does not replace the original messages", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const first: string = session.user("first");
    const second: string = session.user("second");
    session.manager.appendCompaction("SUMMARY", second, 10);
    const transcript: Transcript = readBranch(session.branch());
    assert.deepEqual(transcript.entries.map(({ entry }: TranscriptEntry): string => entry.id), [first, second]);
});

test("message size counts text, thinking, tool calls, images, ! commands and overhead", (): void => {
    const size: (message: object) => number = (message: object): number => messageChars([message as AgentMessage]);
    const args: { path: string } = { path: "a.ts" };
    assert.equal(size({ role: "user", content: "hello" }), 17);
    assert.equal(size({ role: "user", content: [{ type: "text", text: "hi" }, image, image] }), 2 + 9_000 + 12);
    assert.equal(size({ role: "assistant", content: [{ type: "thinking", thinking: "12345" }, { type: "text", text: "abc" }, { type: "toolCall", id: "c", name: "read", arguments: args }] }), 5 + 3 + 4 + JSON.stringify(args).length + 12);
    assert.equal(size({ role: "toolResult", content: [{ type: "text", text: "out" }] }), 15);
    assert.equal(size({ role: "branchSummary", summary: "left" }), 16);
    const bash: BashMessage = { role: "bashExecution", timestamp: 1, command: "ls", output: "out", exitCode: 1, cancelled: false, truncated: true, fullOutputPath: "/tmp/f" };
    assert.equal(size(bash), '{"command":"ls"}'.length + "out\nCommand exited with code 1\n[Output truncated. Full output: /tmp/f]".length + 12);
    const cases: [Partial<BashMessage>, string][] = [
        [{}, "out\nCommand exited with code 1\n[Output truncated. Full output: /tmp/f]"],
        [{ cancelled: true, truncated: false }, "out\n(command cancelled)"],
        [{ exitCode: 0, fullOutputPath: undefined, fullOutputError: "disk full" }, "out\n[Output truncated. Could not save the full output: disk full]"],
        [{ output: "", exitCode: 0, fullOutputPath: undefined }, "[Output truncated]"],
    ];
    for (const [extra, result] of cases) {
        const message: BashMessage = { ...bash, command: 'echo "x"\nls', ...extra };
        const expected: number = 12 + JSON.stringify({ command: message.command }).length + result.length;
        assert.equal(size(message), expected);
        assert.equal(spaceOf(message), expected);
    }
    assert.equal(size({ ...bash, excludeFromContext: true }), 0);
    assert.equal(size({ role: "system", content: "prompt" }), 0);
    assert.equal(messageChars([{ role: "user", content: "a", timestamp: 1 }, { role: "user", content: "b", timestamp: 1 }]), 26);
});

test("system size counts the text, the sections that are set and the tool definitions", (): void => {
    const tools: { name: string; description: string; parameters: { type: string } }[] = [{ name: "read", description: "Read a file.", parameters: { type: "object" } }];
    assert.equal(systemChars({ role: "system", content: "prompt", sections: { rules: "12345", old: null }, toolsAdded: tools, timestamp: 1 }), 6 + 5 + JSON.stringify(tools).length);
    assert.equal(systemChars({ role: "system", content: "", timestamp: 1 }), 0);
});

test("splitting a long line searches for its end only once", (): void => {
    // An object, so that its `indexOf` can be replaced.
    const body: string = new String("x".repeat(400_000)) as string;
    let searched: number = 0;
    body.indexOf = (needle: string, start: number = 0): number => {
        searched += body.length - start;
        return String.prototype.indexOf.call(body, needle, start);
    };
    assert.equal(pieces(body, 2_000).length, 200);
    assert.ok(searched <= body.length, `${searched} characters searched`);
});

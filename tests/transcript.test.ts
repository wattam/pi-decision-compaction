import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, readdirSync, readFileSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import test, { type TestContext } from "node:test";
import { archivePath, writeArchive } from "../archive.ts";
import { bashResultBody, buildArchive, messageChars, pieces, readBranch, systemChars, type AgentMessage, type Archive, type Item, type Part, type Transcript } from "../transcript.ts";
import { createSession, image, lines, spaceOf, workspace, type TestSession, type ToolIds, type Workspace } from "./helpers.ts";

type TranscriptEntry = Transcript["entries"][number];
type ArchiveRange = [number, number];
type BashMessage = Parameters<typeof bashResultBody>[0];

function itemsOf(transcript: Transcript, entryId: string): Item[] {
    const found: TranscriptEntry | undefined = transcript.entries.find(({ entry }: TranscriptEntry): boolean => entry.id === entryId);
    assert.ok(found);
    return found.items;
}

/** The archived items of an entry that is in the archive. */
function archivedItems(archive: Archive, id: string): Item[] {
    const items: Item[] | undefined = archive.items.get(id);
    assert.ok(items);
    return items;
}

function rangeOf(archive: Archive, id: string): ArchiveRange {
    const range: ArchiveRange | undefined = archive.ranges.get(id);
    assert.ok(range);
    return range;
}

const archived: (archive: Archive, range: ArchiveRange) => string = (archive: Archive, [from, to]: ArchiveRange): string => archive.text.split("\n").slice(from - 1, to).join("\n");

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

test("the archive file keeps every character of a long line of surrogate pairs", (t: TestContext): void => {
    workspace(t);
    const session: TestSession = createSession(t);
    const output: string = `x${"😀".repeat(3_000)}`;
    const { result }: ToolIds = session.tool("read", { path: "a" }, output);
    const archive: Archive = buildArchive(session.entries());
    const written: string[] = readFileSync(writeArchive("pairs", archive.text), "utf8").split("\n");
    const { parts }: Item = archivedItems(archive, result)[0];
    assert.equal(parts.map(({ archive: [line] }: Part): string => written[line - 1]).join(""), output);
});

test("the archive holds the original text without thinking, images, summaries or !! commands", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const user: string = session.user([{ type: "text", text: "Look at this" }, image]);
    const picture: string = session.user([image]);
    const assistant: string = session.assistant([
        { type: "thinking", thinking: "SECRET THOUGHT" }, { type: "text", text: "On it." }, { type: "toolCall", id: "c", name: "read", arguments: { path: "a" } },
    ]);
    const output: string = session.result("c", "read", "one\ntwo\n");
    const long: ToolIds = session.tool("grep", { pattern: "x" }, lines(40, "LONG"));
    const status: string = session.custom("harness", "[harness] status");
    const bash: string = session.bash("npm test", "failed", { exitCode: 2, truncated: true, fullOutputPath: "/tmp/full.log" });
    session.bash("cat secret", "HIDDEN OUTPUT", { excludeFromContext: true });
    const thinking: string = session.assistant([{ type: "thinking", thinking: "SECRET THOUGHT" }]);
    const blank: string = session.custom("other", " ");
    session.manager.appendCompaction("EARLIER SUMMARY", user, 10);
    session.manager.appendModelChange("fixture", "chat");
    const summary: string = session.manager.branchWithSummary(session.manager.getLeafId(), "Tried a patch.");
    assert.equal(buildArchive(session.entries()).text, `${[
        `[user ${user}] Look at this`, "[image omitted]",
        `[user ${picture}] [image omitted]`,
        `[assistant ${assistant}] On it.`,
        `[call ${assistant}.c1] read {"path":"a"}`,
        `[output ${output}] read`, "one", "two",
        `[call ${long.call}] grep {"pattern":"x"}`,
        `[output ${long.result}] grep`, `[part ${long.result}.1]`, lines(20, "LONG"), `[part ${long.result}.2]`, lines(20, "LONG", 21),
        `[extension message ${status}] [harness] status`,
        `[call ${bash}.c1] user_bash {"command":"npm test"}`,
        `[output ${bash}] user_bash`, "failed", "Command exited with code 2", "[Output truncated. Full output: /tmp/full.log]",
        `[empty ${thinking}]`,
        `[empty ${blank}]`,
        `[summary of a left branch ${summary}]`, "Tried a patch.",
    ].join("\n")}\n`);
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

test("archive ranges point at the archived text of entries, items and parts", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const user: string = session.user("first\nsecond");
    const { assistant, result }: ToolIds = session.tool("read", { path: "a" }, lines(60, "RANGE"), { text: "Reading." });
    const archive: Archive = buildArchive(session.entries());
    assert.equal(archived(archive, rangeOf(archive, user)), `[user ${user}] first\nsecond`);
    assert.equal(archived(archive, rangeOf(archive, assistant)), `[assistant ${assistant}] Reading.\n[call ${assistant}.c1] read {"path":"a"}`);
    const [item]: Item[] = archivedItems(archive, result);
    assert.equal(archived(archive, item.archive), archived(archive, rangeOf(archive, result)));
    assert.deepEqual(item.parts.map(({ id }: Part): string => id), [1, 2, 3].map((n: number): string => `${result}.${n}`));
    for (const [index, part] of item.parts.entries()) assert.equal(archived(archive, part.archive), lines(20, "RANGE", 1 + 20 * index));
});

test("messages and tool inputs have parts with their own archive lines", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const body: string = lines(60, "PART");
    const input: { content: string } = { content: "w".repeat(5_000) };
    const user: string = session.user(body);
    const spoken: string = session.assistant([{ type: "text", text: body }, { type: "toolCall", id: "c", name: "write", arguments: input }]);
    const extension: string = session.custom("notes", body);
    const branch: string = session.manager.branchWithSummary(session.manager.getLeafId(), body);
    const archive: Archive = buildArchive(session.entries());
    const kinds: [string, Item["kind"]][] = [[user, "user"], [spoken, "text"], [extension, "extension"], [branch, "branch"]];
    for (const [id, kind] of kinds) {
        const [item]: Item[] = archivedItems(archive, id);
        assert.equal(item.kind, kind);
        assert.deepEqual(item.parts.map((part: Part): string => part.id), [1, 2, 3].map((n: number): string => `${id}.${n}`));
        for (const [index, part] of item.parts.entries()) assert.ok(archived(archive, part.archive).endsWith(lines(20, "PART", 1 + 20 * index)), `${kind} ${part.id}`);
    }
    const call: Item = archivedItems(archive, spoken)[1];
    assert.deepEqual(call.parts.map(({ id, archive: range }: Part): (string | [number, number])[] => [id, range]), [1, 2, 3].map((n: number): (string | [number, number])[] => [`${spoken}.c1.${n}`, call.archive]));
    assert.equal(call.parts.map(({ from, to }: Part): string => call.body.slice(from, to)).join(""), JSON.stringify(input));
});

test("later entries on any branch leave the earlier archive lines unchanged", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const start: string = session.user("start");
    const { result }: ToolIds = session.tool("read", { path: "a" }, "content");
    const before: string = buildArchive(session.entries()).text;
    session.edit(result, "replacement");
    session.user("more");
    const longer: string = buildArchive(session.entries()).text;
    assert.ok(longer.startsWith(before));
    assert.ok(!longer.includes("replacement"));
    session.manager.branch(start);
    session.assistant("other branch");
    const branched: string = buildArchive(session.entries()).text;
    assert.ok(branched.startsWith(longer));
    assert.ok(branched.includes("other branch"));
});

test("saved and draft edits remove or replace content, and the last edit wins", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const removed: string = session.user("REMOVED");
    const { assistant, result }: ToolIds = session.tool("read", { path: "a" }, "ORIGINAL", { text: "Reading." });
    const plain: string = session.user("untouched");
    session.edit(removed, null);
    session.edit(result, "SAVED");
    const archive: Archive = buildArchive(session.entries());
    const saved: Transcript = readBranch(session.branch(), archive);
    assert.deepEqual(itemsOf(saved, removed), []);
    assert.equal(itemsOf(saved, result)[0].body, "SAVED");
    assert.deepEqual(itemsOf(saved, plain).map(({ id, body }: Item): string[] => [id, body]), [[plain, "untouched"]]);
    const drafted: Transcript = readBranch(session.branch(), archive, [
        { type: "context_edit", targetId: result, replacement: { content: "DRAFT" } }, { type: "context_edit", targetId: assistant, replacement: null },
    ]);
    assert.equal(itemsOf(drafted, result)[0].body, "DRAFT");
    assert.deepEqual(itemsOf(drafted, assistant), []);
});

test("replacements get IDs from their content and the archive range of the whole original entry", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const { result }: ToolIds = session.tool("read", { path: "a" }, "ORIGINAL\nsecond line");
    const empty: string = session.assistant([{ type: "thinking", thinking: "hm" }]);
    const archive: Archive = buildArchive(session.entries());
    const draft: (targetId: string, content: string) => Transcript = (targetId: string, content: string): Transcript => readBranch(
        session.branch(), buildArchive(session.entries()), [{ type: "context_edit", targetId, replacement: { content } }],
    );
    const hash: string = createHash("sha256").update(JSON.stringify([{ type: "text", text: lines(40, "NEW") }]), "utf8").digest("hex").slice(0, 12);
    const [item]: Item[] = itemsOf(draft(result, lines(40, "NEW")), result);
    assert.equal(item.id, `${result}@${hash}`);
    assert.deepEqual(item.parts.map(({ id }: Part): string => id), [`${result}@${hash}.1`, `${result}@${hash}.2`]);
    for (const { archive: range } of [item, ...item.parts]) assert.deepEqual(range, rangeOf(archive, result));
    assert.notEqual(itemsOf(draft(result, "OTHER"), result)[0].id, item.id);
    session.edit(result, lines(40, "NEW"));
    assert.equal(itemsOf(readBranch(session.branch(), archive), result)[0].id, item.id);
    const [filled]: Item[] = itemsOf(draft(empty, "Now visible."), empty);
    assert.equal(filled.body, "Now visible.");
    assert.equal(archived(archive, filled.archive), `[empty ${empty}]`);
});

test("only the active branch is read, harness lines are hidden and foreign archive lines separate segments", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const first: string = session.user("first");
    const second: string = session.user("second");
    const foreign: string = session.user("foreign");
    session.manager.branch(second);
    const third: string = session.user("third");
    const status: string = session.custom("harness", "[harness] status");
    const other: string = session.custom("notes", "from an extension");
    const transcript: Transcript = readBranch(session.branch(), buildArchive(session.entries()));
    assert.deepEqual(transcript.entries.map(({ entry }: TranscriptEntry): string => entry.id), [first, second, third, status, other]);
    assert.ok(!transcript.entries.some(({ entry }: TranscriptEntry): boolean => entry.id === foreign));
    const segment: (id: string) => number = (id: string): number => itemsOf(transcript, id)[0].segment;
    assert.equal(segment(first), segment(second));
    assert.notEqual(segment(second), segment(third));
    assert.equal(segment(third), segment(other));
    assert.deepEqual(transcript.entries.filter(({ hidden }: TranscriptEntry): boolean => hidden).map(({ entry }: TranscriptEntry): string => entry.id), [status]);
});

test("branch order never contradicts archive line order across branches and edits", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const start: string = session.user("go");
    session.tool("read", { path: "foreign" }, lines(60, "FOREIGN"));
    session.manager.branch(start);
    const first: ToolIds = session.tool("read", { path: "a" }, lines(60, "FIRST"), { text: "One." });
    const second: ToolIds = session.tool("read", { path: "b" }, "short", { text: "Two." });
    const last: ToolIds = session.tool("read", { path: "c" }, lines(60, "LAST"));
    // Edits are saved after all entries and in reverse order.
    session.edit(second.result, lines(60, "NEW"));
    session.edit(first.assistant, [{ type: "text", text: lines(60, "TEXT") }, { type: "toolCall", id: first.callId, name: "read", arguments: { path: "new" } }]);
    const archive: Archive = buildArchive(session.entries());
    const { entries }: Transcript = readBranch(session.branch(), archive, [{ type: "context_edit", targetId: last.result, replacement: { content: "DRAFT" } }]);
    const filled: TranscriptEntry[] = entries.filter(({ items }: TranscriptEntry): boolean => items.length > 0);
    assert.equal(filled.length, 7);
    let previousEnd: number = 0;
    for (const { entry, items } of filled) {
        const [from, to]: ArchiveRange = rangeOf(archive, entry.id);
        assert.ok(from > previousEnd, "a later entry starts after all lines of an earlier one");
        const starts: number[] = items.flatMap((item: Item): (Item | Part)[] => (item.parts.length > 0 ? item.parts : [item])).map((piece: Item | Part): number => piece.archive[0]);
        assert.deepEqual(starts, [...starts].sort((a: number, b: number): number => a - b));
        assert.ok(starts[0] >= from && starts[starts.length - 1] <= to);
        previousEnd = to;
    }
});

test("an earlier compaction does not replace the original messages", (t: TestContext): void => {
    const session: TestSession = createSession(t);
    const first: string = session.user("first");
    const second: string = session.user("second");
    session.manager.appendCompaction("SUMMARY", second, 10);
    const transcript: Transcript = readBranch(session.branch(), buildArchive(session.entries()));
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

test("the archive file lives in the active agent directory under a safe name", (t: TestContext): void => {
    const { archiveDir }: Workspace = workspace(t);
    assert.equal(archivePath("0199-ab.c_d"), join(archiveDir, "0199-ab.c_d.txt"));
    assert.equal(archivePath("../a b"), join(archiveDir, ".._a_b.txt"));
});

test("the archive file is replaced as a whole and is private on POSIX systems", (t: TestContext): void => {
    const { archiveDir }: Workspace = workspace(t);
    if (process.platform !== "win32") {
        mkdirSync(archiveDir);
        chmodSync(archiveDir, 0o755);
    }
    const path: string = writeArchive("session", "a much longer first version\n");
    assert.equal(writeArchive("session", "second\n"), path);
    assert.equal(dirname(path), archiveDir);
    assert.equal(readFileSync(path, "utf8"), "second\n");
    assert.deepEqual(readdirSync(archiveDir), [basename(path)]);
    if (process.platform !== "win32") {
        assert.equal(statSync(archiveDir).mode & 0o777, 0o700);
        assert.equal(statSync(path).mode & 0o777, 0o600);
    }
});

test("a failed archive write throws and leaves no temporary file", (t: TestContext): void => {
    const { archiveDir }: Workspace = workspace(t);
    mkdirSync(join(archiveDir, "session.txt", "occupied"), { recursive: true });
    assert.throws((): string => writeArchive("session", "text\n"));
    assert.deepEqual(readdirSync(archiveDir), ["session.txt"]);
    workspace(t);
    writeFileSync(dirname(archivePath("session")), "a file blocks the directory");
    assert.throws((): string => writeArchive("session", "text\n"));
    assert.equal(existsSync(archivePath("session")), false);
});

test("archive replacement leaves pre-existing temporary files and symlink targets untouched", (t: TestContext): void => {
    const { archiveDir }: Workspace = workspace(t);
    mkdirSync(archiveDir);
    const stale: string = `${archivePath("session")}.${process.pid}.tmp`;
    writeFileSync(stale, "untouched");
    if (process.platform !== "win32") {
        chmodSync(stale, 0o644);
        symlinkSync(stale, `${archivePath("link")}.${process.pid}.tmp`);
        assert.equal(readFileSync(writeArchive("link", "private"), "utf8"), "private");
        assert.equal(readFileSync(stale, "utf8"), "untouched");
    }
    const path: string = writeArchive("session", "session text");
    assert.equal(readFileSync(path, "utf8"), "session text");
    assert.equal(readFileSync(stale, "utf8"), "untouched");
    if (process.platform !== "win32") assert.equal(statSync(path).mode & 0o777, 0o600);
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

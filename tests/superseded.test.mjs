import assert from "node:assert/strict";
import test from "node:test";
import { supersededParts } from "../superseded.ts";
import { buildArchive, readBranch } from "../transcript.ts";
import { createSession, lines } from "./helpers.mjs";

/** IDs of the superseded parts in order. */
function superseded(session) {
    return [...supersededParts(readBranch(session.branch(), buildArchive(session.entries())))].map(({ id }) => id);
}

const partsOf = ({ result }, ...numbers) => numbers.map((n) => `${result}.${n}`);

test("of equal outputs only the newest counts, whatever the tool", (t) => {
    const session = createSession(t);
    const first = session.tool("bash", { command: "cat a.ts" }, lines(5, "SAME"));
    const second = session.tool("grep", { pattern: "x" }, lines(5, "SAME"));
    session.tool("bash", { command: "cat -A a.ts" }, lines(5, "SAME"));
    session.tool("bash", { command: "cat b.ts" }, lines(5, "OTHER"));
    assert.deepEqual(superseded(session), [first.result, second.result].map((id) => `${id}.1`));
});

test("a part is superseded by a newer text that holds it at another place, and the other parts are not", (t) => {
    const session = createSession(t);
    const old = session.tool("bash", { command: "cat a.ts" }, `${lines(20, "FIRST")}\n${lines(20, "CHANGED")}\n${lines(20, "THIRD")}`);
    session.tool("bash", { command: "cat a.ts" }, `${lines(7, "NEW")}\n${lines(20, "FIRST")}\n${lines(20, "FIXED")}\n${lines(20, "THIRD")}\n${lines(7, "END")}`);
    assert.deepEqual(superseded(session), partsOf(old, 1, 3));
});

test("a text that is repeated only across two newer outputs, or is short, is not superseded", (t) => {
    const session = createSession(t);
    session.tool("bash", { command: "cat a b" }, "A".repeat(200) + "B".repeat(200));
    session.tool("bash", { command: "cat a" }, "A".repeat(200));
    session.tool("bash", { command: "cat b" }, "B".repeat(200));
    session.tool("bash", { command: "cat b" }, "B".repeat(200));
    assert.deepEqual(superseded(session), []);
});

test("a short last part goes with its whole output", (t) => {
    const session = createSession(t);
    const output = `${lines(20, "LONG")}\n${"y".repeat(1_900)}\n${"z".repeat(150)}`;
    const old = session.tool("bash", { command: "one" }, output);
    const parts = readBranch(session.branch(), buildArchive(session.entries())).entries.at(-1).items[0].parts;
    assert.equal(parts.at(-1).to - parts.at(-1).from, 150);
    // It holds the short last part, but not the whole output.
    session.tool("bash", { command: "two" }, `other\n${"z".repeat(150)}`);
    assert.deepEqual(superseded(session), []);
    session.tool("bash", { command: "three" }, output);
    assert.deepEqual(superseded(session), partsOf(old, 1, 2, 3));
});

test("text of hidden entries and of other branches supersedes nothing", (t) => {
    const session = createSession(t);
    const { result } = session.tool("bash", { command: "one" }, lines(5, "SAME"));
    session.user(lines(5, "SAME"));
    session.manager.branch(result);
    session.custom("harness", lines(5, "SAME"));
    assert.deepEqual(superseded(session), []);
});

test("a complete read supersedes all earlier reads of the file, also after an edit", (t) => {
    const session = createSession(t);
    const whole = session.tool("read", { path: "a.ts" }, lines(30, "OLD"));
    const range = session.tool("read", { path: "a.ts", offset: 5, limit: 10 }, `${lines(10, "OLDER", 5)}\n\n[16 more lines in file. Use offset=15 to continue.]`);
    session.tool("read", { path: "b.ts" }, lines(5, "B"));
    session.tool("edit", { path: "a.ts", edits: [] }, "Successfully replaced 30 blocks.");
    session.tool("read", { path: "a.ts", offset: null, limit: 2_000 }, lines(30, "NEW"));
    assert.deepEqual(superseded(session), [...partsOf(whole, 1), ...partsOf(range, 1)]);
});

test("a copy in a read that is itself superseded does not count", (t) => {
    const session = createSession(t);
    const shared = lines(20, "SHARED");
    const old = session.tool("read", { path: "old.ts" }, shared);
    const stale = session.tool("read", { path: "a.ts" }, `${lines(5, "BEFORE")}\n${shared}`);
    session.tool("read", { path: "a.ts" }, lines(5, "AFTER"));
    assert.deepEqual(superseded(session), partsOf(stale, 1));
    session.tool("bash", { command: "cat old.ts" }, shared);
    assert.deepEqual(superseded(session), [...partsOf(old, 1), ...partsOf(stale, 1)]);
});

test("a later read that is not surely complete supersedes only exact copies", (t) => {
    const later = {
        "it starts later": [{ path: "a.ts", offset: 2 }, lines(5, "NEW")],
        "its limit ends it": [{ path: "a.ts", limit: 5 }, `${lines(5, "NEW")}\n\n[25 more lines in file. Use offset=6 to continue.]`],
        "Pi truncated it": [{ path: "a.ts" }, `${lines(5, "NEW")}\n\n[Showing lines 1-5 of 30 (50.0KB limit). Use offset=6 to continue.]`],
        "its first line is too long": [{ path: "a.ts" }, "[Line 1 is 90.0KB, exceeds 50.0KB limit. Use bash: sed -n '1p' a.ts | head -c 51200]"],
        "it failed": [{ path: "a.ts" }, "ENOENT: no such file", { isError: true }],
        "it is another file": [{ path: "lib/a.ts" }, lines(5, "NEW")],
    };
    for (const [reason, [args, output, extra]] of Object.entries(later)) {
        const session = createSession(t);
        session.tool("read", { path: "a.ts" }, lines(30, "OLD"));
        session.tool("read", args, output, extra);
        assert.deepEqual(superseded(session), [], reason);
    }
});

test("a read whose output was edited does not supersede the older one", (t) => {
    const session = createSession(t);
    const old = session.tool("read", { path: "a.ts" }, lines(5, "OLD"));
    const { result } = session.tool("read", { path: "a.ts" }, lines(5, "NEW"));
    assert.deepEqual(superseded(session), partsOf(old, 1));
    session.edit(result, [{ type: "text", text: "removed" }]);
    assert.deepEqual(superseded(session), []);
});

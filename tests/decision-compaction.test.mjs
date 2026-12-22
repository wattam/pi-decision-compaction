import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import test from "node:test";
import { compactByDecision, fileLists, ownDetails } from "../decision-compaction.ts";
import { buildArchive } from "../transcript.ts";
import {
    applyDrafts, byUnit, createContext, createRegistry, createSession, decisionModel, hasArchive, image, lines, longSession, newestMessages, newestSize, preview, resultOf, unitOf,
} from "./helpers.mjs";

const KEEP_SHARE = 0.35;
const limitOf = (trigger) => Math.floor(KEEP_SHARE * trigger * 3);
const harnessDraft = { type: "custom_message", customType: "harness", content: "[harness] status".padEnd(200, "."), display: false };

async function run(session, { trigger = 10_000, atTurnEnd = true, drafts = [], decide, registry = createRegistry({ decide }), instructions, signal } = {}) {
    const ctx = createContext(session, { registry });
    const outcome = await compactByDecision({ ctx, model: decisionModel(), trigger, keepShare: KEEP_SHARE, atTurnEnd, drafts, instructions, signal });
    return { outcome, registry, units: registry.requests.flatMap(({ questions }) => Object.values(questions).map(unitOf)) };
}

function save(session, { summary, firstKeptEntryId, details }) {
    session.manager.appendCompaction(summary, firstKeptEntryId, 1, details, true);
}

/** Text of a scored output part by its ID. */
function partText(session, id) {
    const item = buildArchive(session.entries()).items.get(id.slice(0, id.lastIndexOf(".")))[0];
    const part = item.parts.find((candidate) => candidate.id === id);
    return item.body.slice(part.from, part.to).trim();
}

test("the kept size stays within the limit at turn_end and for /compact", async (t) => {
    const session = longSession(t);
    for (const trigger of [9_000, 10_000, 15_000, 20_000, 30_000]) {
        for (const atTurnEnd of [true, false]) {
            const { outcome } = await run(session, { trigger, atTurnEnd, decide: () => ({ needed: 0.6 }) });
            assert.equal(outcome.kind, "done");
            const size = outcome.summary.length + newestSize(session, outcome.firstKeptEntryId) + (atTurnEnd ? 500 : 0);
            assert.ok(size <= limitOf(trigger), `${size} of ${limitOf(trigger)} characters`);
        }
    }
});

test("newest messages count thinking, images, ! commands and drafts of earlier handlers", async (t) => {
    const session = longSession(t);
    session.tool("read", { path: "more" }, lines(60, "MORE"));
    session.tool("read", { path: "most" }, lines(60, "MOST"));
    session.assistant([{ type: "thinking", thinking: "t".repeat(400) }, { type: "text", text: "Checking." }]);
    session.user([{ type: "text", text: "See this." }, image]);
    session.bash("npm run lint", "e".repeat(400), { exitCode: 1, truncated: true, fullOutputPath: "/tmp/lint.log" });
    session.assistant([{ type: "thinking", thinking: "t".repeat(400) }, { type: "text", text: "Done." }]);
    const drafts = [harnessDraft, { type: "custom_message", customType: "notes", content: "n".repeat(3_000), display: true }];
    const trigger = 40_000;
    const { outcome } = await run(session, { trigger, drafts, decide: () => ({ needed: 0.9 }) });
    assert.equal(outcome.kind, "done");
    const roles = newestMessages(session, outcome.firstKeptEntryId, drafts).map(({ role }) => role);
    assert.ok(roles.includes("bashExecution") && roles.filter((role) => role === "custom").length === 2, "the counted messages are in the kept part");
    assert.ok(outcome.summary.length + newestSize(session, outcome.firstKeptEntryId, drafts) + 500 <= limitOf(trigger));
});

test("newest messages take up to a quarter of the limit", async (t) => {
    const session = createSession(t);
    session.user("go");
    const tools = Array.from({ length: 20 }, (_, index) => session.tool("read", { path: `${index}` }, "o".repeat(900)));
    const { outcome } = await run(session, { trigger: 12_000 });
    const quarter = limitOf(12_000) / 4;
    const size = newestSize(session, outcome.firstKeptEntryId);
    assert.ok(size <= quarter);
    const kept = tools.findIndex(({ assistant }) => assistant === outcome.firstKeptEntryId);
    assert.ok(kept > 0, "the kept part starts at a call");
    assert.ok(newestSize(session, tools[kept - 1].assistant) > quarter, "one more turn would not fit");
});

test("the last turn stays whole when it is larger than a quarter of the limit", async (t) => {
    const session = longSession(t);
    const last = session.tool("read", { path: "large" }, "L".repeat(5_000), { text: "One more file." });
    const { outcome } = await run(session);
    assert.equal(outcome.kind, "done");
    assert.equal(outcome.firstKeptEntryId, last.assistant);
    assert.ok(outcome.summary.length + newestSize(session, last.assistant) + 500 <= limitOf(10_000));
});

test("no kept result is separated from its call across metadata and edits", async (t) => {
    const session = createSession(t);
    session.user("go");
    for (let turn = 0; turn < 10; turn++) {
        const ids = [`left-${turn}`, `right-${turn}`];
        session.assistant(ids.map((id) => ({ type: "toolCall", id, name: "read", arguments: { path: id } })), { stopReason: "toolUse" });
        const left = session.result(ids[0], "read", lines(20, `LEFT${turn}`));
        session.manager.appendLabelChange(left, `label ${turn}`);
        session.edit(left, lines(18, `EDITED${turn}`));
        session.result(ids[1], "read", lines(20, `RIGHT${turn}`));
        session.custom("harness", "[harness] status");
    }
    for (let trigger = 9_000; trigger <= 24_000; trigger += 1_000) {
        const { outcome } = await run(session, { trigger });
        assert.equal(outcome.kind, "done", `trigger ${trigger}`);
        const boundary = preview(session, []).entries.find(({ sourceEntry }) => sourceEntry.id === outcome.firstKeptEntryId);
        assert.ok(boundary.messages.length > 0, "the boundary itself is visible");
        const kept = newestMessages(session, outcome.firstKeptEntryId);
        assert.notEqual(kept[0].role, "toolResult");
        const calls = new Set(kept.filter(({ role }) => role === "assistant").flatMap(({ content }) => content.map(({ id }) => id)));
        for (const message of kept.filter(({ role }) => role === "toolResult")) assert.ok(calls.has(message.toolCallId), `trigger ${trigger}: ${message.toolCallId}`);
    }
});

test("a removed call cannot leave an orphan in the newest messages", async (t) => {
    const session = longSession(t);
    const orphan = session.tool("read", { path: "orphan" }, "orphan output");
    session.edit(orphan.assistant, null);
    session.manager.appendLabelChange(orphan.result, "metadata");
    const hidden = session.user("hidden");
    session.edit(hidden, null);
    const last = session.assistant("Done.");
    const valid = await run(session);
    assert.equal(valid.outcome.firstKeptEntryId, last);

    // The last visible assistant still has a call, but the result belongs to a removed block.
    const group = session.assistant(["gone", "kept"].map((id) => ({ type: "toolCall", id, name: "read", arguments: { path: id } })), { stopReason: "toolUse" });
    session.result("gone", "read", "orphan");
    session.result("kept", "read", "paired");
    const drafts = [{ type: "context_edit", targetId: group, replacement: { content: session.entry(group).message.content.slice(1) } }];
    assert.equal((await run(session, { drafts })).outcome.kind, "none");
});

test("the text explains itself, names the archive and ends with the file lists", async (t) => {
    const session = createSession(t);
    session.user("go");
    session.tool("edit", { path: "src/b.ts", edits: [] }, "ok");
    session.tool("write", { path: "src/new.ts", content: "x" }, "ok");
    session.tool("codemode", { code: "script" }, "ok", { nestedCalls: { calls: [{ name: "read", arguments: { path: "src/nested.ts" } }] } });
    for (const path of ["src/c.ts", "src/b.ts", "src/a.ts"]) session.tool("read", { path }, lines(60, path));
    const last = session.tool("read", { path: "src/tail.ts" }, "x".repeat(2_600));
    const { outcome } = await run(session);
    assert.equal(outcome.firstKeptEntryId, last.assistant);
    assert.ok(outcome.summary.startsWith("What follows is not a summary."));
    assert.ok(outcome.summary.includes("call the recall tool with plain questions"));
    assert.ok(outcome.summary.includes(`The archive is the file ${session.archiveFile}, readable by line number.\n\n<session>\n[user] go\n`));
    assert.ok(outcome.summary.trimEnd().endsWith("\n</session>\n\n<read-files>\nsrc/a.ts\nsrc/c.ts\nsrc/nested.ts\n</read-files>\n\n<modified-files>\nsrc/b.ts\nsrc/new.ts\n</modified-files>"));
    assert.deepEqual(fileLists(outcome.details), { readFiles: ["src/a.ts", "src/c.ts", "src/nested.ts"], modifiedFiles: ["src/b.ts", "src/new.ts"] });
    assert.equal(readFileSync(session.archiveFile, "utf8"), buildArchive(session.entries()).text);
    const { kind, archive } = outcome.details.decisionCompaction;
    assert.deepEqual([kind, archive], ["decision", session.archiveFile]);
});

test("empty file lists are omitted with their tags", async (t) => {
    const session = createSession(t);
    session.user("go");
    for (let index = 0; index < 4; index++) session.tool("bash", { command: `${index}` }, lines(60, "OUT"));
    session.assistant("Done.");
    const { outcome } = await run(session);
    assert.ok(!outcome.summary.includes("read-files") && !outcome.summary.includes("modified-files"));
});

test("a later compaction starts from the original messages and reuses the exact earlier scores", async (t) => {
    const session = longSession(t);
    const first = (await run(session, { decide: () => ({ needed: 1 / 3, gist: 1 / 4 }) })).outcome;
    const earlier = first.details.decisionCompaction.cut;
    assert.ok(Object.keys(earlier).length > 0);
    for (const scores of Object.values(earlier)) assert.deepEqual(scores, [1 / 3, 1 / 4]);
    save(session, first);
    for (let index = 0; index < 3; index++) session.tool("read", { path: `later${index}` }, lines(60, `LATER${index}`));
    session.assistant("Done.");
    const { outcome, registry, units } = await run(session, { trigger: 30_000 });
    assert.equal(outcome.kind, "done");
    assert.ok(units.length > 0);
    for (const [id, scores] of Object.entries(earlier)) {
        assert.ok(!units.includes(id), `${id} is not asked about again`);
        for (const { state } of registry.requests) assert.ok(!state.includes(partText(session, id)), `${id} is not shown again`);
        assert.deepEqual(outcome.details.decisionCompaction.cut[id], scores);
    }
    assert.ok(Object.keys(earlier).some((id) => outcome.summary.includes(partText(session, id))), "a piece cut earlier is restored from the original");
    assert.equal(outcome.summary.split("What follows is not a summary").length, 2);
    assert.ok(outcome.summary.includes("[user] Fix the login bug."));
});

test("scores survive when the edit of the cut entry was a draft at the earlier compaction", async (t) => {
    const session = longSession(t);
    const [{ result }] = session.tools;
    const edit = (tag) => ({ type: "context_edit", targetId: result, replacement: { content: lines(60, tag) } });
    const drafts = [edit("EDITED")];
    const first = await run(session, { drafts });
    const edited = first.units.filter((unit) => unit.startsWith(`${result}@`));
    assert.equal(edited.length, 3);
    applyDrafts(session.manager, [...drafts, { type: "compaction", ...first.outcome }]);
    session.tool("read", { path: "later" }, lines(60, "LATER"));
    session.assistant("Done.");
    const second = await run(session);
    assert.ok(second.units.length > 0);
    assert.deepEqual(second.units.filter((unit) => unit.startsWith(`${result}@`)), []);
    const changed = (await run(session, { drafts: [edit("CHANGED")] })).units.filter((unit) => unit.startsWith(`${result}@`));
    assert.equal(changed.length, 3);
    assert.ok(changed.every((unit) => !edited.includes(unit)));
});

test("only the session content that belongs in the context is used", async (t) => {
    const session = createSession(t);
    const url = "data:image/png;base64,AAAA";
    session.user([{ type: "text", text: "See the picture." }, image]);
    session.custom("harness", "HARNESSLINE");
    session.custom("notes", "NOTE FROM AN EXTENSION");
    session.bash("cat key", "TOPSECRET", { excludeFromContext: true });
    const bash = session.bash("npm test", "e".repeat(300), { truncated: true, fullOutputPath: "/tmp/full.log" });
    const media = session.tool("read", { path: "page.html" }, `<img src="${url}">`.padEnd(300, "."));
    const gone = session.tool("read", { path: "gone" }, "GONETEXT");
    const old = session.tool("read", { path: "old" }, "OLDTEXT");
    session.manager.branchWithSummary(session.manager.getLeafId(), "BRANCHSUMMARY");
    for (let index = 0; index < 4; index++) session.tool("read", { path: `${index}` }, lines(60, "FILL"));
    session.assistant("Done.");
    session.edit(gone.result, null);
    const drafts = [{ type: "context_edit", targetId: old.result, replacement: { content: "NEWTEXT" } }];
    const { outcome, registry } = await run(session, { drafts, decide: byUnit({ [bash]: { needed: 1 }, [media.result]: { needed: 1 } }) });
    const { summary } = outcome;
    const states = registry.requests.map(({ state }) => state).join("\n");
    for (const text of ["See the picture.\n[image omitted]", "NOTE FROM AN EXTENSION", "NEWTEXT", "BRANCHSUMMARY", "[Output truncated. Full output: /tmp/full.log]"]) {
        assert.ok(summary.includes(text), `the text has ${text}`);
        assert.ok(states.includes(text), `the requests have ${text}`);
    }
    for (const text of ["HARNESSLINE", "TOPSECRET", "GONETEXT", "OLDTEXT", image.data]) assert.ok(!summary.includes(text) && !states.includes(text), text);
    assert.ok(summary.includes(url));
    assert.ok(states.includes("data :image/png;base64,AAAA") && !states.includes(url));
    const archive = readFileSync(session.archiveFile, "utf8");
    for (const text of ["HARNESSLINE", "GONETEXT", "OLDTEXT", url, "[image omitted]"]) assert.ok(archive.includes(text), `the archive has ${text}`);
    for (const text of ["TOPSECRET", "cat key", "NEWTEXT", image.data]) assert.ok(!archive.includes(text), `the archive does not have ${text}`);
});

test("instructions reach the decision model", async (t) => {
    const { registry } = await run(longSession(t), { atTurnEnd: false, instructions: "Keep the AUTH findings." });
    assert.ok(registry.requests.length > 0);
    for (const { state } of registry.requests) assert.ok(state.includes("Keep the AUTH findings."));
});

test("there is no decision compaction without anything to cut, a response or room", async (t) => {
    const uncut = longSession(t);
    // The newest messages take four of the six large outputs, so two are scored, and everything fits.
    const { outcome, registry } = await run(uncut, { trigger: 100_000, decide: () => ({ needed: 1 }) });
    assert.equal(outcome.kind, "none");
    assert.equal(registry.requests.length, 1);
    const unanswered = createSession(t);
    unanswered.user("go");
    assert.equal((await run(unanswered)).outcome.kind, "none");
    const crowded = longSession(t);
    crowded.tool("read", { path: "huge" }, "H".repeat(12_000));
    assert.equal((await run(crowded)).outcome.kind, "none");
    for (const session of [uncut, unanswered, crowded]) assert.equal(hasArchive(session), false);
});

test("a failed archive write discards the result with its reason", async (t) => {
    const session = longSession(t);
    writeFileSync(session.archiveDir, "a file blocks the directory");
    await assert.rejects(run(session), /^\w*Error: the archive could not be written: ./);
});

test("a cancelled compaction rejects and writes no archive", async (t) => {
    const session = longSession(t);
    const controller = new AbortController();
    const registry = createRegistry({
        classify(model) {
            controller.abort(new Error("cancelled"));
            return resultOf(model, {}, { stopReason: "aborted" });
        },
    });
    await assert.rejects(run(session, { registry, signal: controller.signal }), { message: "cancelled" });
    assert.equal(hasArchive(session), false);
});

test("only valid details of this extension are recognized", () => {
    const entry = (details) => ({ type: "compaction", id: "c", parentId: null, timestamp: "", summary: "", firstKeptEntryId: "a", tokensBefore: 1, details });
    const own = { version: 1, kind: "decision", archive: "/a", cut: { "e.1": [0.1, 0.2] } };
    assert.deepEqual(ownDetails(entry({ readFiles: [], modifiedFiles: [], decisionCompaction: own })), own);
    assert.equal(ownDetails(entry({ decisionCompaction: { version: 1, kind: "pi" } })).kind, "pi");
    for (const details of [
        undefined, null, "text", [], {}, { decisionCompaction: null }, { decisionCompaction: { ...own, version: 2 } }, { decisionCompaction: { ...own, kind: "other" } },
        { decisionCompaction: { ...own, archive: 5 } }, { decisionCompaction: { ...own, cut: { "e.1": ["0.1", 0.2] } } }, { decisionCompaction: { ...own, cut: [] } },
    ]) assert.equal(ownDetails(entry(details)), undefined, JSON.stringify(details));
    assert.equal(ownDetails({ type: "custom", id: "x", parentId: null, timestamp: "", customType: "x", data: {} }), undefined);
});

test("file lists are read from untrusted details", () => {
    assert.deepEqual(fileLists({ readFiles: ["a", 1, null], modifiedFiles: "b" }), { readFiles: ["a"], modifiedFiles: [] });
    for (const details of [undefined, null, "text", ["a"]]) assert.deepEqual(fileLists(details), { readFiles: [], modifiedFiles: [] });
});

test("a retained call matches only one result when IDs recur after an edit", async (t) => {
    const session = longSession(t);
    const calls = ["a", "b"].map((id) => ({ type: "toolCall", id, name: "read", arguments: { path: id } }));
    session.assistant(calls);
    session.result("b", "read", "second");
    session.result("a", "read", "first");
    const next = session.assistant(calls);
    session.result("b", "read", "other");
    session.result("a", "read", "orphan");
    assert.equal((await run(session)).outcome.firstKeptEntryId, session.last.assistant);
    const drafts = [{ type: "context_edit", targetId: next, replacement: { content: calls.slice(1) } }];
    assert.equal((await run(session, { drafts })).outcome.kind, "none");
});

import assert from "node:assert/strict";
import test from "node:test";
import { compactionLimits, contextWindowOf, readSettings, resolveDecisionModel, resolveTrigger } from "../config.ts";
import extension from "../index.ts";
import { captureStderr, chatModel, createContext, createHost, createRegistry, createSession, DECISION_MODEL, decisionModel, STATUS_EVENT } from "./helpers.mjs";

test("absent settings give the defaults without a warning", () => {
    const { settings, warnings } = readSettings({});
    assert.equal(settings.triggerTokens, 200_000);
    assert.equal(settings.keepShare, 0.35);
    assert.equal(settings.decisionModel, undefined);
    assert.deepEqual(warnings, []);
});

test("valid settings are used and the nested decision model wins over the top-level one", () => {
    const { settings, warnings } = readSettings({ decisionModel: "top", decisionCompaction: { decisionModel: "nested", triggerTokens: 1, keepShare: 0.99 } });
    assert.deepEqual({ ...settings }, { decisionModel: "nested", triggerTokens: 1, keepShare: 0.99 });
    assert.deepEqual(warnings, []);
    assert.equal(readSettings({ decisionModel: "top", decisionCompaction: { keepShare: 0.5 } }).settings.decisionModel, "top");
});

for (const [field, values] of Object.entries({
    triggerTokens: [0, -1, 1.5, "200000", null, Number.POSITIVE_INFINITY],
    keepShare: [0, 1, -0.1, 1.5, "0.5", null, Number.NaN],
    decisionModel: ["", "  ", 7, null],
})) {
    test(`an invalid ${field} gives one warning that names it and falls back`, () => {
        for (const value of values) {
            const { settings, warnings } = readSettings({ decisionModel: "top", decisionCompaction: { [field]: value } });
            assert.equal(warnings.length, 1, String(value));
            assert.match(warnings[0], new RegExp(`"decisionCompaction\\.${field}"`));
            assert.deepEqual({ ...settings }, { decisionModel: "top", triggerTokens: 200_000, keepShare: 0.35 });
        }
    });
}

test("a decisionCompaction value that is not an object gives one warning and keeps the top-level model", () => {
    for (const value of [null, [], "on", 5, true]) {
        const { settings, warnings } = readSettings({ decisionModel: "top", decisionCompaction: value });
        assert.equal(warnings.length, 1, String(value));
        assert.match(warnings[0], /"decisionCompaction" must be an object/);
        assert.deepEqual({ ...settings }, { decisionModel: "top", triggerTokens: 200_000, keepShare: 0.35 });
    }
});

test("the trigger is triggerTokens in larger windows and window minus reserve otherwise", () => {
    for (const [window, reserve, trigger, expected] of [
        [1_000_000, 700_000, 200_000, 200_000],
        [272_000, 50_000, 200_000, 200_000],
        [128_000, 5_000, 200_000, 123_000],
        [200_001, 5_000, 200_000, 200_000],
        [200_000, 5_000, 200_000, 195_000],
        [5_000, 5_000, 200_000, undefined],
        [4_000, 5_000, 200_000, undefined],
        [0, 5_000, 200_000, undefined],
        [undefined, 5_000, 200_000, undefined],
    ]) assert.equal(resolveTrigger(window, reserve, trigger), expected, `${window} - ${reserve}`);
});

test("compaction limits follow the model overrides of the current chat model", () => {
    const settings = { compaction: { enabled: true, reserveTokens: 5_000, keepRecentTokens: 10_000, modelOverrides: { "anthropic/claude-opus-5-6": { reserveTokens: 700_000, keepRecentTokens: 2_000 } } } };
    assert.deepEqual(compactionLimits(settings, chatModel({ provider: "anthropic", id: "claude-opus-5-6" })), { enabled: true, reserveTokens: 700_000, keepRecentTokens: 2_000 });
    assert.deepEqual(compactionLimits(settings, chatModel()), { enabled: true, reserveTokens: 5_000, keepRecentTokens: 10_000 });
});

test("the context window comes from the usage and falls back to the model", (t) => {
    const ctx = createContext(createSession(t), { model: chatModel({ contextWindow: 128_000 }) });
    assert.equal(contextWindowOf(ctx), 128_000);
    assert.equal(contextWindowOf({ ...ctx, getContextUsage: () => ({ tokens: 1, contextWindow: 64_000, percent: null }) }), 64_000);
    assert.equal(contextWindowOf({ ...ctx, model: undefined, getContextUsage: () => undefined }), undefined);
});

test("a decision model needs a context window of at least 262,144 tokens", () => {
    const resolve = (contextWindow) => resolveDecisionModel(DECISION_MODEL, createRegistry({ model: decisionModel({ contextWindow }) }));
    assert.equal(resolve(262_144).model.id, DECISION_MODEL);
    const { model, warning } = resolve(262_143);
    assert.equal(model, undefined);
    for (const part of [DECISION_MODEL, "262143", "262144", "Pi compaction will be used"]) assert.ok(warning.includes(part), part);
});

async function start(t, { settings, registry = createRegistry(), hasUI = true } = {}) {
    const session = createSession(t);
    const ctx = createContext(session, { registry, hasUI });
    const host = createHost(settings).load(extension);
    await host.emit({ type: "session_start", reason: "startup" }, ctx);
    return { ctx, host };
}

test("startup with a usable decision model is silent and registers recall", async (t) => {
    const { ctx, host } = await start(t);
    assert.deepEqual(ctx.notices, []);
    assert.deepEqual([...host.tools.keys()], ["recall"]);
});

const unusable = {
    "no decision model": { options: { settings: { decisionModel: undefined } }, reason: /no decision model is set/ },
    "an unknown decision model": { options: { settings: { decisionModel: "missing/model" } }, reason: /"missing\/model" is not an OpenRouter classifier model/ },
    "no OpenRouter credential": { options: { registry: createRegistry({ configured: false }) }, reason: /no OpenRouter credential/ },
    "a 65,536-token window": { options: { registry: createRegistry({ model: decisionModel({ contextWindow: 65_536 }) }) }, reason: /65536 tokens; at least 262144/ },
};
for (const [name, { options, reason }] of Object.entries(unusable)) {
    test(`startup with ${name} shows one warning and does not register recall`, async (t) => {
        const { ctx, host } = await start(t, options);
        assert.equal(ctx.notices.length, 1);
        assert.equal(ctx.notices[0].type, "warning");
        assert.match(ctx.notices[0].message, reason);
        assert.match(ctx.notices[0].message, /Pi compaction will be used/);
        assert.equal(host.tools.size, 0);
    });
}

test("startup delivers each configuration warning once and uses the defaults", async (t) => {
    for (const [decisionCompaction, fields] of [
        [null, ["decisionCompaction"]],
        [{ triggerTokens: 0, keepShare: 1, decisionModel: " " }, ["decisionCompaction.triggerTokens", "decisionCompaction.keepShare", "decisionCompaction.decisionModel"]],
    ]) {
        const { ctx, host } = await start(t, { settings: { decisionCompaction } });
        assert.equal(ctx.notices.length, fields.length);
        for (const field of fields) assert.equal(ctx.notices.filter(({ message, type }) => type === "warning" && message.includes(`"${field}"`)).length, 1);
        assert.ok(host.tools.has("recall"));
        assert.deepEqual(statusOf(host, ctx), { mode: "decision", trigger: 200_000, limit: 70_000 });
    }
});

test("startup warnings go to stderr without a UI", async (t) => {
    let started;
    const output = await captureStderr(async () => { started = await start(t, { settings: { decisionCompaction: { keepShare: 2 } }, hasUI: false }); });
    assert.match(output, /"decisionCompaction\.keepShare"[^\n]*\n$/);
    assert.deepEqual(started.ctx.notices, []);
});

function statusOf(host, ctx) {
    const replies = [];
    host.pi.events.emit(STATUS_EVENT, { ctx, reply: (status) => { replies.push(status); } });
    assert.equal(replies.length, 1, "the extension replies once and synchronously");
    return replies[0];
}

test("changed settings apply only after the next session start", async (t) => {
    const { ctx, host } = await start(t, { settings: { decisionCompaction: { triggerTokens: 100_000 } } });
    const reload = async (previous) => {
        const next = createHost(previous.settings).load(extension);
        await next.emit({ type: "session_start", reason: "reload" }, ctx);
        return next;
    };
    host.settings = { ...host.settings, decisionCompaction: { triggerTokens: 50_000, keepShare: 0.6, decisionModel: "fixture/new" } };
    assert.deepEqual(statusOf(host, ctx), { mode: "decision", trigger: 100_000, limit: 35_000 });
    assert.ok(host.tools.has("recall"));
    const missing = await reload(host);
    assert.deepEqual(statusOf(missing, ctx), { mode: "pi", trigger: 50_000 });
    assert.equal(missing.tools.has("recall"), false);
    assert.equal(ctx.notices.length, 1);
    assert.match(ctx.notices[0].message, /fixture\/new/);
    ctx.modelRegistry = createRegistry({ model: decisionModel({ id: "fixture/new" }) });
    const reloaded = await reload(missing);
    assert.deepEqual(statusOf(reloaded, ctx), { mode: "decision", trigger: 50_000, limit: 30_000 });
    assert.ok(reloaded.tools.has("recall"));
    assert.equal(ctx.notices.length, 1);
});

test("the trigger and the limit follow a switch of the chat model", async (t) => {
    const { ctx, host } = await start(t, { settings: { compaction: { reserveTokens: 5_000 } } });
    assert.deepEqual(statusOf(host, ctx), { mode: "decision", trigger: 200_000, limit: 0.35 * 200_000 });
    ctx.model = chatModel({ contextWindow: 128_000 });
    assert.deepEqual(statusOf(host, ctx), { mode: "decision", trigger: 123_000, limit: 0.35 * 123_000 });
});

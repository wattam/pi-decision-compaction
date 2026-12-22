import assert from "node:assert/strict";
import test from "node:test";
import { ask, DecisionRequestError, planRequests } from "../classifier.ts";
import { answer, answers, assertWithinLimits, createRegistry, DECISION_MODEL, decisionModel, lines, promptly, resultOf, settle } from "./helpers.mjs";

const QUESTION = { type: "choice", instructions: "Is it needed?", criteria: { yes: "It is.", no: "It is not." } };
const tooLarge = (error) => error instanceof DecisionRequestError && /does not fit the decision model's context window/.test(error.message);
const about = (blocks, question = QUESTION) => new Map(blocks.map((block) => [block.id, { block: block.id, question }]));
const block = (id, text) => ({ id, text: `[${id}] ${text}` });

test("a session that fits is one request with the head and all blocks", () => {
    const blocks = [block("a", "one"), block("b", "two"), block("c", "three")];
    const { requests, slices } = planRequests(DECISION_MODEL, 262_144, "HEAD\n", blocks, about([blocks[0], blocks[2]]));
    assert.deepEqual(requests, [{ state: "HEAD\n[a] one\n[b] two\n[c] three", questions: { a: QUESTION, c: QUESTION } }]);
    assert.equal(slices.size, 0);
});

test("more than 256 questions repeat the whole state in several requests", () => {
    const blocks = Array.from({ length: 1_000 }, (_, index) => block(`u${index}`, "x"));
    const { requests } = planRequests(DECISION_MODEL, 262_144, "", blocks, about(blocks, { type: "choice", instructions: "?", criteria: { yes: "" } }));
    assertWithinLimits(requests, 262_144);
    assert.ok(requests.length > 1);
    for (const { state } of requests) assert.equal(state, blocks.map(({ text }) => text).join("\n"));
    assert.deepEqual(requests.flatMap(({ questions }) => Object.keys(questions)), blocks.map(({ id }) => id));
});

test("a split session keeps every request within the limit and every question with its evidence", () => {
    const window = 4_000;
    // Quotes, backslashes and line ends grow when the request is serialized.
    const blocks = Array.from({ length: 40 }, (_, index) => block(`u${index}`, `${"\"\\\n".repeat(200)} end of ${index};`));
    const { requests } = planRequests(DECISION_MODEL, window, "HEAD\n", blocks, about(blocks));
    assertWithinLimits(requests, window);
    assert.deepEqual(requests.flatMap(({ questions }) => Object.keys(questions)).sort(), blocks.map(({ id }) => id).sort());
    for (const { state, questions } of requests) {
        assert.ok(state.startsWith("HEAD\n"));
        for (const id of Object.keys(questions)) assert.ok(state.includes(blocks.find((candidate) => candidate.id === id).text), `${id} travels with its evidence`);
    }
});

test("digits and characters outside ASCII count as one token each", () => {
    const window = 4_000;
    for (const text of ["7", "漢"]) {
        const blocks = Array.from({ length: 20 }, (_, index) => block(`u${index}`, text.repeat(1_000)));
        const { requests } = planRequests(DECISION_MODEL, window, "", blocks, about(blocks));
        assert.deepEqual(requests.flatMap(({ questions }) => Object.keys(questions)), blocks.map(({ id }) => id));
        for (const { state } of requests) assert.ok(state.split(text).length - 1 <= window * 0.9, `${text} fits at one token each`);
    }
});

test("an oversized tool input gets one question per slice and is covered completely", () => {
    const window = 4_000;
    const body = lines(300, "INPUT");
    const prefix = "[call e.c1] write ";
    const call = { id: "e.c1", text: prefix + body, input: { prefix, body } };
    const blocks = [block("before", "short"), call, block("after", "short")];
    const { requests, slices } = planRequests(DECISION_MODEL, window, "", blocks, about(blocks));
    assertWithinLimits(requests, window);
    const ids = slices.get("e.c1");
    assert.ok(ids.length > 1);
    assert.equal(new Set(ids).size, ids.length);
    const asked = requests.flatMap(({ questions }) => Object.keys(questions));
    assert.deepEqual([...asked].sort(), ["before", "after", ...ids].sort());
    let covered = 0;
    for (const id of ids) {
        const { state } = requests.find(({ questions }) => id in questions);
        assert.ok(state.includes("[call e.c1"), "each slice repeats the call prefix");
        let [low, high] = [covered, body.length];
        while (low < high) {
            const middle = Math.ceil((low + high) / 2);
            if (state.includes(body.slice(covered, middle))) low = middle;
            else high = middle - 1;
        }
        assert.ok(low > covered, `mapped question ${id} travels with consecutive input evidence`);
        covered = low;
    }
    assert.equal(covered, body.length);
});

test("slices of an oversized tool input keep surrogate pairs whole", () => {
    const prefix = "[call e.c1] write ";
    const body = `x${"😀".repeat(9_000)}`;
    const blocks = [{ id: "e.c1", text: prefix + body, input: { prefix, body } }];
    const { requests, slices } = planRequests(DECISION_MODEL, 4_000, "", blocks, about(blocks));
    assert.ok(slices.get("e.c1").length > 1);
    for (const { state } of requests) assert.ok(state.isWellFormed());
    assert.equal(requests.reduce((sum, { state }) => sum + state.split("😀").length - 1, 0), 9_000);
});

test("an oversized message without questions does not stop the other questions", () => {
    const window = 4_000;
    const blocks = [block("a", "one"), block("long", lines(300, "MESSAGE")), block("b", "two")];
    const { requests } = planRequests(DECISION_MODEL, window, "", blocks, about([blocks[0], blocks[2]]));
    assertWithinLimits(requests, window);
    assert.deepEqual(requests.flatMap(({ questions }) => Object.keys(questions)), ["a", "b"]);
});

test("a head or a question that cannot fit fails without being truncated", () => {
    const blocks = [block("a", "one")];
    assert.throws(() => planRequests(DECISION_MODEL, 4_000, "x".repeat(20_000), blocks, about(blocks)), tooLarge);
    assert.throws(() => planRequests(DECISION_MODEL, 4_000, "", blocks, about(blocks, { ...QUESTION, instructions: "x".repeat(20_000) })), tooLarge);
});

test("data media URLs are altered in every part of the request but not in the caller's data", () => {
    const url = "data:image/png;base64,AAAA";
    const altered = "data :image/png;base64,AAAA";
    const blocks = [block("a", `see ${url} and "data: plain"`)];
    const questions = about(blocks, { type: "choice", instructions: `About ${url}`, criteria: { yes: url, no: "no" } });
    const given = structuredClone({ blocks, questions });
    const [request] = planRequests(DECISION_MODEL, 262_144, `${url}\n`, blocks, questions).requests;
    assert.equal(request.state, `${altered}\n[a] see ${altered} and "data: plain"`);
    assert.deepEqual(request.questions.a, { type: "choice", instructions: `About ${altered}`, criteria: { yes: altered, no: "no" } });
    assert.deepEqual({ blocks, questions }, given);
});

const requestFor = (...ids) => ({ state: `state of ${ids}`, questions: Object.fromEntries(ids.map((id) => [id, QUESTION])) });
const model = decisionModel();

test("each request is sent once without retries and returns the probabilities by question", async () => {
    const registry = createRegistry({ decide: (_, id) => (id === "b" ? { yes: 0.25, no: 0.1 } : { yes: 1 }) });
    const scores = await ask(registry, model, [requestFor("a", "b"), requestFor("c")], undefined);
    assert.deepEqual(scores, { a: { yes: 1, no: 0 }, b: { yes: 0.25, no: 0.1 }, c: { yes: 1, no: 0 } });
    assert.deepEqual(registry.requests.map(({ state }) => state), ["state of a,b", "state of c"]);
    for (const request of registry.requests) {
        assert.equal(request.model, model);
        assert.equal(request.options.maxRetries, 0);
        assert.equal(request.options.timeoutMs, 70_000);
    }
});

test("at most 8 requests run in parallel", async () => {
    let running = 0;
    let peak = 0;
    const registry = createRegistry({
        async classify(used, { questions }) {
            peak = Math.max(peak, ++running);
            await settle();
            running--;
            return resultOf(used, answers(questions, () => ({ yes: 1 })));
        },
    });
    const scores = await ask(registry, model, Array.from({ length: 20 }, (_, index) => requestFor(`q${index}`)), undefined);
    assert.ok(peak > 1 && peak <= 8, `peak concurrency: ${peak}`);
    const ids = Array.from({ length: 20 }, (_, index) => `q${index}`).sort();
    assert.deepEqual(Object.keys(scores).sort(), ids);
    assert.deepEqual(registry.requests.flatMap(({ questions }) => Object.keys(questions)).sort(), ids);
});

test("answers need a declared choice and a probability from 0 to 1 for every label", async () => {
    const valid = answer(QUESTION, { yes: 0.6, no: 0.4 });
    for (const [name, given] of Object.entries({
        "a missing answer": undefined,
        "another answer type": { type: "bool", probability: 1 },
        "an undeclared choice": { ...valid, choice: "maybe" },
        "no probabilities": { ...valid, probabilities: undefined },
        "a missing label": { ...valid, probabilities: { yes: 1 } },
        "a value that is not finite": { ...valid, probabilities: { yes: 1, no: Number.NaN } },
        "a value above 1": { ...valid, probabilities: { yes: 1.01, no: 0 } },
        "a negative value": { ...valid, probabilities: { yes: 1, no: -0.01 } },
    })) {
        const registry = createRegistry({ classify: (used) => resultOf(used, given ? { a: given } : {}) });
        await assert.rejects(ask(registry, model, [requestFor("a")], undefined), { message: "the decision model returned no valid answer for a" }, name);
        assert.equal(registry.requests.length, 1, name);
    }
});

test("confidence and the sum of the probabilities are not checked", async () => {
    const registry = createRegistry({ classify: (used) => resultOf(used, { a: { type: "choice", choice: "no", probabilities: { yes: 0.9, no: 0.8 }, confidence: Number.NaN } }) });
    assert.deepEqual(await ask(registry, model, [requestFor("a")], undefined), { a: { yes: 0.9, no: 0.8 } });
});

test("an error result fails with its message or its stop reason", async () => {
    for (const [overrides, message] of [
        [{ stopReason: "error", errorMessage: "HTTP 429" }, "HTTP 429"],
        [{ stopReason: "error" }, "request error"],
        [{ stopReason: "aborted" }, "request aborted"],
    ]) {
        const registry = createRegistry({ classify: (used) => resultOf(used, {}, overrides) });
        await assert.rejects(ask(registry, model, [requestFor("a")], undefined), { message });
        assert.equal(registry.requests.length, 1);
    }
});

test("the first failure cancels the other requests without waiting for them", async () => {
    const late = [];
    const registry = createRegistry({
        classify: (used, { questions }) => ("q1" in questions
            ? resultOf(used, {}, { stopReason: "error", errorMessage: "first failure" })
            : new Promise((_, reject) => { late.push(reject); })),
    });
    const pending = ask(registry, model, Array.from({ length: 20 }, (_, index) => requestFor(`q${index}`)), undefined);
    await assert.rejects(promptly(pending), { message: "first failure" });
    assert.ok(registry.requests.length <= 8, "no request starts after the failure");
    for (const { questions, options } of registry.requests) {
        if (!("q1" in questions)) assert.equal(options.signal.aborted, true);
    }
    // An unhandled late rejection would fail this test file.
    for (const reject of late) reject(new Error("late failure"));
    await settle();
});

test("a call that has not finished after 70 seconds fails even when it ignores its signal", async (t) => {
    t.mock.timers.enable({ apis: ["setTimeout", "AbortSignal.timeout"] });
    const registry = createRegistry({ classify: () => new Promise(() => {}) });
    let failure;
    const pending = ask(registry, model, [requestFor("a")], undefined).catch((error) => { failure = error; });
    await settle();
    t.mock.timers.tick(69_999);
    await settle();
    assert.equal(failure, undefined);
    t.mock.timers.tick(1);
    await settle();
    assert.ok(failure instanceof DecisionRequestError);
    await pending;
    assert.equal(registry.requests[0].options.signal.aborted, true);
    assert.equal(registry.requests.length, 1);
});

test("a cancelled caller gets the reason of its own signal", async () => {
    const registry = createRegistry({ classify: () => new Promise(() => {}) });
    const controller = new AbortController();
    const pending = ask(registry, model, [requestFor("a")], controller.signal);
    const rejected = assert.rejects(pending, (error) => error === controller.signal.reason);
    await settle();
    controller.abort(new Error("cancelled by the user"));
    await rejected;
    assert.equal(registry.requests[0].options.signal.aborted, true);
});

test("serialized requests fit at the exact limit and with one or two characters left", () => {
    const window = 4_000;
    const head = '"HEAD\n';
    for (const count of [1, 2]) {
        const blocks = [block("a", "\\\n"), block("b", '"')].slice(0, count);
        const questions = Object.fromEntries(blocks.map(({ id }) => [id, QUESTION]));
        const base = head + blocks.map(({ text }) => text).join("\n");
        const used = JSON.stringify({ model: DECISION_MODEL, state: { session: base }, questions }).length + count * (32 + 16 * 2) * 3;
        const room = Math.floor(window * 0.9) * 3 - used;
        for (const spare of [0, 1, 2]) {
            const start = "x".repeat(room - spare);
            const { requests } = planRequests(DECISION_MODEL, window, start + head, blocks, about(blocks));
            assert.deepEqual(requests, [{ state: start + base, questions }]);
            assertWithinLimits(requests, window);
        }
        if (count === 1) assert.throws(() => planRequests(DECISION_MODEL, window, "x".repeat(room + 1) + head, blocks, about(blocks)), tooLarge);
    }
});

import assert from "node:assert/strict";
import test from "node:test";
import { classify } from "@earendil-works/pi-ai/api/typesafe-system-one";
import { ask, DecisionRequestError, inBothOrders, planRequests } from "../classifier.ts";
import { answer, answers, assertWithinLimits, createRegistry, DECISION_MODEL, decisionModel, lines, promptly, resultOf, settle, usageOf } from "./helpers.mjs";

const QUESTION = { type: "choice", instructions: "Is it needed?", criteria: { yes: "It is.", no: "It is not." } };
const tooLarge = (error) => error instanceof DecisionRequestError && /does not fit the decision model's context window/.test(error.message);
const about = (blocks, question = QUESTION) => new Map(blocks.map((block) => [block.id, { block: block.id, question }]));
const block = (id, text) => ({ id, text: `[${id}] ${text}` });

test("a session that fits is one request with the head and all blocks", () => {
    const blocks = [block("a", "one"), block("b", "two"), block("c", "three")];
    const requests = planRequests(DECISION_MODEL, 262_144, "HEAD\n", blocks, about([blocks[0], blocks[2]]));
    assert.deepEqual(requests, [{ state: "HEAD\n[a] one\n[b] two\n[c] three", questions: { a: QUESTION, c: QUESTION } }]);
});

test("more than 256 questions repeat the whole state in several requests", () => {
    const blocks = Array.from({ length: 1_000 }, (_, index) => block(`u${index}`, "x"));
    const requests = planRequests(DECISION_MODEL, 262_144, "", blocks, about(blocks, { type: "choice", instructions: "?", criteria: { yes: "" } }));
    assertWithinLimits(requests, 262_144);
    assert.ok(requests.length > 1);
    for (const { state } of requests) assert.equal(state, blocks.map(({ text }) => text).join("\n"));
    assert.deepEqual(requests.flatMap(({ questions }) => Object.keys(questions)), blocks.map(({ id }) => id));
});

test("a split session keeps every request within the limit and every question with its evidence", () => {
    const window = 4_000;
    // Quotes, backslashes and line ends grow when the request is serialized.
    const blocks = Array.from({ length: 40 }, (_, index) => block(`u${index}`, `${"\"\\\n".repeat(200)} end of ${index};`));
    const requests = planRequests(DECISION_MODEL, window, "HEAD\n", blocks, about(blocks));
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
        const requests = planRequests(DECISION_MODEL, window, "", blocks, about(blocks));
        assert.deepEqual(requests.flatMap(({ questions }) => Object.keys(questions)), blocks.map(({ id }) => id));
        for (const { state } of requests) assert.ok(state.split(text).length - 1 <= window * 0.9, `${text} fits at one token each`);
    }
});

test("an oversized message without questions does not stop the other questions", () => {
    const window = 4_000;
    const blocks = [block("a", "one"), block("long", lines(300, "MESSAGE")), block("b", "two")];
    const requests = planRequests(DECISION_MODEL, window, "", blocks, about([blocks[0], blocks[2]]));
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
    const [request] = planRequests(DECISION_MODEL, 262_144, `${url}\n`, blocks, questions);
    assert.equal(request.state, `${altered}\n[a] see ${altered} and "data: plain"`);
    assert.deepEqual(request.questions.a, { type: "choice", instructions: `About ${altered}`, criteria: { yes: altered, no: "no" } });
    assert.deepEqual({ blocks, questions }, given);
});

const requestFor = (...ids) => ({ state: `state of ${ids}`, questions: Object.fromEntries(ids.map((id) => [id, QUESTION])) });
const model = decisionModel();

test("each request allows one retry within the deadline and returns the probabilities by question", async () => {
    const registry = createRegistry({ decide: (_, id) => (id === "b" ? { yes: 0.25, no: 0.1 } : { yes: 1 }) });
    const scores = await ask(registry, model, [requestFor("a", "b"), requestFor("c")], undefined);
    assert.deepEqual(scores, { a: { yes: 1, no: 0 }, b: { yes: 0.25, no: 0.1 }, c: { yes: 1, no: 0 } });
    assert.deepEqual(registry.requests.map(({ state }) => state), ["state of a,b", "state of c"]);
    for (const request of registry.requests) {
        assert.equal(request.model, model);
        assert.equal(request.options.maxRetries, 1);
        assert.equal(request.options.timeoutMs, 70_000);
    }
});

test("the meter counts the requests and sums their usage, also of a response with an error", async () => {
    const usages = { a: usageOf({ input: 100, output: 5, cost: 0.25 }), b: { ...usageOf({ input: 20, cacheRead: 3, cost: 0.5 }), reasoning: 2 }, c: undefined };
    for (const failing of [undefined, "b"]) {
        const registry = createRegistry({
            async classify(used, { questions }) {
                const [id] = Object.keys(questions);
                if (id === failing) await settle();
                const overrides = id === failing ? { stopReason: "error", errorMessage: "failed" } : {};
                return resultOf(used, answers(questions, () => ({ yes: 1 })), { usage: usages[id], ...overrides });
            },
        });
        const meter = { requests: 0 };
        const pending = ask(registry, model, ["a", "b", "c"].map((id) => requestFor(id)), undefined, meter);
        if (failing) await assert.rejects(pending, { message: "failed" });
        else await pending;
        assert.equal(meter.requests, 3);
        const { input, output, cacheRead, reasoning, totalTokens, cost } = meter.usage;
        assert.deepEqual([input, output, cacheRead, reasoning, totalTokens, cost.total], [120, 5, 3, 2, 128, 0.75]);
    }
});

test("every request is repeated with its questions reversed, unless that takes more than 20 requests", () => {
    const requests = [requestFor("a", "b", "c"), requestFor("d", "e")];
    assert.deepEqual(inBothOrders(requests).map(({ state, questions }) => [state, Object.keys(questions)]), [
        ["state of a,b,c", ["a", "b", "c"]], ["state of d,e", ["d", "e"]], ["state of a,b,c", ["c", "b", "a"]], ["state of d,e", ["e", "d"]],
    ]);
    const batch = (count) => Array.from({ length: count }, (_, index) => requestFor(`q${index}`));
    assert.equal(inBothOrders(batch(10)).length, 20);
    assert.deepEqual(inBothOrders(batch(11)), batch(11));
});

test("the score of a question asked twice is the mean of its answers, or its only valid one", async () => {
    const ids = Array.from({ length: 10 }, (_, index) => `q${index}`);
    const registry = createRegistry({
        classify(used, { questions }) {
            const reversed = Object.keys(questions)[0] === "q9";
            const given = answers(questions, () => (reversed ? { yes: 0.25, no: 0.75 } : { yes: 0.75, no: 0.25 }));
            if (reversed) delete given.q3;
            return resultOf(used, given);
        },
    });
    const scores = await ask(registry, model, inBothOrders([requestFor(...ids)]), undefined);
    assert.deepEqual(scores, Object.fromEntries(ids.map((id) => [id, id === "q3" ? { yes: 0.75, no: 0.25 } : { yes: 0.5, no: 0.5 }])));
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

test("up to 10% of all questions may stay without a valid answer", async () => {
    const batch = [requestFor(...Array.from({ length: 10 }, (_, index) => `a${index}`)), requestFor(...Array.from({ length: 10 }, (_, index) => `b${index}`))];
    const without = (...ids) => createRegistry({
        classify: (used, { questions }) => resultOf(used, Object.fromEntries(Object.entries(answers(questions, () => ({ yes: 1 }))).filter(([id]) => !ids.includes(id)))),
    });
    const scores = await ask(without("a3", "b4"), model, batch, undefined);
    assert.equal(Object.keys(scores).length, 18);
    assert.ok(!("a3" in scores) && !("b4" in scores));
    // Two of ten in one request are within the limit, because it counts all requests.
    assert.equal(Object.keys(await ask(without("a3", "a4"), model, batch, undefined)).length, 18);
    await assert.rejects(ask(without("a3", "a4", "b4"), model, batch, undefined), { message: "the decision model returned no valid answer for a3" });
});

/** Sends requests through pi-ai's own transport. Each step is a response or an error of `fetch`. */
function transport(t, ...steps) {
    const sent = t.mock.method(globalThis, "fetch", async () => {
        const step = steps[Math.min(sent.mock.callCount(), steps.length - 1)]();
        if (step instanceof Error) throw step;
        return step;
    });
    return { sent, registry: createRegistry({ classify: (used, context, options) => classify(used, context, { ...options, apiKey: "test" }) }) };
}

const wireAnswers = (...ids) => Response.json({ answers: Object.fromEntries(ids.map((id) => [id, answer(QUESTION, { yes: 1 })])) });
const failed = (status, headers = { "retry-after-ms": "1" }) => () => new Response("the reason", { status, headers });
const interrupted = () => new Response(new ReadableStream({ start: (controller) => controller.error(new TypeError("terminated")) }));

test("a transient error is retried once", async (t) => {
    for (const [name, step] of Object.entries({ 429: failed(429), 503: failed(503), "no connection": () => new TypeError("fetch failed"), "an interrupted response": interrupted })) {
        const { sent, registry } = transport(t, step, () => wireAnswers("a"));
        assert.deepEqual(await ask(registry, model, [requestFor("a")], undefined), { a: { yes: 1, no: 0 } }, name);
        assert.equal(sent.mock.callCount(), 2, name);
        sent.mock.restore();
    }
});

test("a second transient error and a permanent error fail with their reason", async (t) => {
    for (const [step, calls, message] of [
        [failed(429), 2, /429.*the reason/],
        [() => new TypeError("fetch failed"), 2, /^fetch failed$/],
        [failed(400), 1, /400.*the reason/],
        [failed(401), 1, /401.*the reason/],
    ]) {
        const { sent, registry } = transport(t, step);
        await assert.rejects(ask(registry, model, [requestFor("a")], undefined), (error) => error instanceof DecisionRequestError && message.test(error.message));
        assert.equal(sent.mock.callCount(), calls);
        sent.mock.restore();
    }
});

test("the retry waits for the reported delay and ends at the deadline of the request", async (t) => {
    t.mock.timers.enable({ apis: ["setTimeout", "AbortSignal.timeout"] });
    const { sent, registry } = transport(t, failed(429, { "retry-after": "30" }), () => new Promise(() => {}));
    let failure;
    const pending = ask(registry, model, [requestFor("a")], undefined).catch((error) => { failure = error; });
    await settle();
    t.mock.timers.tick(29_999);
    await settle();
    assert.equal(sent.mock.callCount(), 1);
    t.mock.timers.tick(1);
    await settle();
    assert.equal(sent.mock.callCount(), 2);
    t.mock.timers.tick(39_999);
    await settle();
    assert.equal(failure, undefined);
    t.mock.timers.tick(1);
    await pending;
    assert.equal(failure.message, "the decision model did not answer within 70 seconds");
    await settle();
    assert.equal(sent.mock.callCount(), 2, "a timeout is not retried");
});

test("a cancelled caller ends the wait for a retry", async (t) => {
    const { sent, registry } = transport(t, failed(429, { "retry-after": "30" }));
    const controller = new AbortController();
    const rejected = assert.rejects(promptly(ask(registry, model, [requestFor("a")], controller.signal)), (error) => error === controller.signal.reason);
    await settle();
    controller.abort(new Error("cancelled by the user"));
    await rejected;
    assert.equal(sent.mock.callCount(), 1);
});

test("a response in which pi-ai rejects one answer still gives the others", async (t) => {
    const ids = Array.from({ length: 10 }, (_, index) => `q${index}`);
    const { sent, registry } = transport(t, () => wireAnswers(...ids.slice(1)));
    assert.deepEqual(Object.keys(await ask(registry, model, [requestFor(...ids)], undefined)), ids.slice(1));
    assert.equal(sent.mock.callCount(), 1);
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
            const requests = planRequests(DECISION_MODEL, window, start + head, blocks, about(blocks));
            assert.deepEqual(requests, [{ state: start + base, questions }]);
            assertWithinLimits(requests, window);
        }
        if (count === 1) assert.throws(() => planRequests(DECISION_MODEL, window, "x".repeat(room + 1) + head, blocks, about(blocks)), tooLarge);
    }
});

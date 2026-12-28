import assert from "node:assert/strict";
import test, { type Mock, type MockTimers, type TestContext } from "node:test";
import type { ClassifierAnswer, ClassifierChoiceAnswer, ClassifierChoiceQuestion, ClassifierResult, Usage } from "@earendil-works/pi-ai";
import { classify } from "@earendil-works/pi-ai/api/typesafe-system-one";
import { ask, DecisionRequestError, inBothOrders, planRequests, type Block, type DecisionRequest, type Meter, type Scores } from "../classifier.ts";
import type { DecisionModel } from "../config.ts";
import {
    answer, answers, assertWithinLimits, createRegistry, DECISION_MODEL, decisionModel, lines, promptly, resultOf, settle, usageOf, type LabelScores, type RecordedRequest, type RequestOptions, type TestClassifierContext,
    type TestRegistry,
} from "./helpers.ts";

type Asked = Map<string, { block: string; question: ClassifierChoiceQuestion }>;

const QUESTION: ClassifierChoiceQuestion = { type: "choice", instructions: "Is it needed?", criteria: { yes: "It is.", no: "It is not." } };
const tooLarge: (error: unknown) => boolean = (error: unknown): boolean => error instanceof DecisionRequestError && /does not fit the decision model's context window/.test(error.message);
const about: (blocks: Block[], question?: ClassifierChoiceQuestion) => Asked = (blocks: Block[], question: ClassifierChoiceQuestion = QUESTION): Asked => new Map(
    blocks.map((block: Block): [string, { block: string; question: ClassifierChoiceQuestion }] => [block.id, { block: block.id, question }]),
);
const block: (id: string, text: string) => Block = (id: string, text: string): Block => ({ id, text: `[${id}] ${text}` });

test("a session that fits is one request with the head and all blocks", (): void => {
    const blocks: Block[] = [block("a", "one"), block("b", "two"), block("c", "three")];
    const requests: DecisionRequest[] = planRequests(DECISION_MODEL, 262_144, "HEAD\n", blocks, about([blocks[0], blocks[2]]));
    assert.deepEqual(requests, [{ state: "HEAD\n[a] one\n[b] two\n[c] three", questions: { a: QUESTION, c: QUESTION } }]);
});

test("more than 256 questions repeat the whole state in several requests", (): void => {
    const blocks: Block[] = Array.from({ length: 1_000 }, (_: unknown, index: number): Block => block(`u${index}`, "x"));
    const requests: DecisionRequest[] = planRequests(DECISION_MODEL, 262_144, "", blocks, about(blocks, { type: "choice", instructions: "?", criteria: { yes: "" } }));
    assertWithinLimits(requests, 262_144);
    assert.ok(requests.length > 1);
    for (const { state } of requests) assert.equal(state, blocks.map(({ text }: Block): string => text).join("\n"));
    assert.deepEqual(requests.flatMap(({ questions }: DecisionRequest): string[] => Object.keys(questions)), blocks.map(({ id }: Block): string => id));
});

test("a split session keeps every request within the limit and every question with its evidence", (): void => {
    const window: number = 4_000;
    // Quotes, backslashes and line ends grow when the request is serialized.
    const blocks: Block[] = Array.from({ length: 40 }, (_: unknown, index: number): Block => block(`u${index}`, `${"\"\\\n".repeat(200)} end of ${index};`));
    const requests: DecisionRequest[] = planRequests(DECISION_MODEL, window, "HEAD\n", blocks, about(blocks));
    assertWithinLimits(requests, window);
    assert.deepEqual(requests.flatMap(({ questions }: DecisionRequest): string[] => Object.keys(questions)).sort(), blocks.map(({ id }: Block): string => id).sort());
    for (const { state, questions } of requests) {
        assert.ok(state.startsWith("HEAD\n"));
        for (const id of Object.keys(questions)) assert.ok(state.includes(blocks.find((candidate: Block): boolean => candidate.id === id)?.text ?? assert.fail(`${id} is a block`)), `${id} travels with its evidence`);
    }
});

test("digits and characters outside ASCII count as one token each", (): void => {
    const window: number = 4_000;
    for (const text of ["7", "漢"]) {
        const blocks: Block[] = Array.from({ length: 20 }, (_: unknown, index: number): Block => block(`u${index}`, text.repeat(1_000)));
        const requests: DecisionRequest[] = planRequests(DECISION_MODEL, window, "", blocks, about(blocks));
        assert.deepEqual(requests.flatMap(({ questions }: DecisionRequest): string[] => Object.keys(questions)), blocks.map(({ id }: Block): string => id));
        for (const { state } of requests) assert.ok(state.split(text).length - 1 <= window * 0.9, `${text} fits at one token each`);
    }
});

test("an oversized message without questions does not stop the other questions", (): void => {
    const window: number = 4_000;
    const blocks: Block[] = [block("a", "one"), block("long", lines(300, "MESSAGE")), block("b", "two")];
    const requests: DecisionRequest[] = planRequests(DECISION_MODEL, window, "", blocks, about([blocks[0], blocks[2]]));
    assertWithinLimits(requests, window);
    assert.deepEqual(requests.flatMap(({ questions }: DecisionRequest): string[] => Object.keys(questions)), ["a", "b"]);
});

test("a head or a question that cannot fit fails without being truncated", (): void => {
    const blocks: Block[] = [block("a", "one")];
    assert.throws((): DecisionRequest[] => planRequests(DECISION_MODEL, 4_000, "x".repeat(20_000), blocks, about(blocks)), tooLarge);
    assert.throws((): DecisionRequest[] => planRequests(DECISION_MODEL, 4_000, "", blocks, about(blocks, { ...QUESTION, instructions: "x".repeat(20_000) })), tooLarge);
});

test("data media URLs are altered in the head, the evidence and the instructions but not in the caller's data", (): void => {
    const url: string = "data:image/png;base64,AAAA";
    const altered: string = "data :image/png;base64,AAAA";
    const blocks: Block[] = [block("a", `see ${url} and "data: plain"`)];
    const questions: Asked = about(blocks, { type: "choice", instructions: `About ${url}`, criteria: QUESTION.criteria });
    const given: { blocks: Block[]; questions: Asked } = structuredClone({ blocks, questions });
    const [request]: DecisionRequest[] = planRequests(DECISION_MODEL, 262_144, `${url}\n`, blocks, questions);
    assert.equal(request.state, `${altered}\n[a] see ${altered} and "data: plain"`);
    assert.deepEqual(request.questions.a, { type: "choice", instructions: `About ${altered}`, criteria: QUESTION.criteria });
    assert.deepEqual({ blocks, questions }, given);
});

const requestFor: (...ids: string[]) => DecisionRequest = (...ids: string[]): DecisionRequest => ({ state: `state of ${ids}`, questions: Object.fromEntries(ids.map((id: string): [string, ClassifierChoiceQuestion] => [id, QUESTION])) });
const model: DecisionModel = decisionModel();

test("each request allows one retry within the deadline and returns the probabilities by question", async (): Promise<void> => {
    const registry: TestRegistry = createRegistry({ decide: (_: ClassifierChoiceQuestion, id: string): LabelScores => (id === "b" ? { yes: 0.25, no: 0.1 } : { yes: 1 }) });
    const scores: Scores = await ask(registry, model, [requestFor("a", "b"), requestFor("c")], undefined);
    assert.deepEqual(scores, { a: { yes: 1, no: 0 }, b: { yes: 0.25, no: 0.1 }, c: { yes: 1, no: 0 } });
    assert.deepEqual(registry.requests.map(({ state }: RecordedRequest): string => state), ["state of a,b", "state of c"]);
    for (const request of registry.requests) {
        assert.equal(request.model, model);
        assert.equal(request.options.maxRetries, 1);
        assert.equal(request.options.timeoutMs, 70_000);
    }
});

test("the meter counts the requests and sums their usage, also of a response with an error", async (): Promise<void> => {
    const usages: Record<string, Usage | undefined> = { a: usageOf({ input: 100, output: 5, cost: 0.25 }), b: { ...usageOf({ input: 20, cacheRead: 3, cost: 0.5 }), reasoning: 2 }, c: undefined };
    for (const failing of [undefined, "b"]) {
        const registry: TestRegistry = createRegistry({
            async classify(used: DecisionModel, { questions }: TestClassifierContext): Promise<ClassifierResult> {
                const [id]: string[] = Object.keys(questions);
                if (id === failing) await settle();
                const overrides: Partial<ClassifierResult> = id === failing ? { stopReason: "error", errorMessage: "failed" } : {};
                return resultOf(used, answers(questions, (): { yes: number } => ({ yes: 1 })), { usage: usages[id], ...overrides });
            },
        });
        const meter: Meter = { requests: 0 };
        const pending: Promise<Scores> = ask(registry, model, ["a", "b", "c"].map((id: string): DecisionRequest => requestFor(id)), undefined, meter);
        if (failing) await assert.rejects(pending, { message: "failed" });
        else await pending;
        assert.equal(meter.requests, 3);
        assert.ok(meter.usage);
        const { input, output, cacheRead, reasoning, totalTokens, cost }: Usage = meter.usage;
        assert.deepEqual([input, output, cacheRead, reasoning, totalTokens, cost.total], [120, 5, 3, 2, 128, 0.75]);
    }
});

test("every request is repeated with its questions reversed, unless that takes more than 20 requests", (): void => {
    const requests: DecisionRequest[] = [requestFor("a", "b", "c"), requestFor("d", "e")];
    assert.deepEqual(inBothOrders(requests).map(({ state, questions }: DecisionRequest): (string | string[])[] => [state, Object.keys(questions)]), [
        ["state of a,b,c", ["a", "b", "c"]], ["state of d,e", ["d", "e"]], ["state of a,b,c", ["c", "b", "a"]], ["state of d,e", ["e", "d"]],
    ]);
    const batch: (count: number) => DecisionRequest[] = (count: number): DecisionRequest[] => Array.from({ length: count }, (_: unknown, index: number): DecisionRequest => requestFor(`q${index}`));
    assert.equal(inBothOrders(batch(10)).length, 20);
    assert.deepEqual(inBothOrders(batch(11)), batch(11));
});

test("the score of a question asked twice is the mean of its answers, or its only valid one", async (): Promise<void> => {
    const ids: string[] = Array.from({ length: 10 }, (_: unknown, index: number): string => `q${index}`);
    const registry: TestRegistry = createRegistry({
        classify(used: DecisionModel, { questions }: TestClassifierContext): ClassifierResult {
            const reversed: boolean = Object.keys(questions)[0] === "q9";
            const given: Record<string, ClassifierAnswer> = answers(questions, (): { yes: number; no: number } => (reversed ? { yes: 0.25, no: 0.75 } : { yes: 0.75, no: 0.25 }));
            if (reversed) delete given.q3;
            return resultOf(used, given);
        },
    });
    const scores: Scores = await ask(registry, model, inBothOrders([requestFor(...ids)]), undefined);
    assert.deepEqual(scores, Object.fromEntries(ids.map((id: string): [string, { yes: number; no: number }] => [id, id === "q3" ? { yes: 0.75, no: 0.25 } : { yes: 0.5, no: 0.5 }])));
});

test("at most 8 requests run in parallel", async (): Promise<void> => {
    let running: number = 0;
    let peak: number = 0;
    const registry: TestRegistry = createRegistry({
        async classify(used: DecisionModel, { questions }: TestClassifierContext): Promise<ClassifierResult> {
            peak = Math.max(peak, ++running);
            await settle();
            running--;
            return resultOf(used, answers(questions, (): { yes: number } => ({ yes: 1 })));
        },
    });
    const scores: Scores = await ask(registry, model, Array.from({ length: 20 }, (_: unknown, index: number): DecisionRequest => requestFor(`q${index}`)), undefined);
    assert.ok(peak > 1 && peak <= 8, `peak concurrency: ${peak}`);
    const ids: string[] = Array.from({ length: 20 }, (_: unknown, index: number): string => `q${index}`).sort();
    assert.deepEqual(Object.keys(scores).sort(), ids);
    assert.deepEqual(registry.requests.flatMap(({ questions }: RecordedRequest): string[] => Object.keys(questions)).sort(), ids);
});

test("answers need a declared choice and a probability from 0 to 1 for every label", async (): Promise<void> => {
    const valid: ClassifierChoiceAnswer = answer(QUESTION, { yes: 0.6, no: 0.4 });
    const invalid: Record<string, object | undefined> = {
        "a missing answer": undefined,
        "another answer type": { type: "bool", probability: 1 },
        "an undeclared choice": { ...valid, choice: "maybe" },
        "no probabilities": { ...valid, probabilities: undefined },
        "a missing label": { ...valid, probabilities: { yes: 1 } },
        "a value that is not finite": { ...valid, probabilities: { yes: 1, no: Number.NaN } },
        "a value above 1": { ...valid, probabilities: { yes: 1.01, no: 0 } },
        "a negative value": { ...valid, probabilities: { yes: 1, no: -0.01 } },
    };
    for (const [name, given] of Object.entries(invalid)) {
        const registry: TestRegistry = createRegistry({ classify: (used: DecisionModel): ClassifierResult => resultOf(used, given ? { a: given as ClassifierAnswer } : {}) });
        await assert.rejects(ask(registry, model, [requestFor("a")], undefined), { message: "the decision model returned no valid answer for a" }, name);
        assert.equal(registry.requests.length, 1, name);
    }
});

test("up to 10% of all questions may stay without a valid answer", async (): Promise<void> => {
    const batch: DecisionRequest[] = [requestFor(...Array.from({ length: 10 }, (_: unknown, index: number): string => `a${index}`)), requestFor(...Array.from({ length: 10 }, (_: unknown, index: number): string => `b${index}`))];
    const without: (...ids: string[]) => TestRegistry = (...ids: string[]): TestRegistry => createRegistry({
        classify: (used: DecisionModel, { questions }: TestClassifierContext): ClassifierResult => resultOf(used, Object.fromEntries(
            Object.entries(answers(questions, (): { yes: number } => ({ yes: 1 }))).filter(([id]: [string, ClassifierAnswer]): boolean => !ids.includes(id)),
        )),
    });
    const scores: Scores = await ask(without("a3", "b4"), model, batch, undefined);
    assert.equal(Object.keys(scores).length, 18);
    assert.ok(!("a3" in scores) && !("b4" in scores));
    // Two of ten in one request are within the limit, because it counts all requests.
    assert.equal(Object.keys(await ask(without("a3", "a4"), model, batch, undefined)).length, 18);
    await assert.rejects(ask(without("a3", "a4", "b4"), model, batch, undefined), { message: "the decision model returned no valid answer for a3" });
});

type Step = () => Response | Error | Promise<Response>;

interface Transport {
    sent: Mock<typeof fetch>;
    registry: TestRegistry;
}

// @types/node does not list `AbortSignal.timeout` yet.
const TIMERS: NonNullable<Parameters<MockTimers["enable"]>[0]>["apis"] = ["setTimeout", "AbortSignal.timeout" as "setTimeout"];

/** Sends requests through pi-ai's own transport. Each step is a response or an error of `fetch`. */
function transport(t: TestContext, ...steps: Step[]): Transport {
    const sent: Mock<typeof fetch> = t.mock.method(globalThis, "fetch", async (): Promise<Response> => {
        const step: Response | Error | Promise<Response> = steps[Math.min(sent.mock.callCount(), steps.length - 1)]();
        if (step instanceof Error) throw step;
        return step;
    });
    return { sent, registry: createRegistry({ classify: (used: DecisionModel, context: TestClassifierContext, options: RequestOptions): Promise<ClassifierResult> => classify(used, context, { ...options, apiKey: "test" }) }) };
}

const wireAnswers: (...ids: string[]) => Response = (...ids: string[]): Response => Response.json({ answers: Object.fromEntries(ids.map((id: string): [string, ClassifierChoiceAnswer] => [id, answer(QUESTION, { yes: 1 })])) });
const failed: (status: number, headers?: Record<string, string>) => Step = (status: number, headers: Record<string, string> = { "retry-after-ms": "1" }): Step => (): Response => new Response("the reason", { status, headers });
const interrupted: () => Response = (): Response => new Response(new ReadableStream({ start: (controller: ReadableStreamDefaultController<Uint8Array>): void => controller.error(new TypeError("terminated")) }));

test("a transient error is retried once", async (t: TestContext): Promise<void> => {
    const steps: Record<string, Step> = { 429: failed(429), 503: failed(503), "no connection": (): TypeError => new TypeError("fetch failed"), "an interrupted response": interrupted };
    for (const [name, step] of Object.entries(steps)) {
        const { sent, registry }: Transport = transport(t, step, (): Response => wireAnswers("a"));
        assert.deepEqual(await ask(registry, model, [requestFor("a")], undefined), { a: { yes: 1, no: 0 } }, name);
        assert.equal(sent.mock.callCount(), 2, name);
        sent.mock.restore();
    }
});

test("a second transient error and a permanent error fail with their reason", async (t: TestContext): Promise<void> => {
    const cases: [Step, number, RegExp][] = [
        [failed(429), 2, /429.*the reason/],
        [(): TypeError => new TypeError("fetch failed"), 2, /^fetch failed$/],
        [failed(400), 1, /400.*the reason/],
        [failed(401), 1, /401.*the reason/],
    ];
    for (const [step, calls, message] of cases) {
        const { sent, registry }: Transport = transport(t, step);
        await assert.rejects(ask(registry, model, [requestFor("a")], undefined), (error: unknown): boolean => error instanceof DecisionRequestError && message.test(error.message));
        assert.equal(sent.mock.callCount(), calls);
        sent.mock.restore();
    }
});

test("the retry waits for the reported delay and ends at the deadline of the request", async (t: TestContext): Promise<void> => {
    t.mock.timers.enable({ apis: TIMERS });
    const { sent, registry }: Transport = transport(t, failed(429, { "retry-after": "30" }), (): Promise<Response> => new Promise<Response>((): void => {}));
    let failure: unknown;
    const failureNow: () => unknown = (): unknown => failure;
    const pending: Promise<void | Scores> = ask(registry, model, [requestFor("a")], undefined).catch((error: unknown): void => { failure = error; });
    await settle();
    t.mock.timers.tick(29_999);
    await settle();
    assert.equal(sent.mock.callCount(), 1);
    t.mock.timers.tick(1);
    await settle();
    assert.equal(sent.mock.callCount(), 2);
    t.mock.timers.tick(39_999);
    await settle();
    assert.equal(failureNow(), undefined);
    t.mock.timers.tick(1);
    await pending;
    assert.ok(failure instanceof Error);
    assert.equal(failure.message, "the decision model did not answer within 70 seconds");
    await settle();
    assert.equal(sent.mock.callCount(), 2, "a timeout is not retried");
});

test("a cancelled caller ends the wait for a retry", async (t: TestContext): Promise<void> => {
    const { sent, registry }: Transport = transport(t, failed(429, { "retry-after": "30" }));
    const controller: AbortController = new AbortController();
    const rejected: Promise<void> = assert.rejects(promptly(ask(registry, model, [requestFor("a")], controller.signal)), (error: unknown): boolean => error === controller.signal.reason);
    await settle();
    controller.abort(new Error("cancelled by the user"));
    await rejected;
    assert.equal(sent.mock.callCount(), 1);
});

test("a response in which pi-ai rejects one answer still gives the others", async (t: TestContext): Promise<void> => {
    const ids: string[] = Array.from({ length: 10 }, (_: unknown, index: number): string => `q${index}`);
    const { sent, registry }: Transport = transport(t, (): Response => wireAnswers(...ids.slice(1)));
    assert.deepEqual(Object.keys(await ask(registry, model, [requestFor(...ids)], undefined)), ids.slice(1));
    assert.equal(sent.mock.callCount(), 1);
});

test("confidence and the sum of the probabilities are not checked", async (): Promise<void> => {
    const registry: TestRegistry = createRegistry({ classify: (used: DecisionModel): ClassifierResult => resultOf(used, { a: { type: "choice", choice: "no", probabilities: { yes: 0.9, no: 0.8 }, confidence: Number.NaN } }) });
    assert.deepEqual(await ask(registry, model, [requestFor("a")], undefined), { a: { yes: 0.9, no: 0.8 } });
});

test("an error result fails with its message or its stop reason", async (): Promise<void> => {
    const cases: [Partial<ClassifierResult>, string][] = [
        [{ stopReason: "error", errorMessage: "HTTP 429" }, "HTTP 429"],
        [{ stopReason: "error" }, "request error"],
        [{ stopReason: "aborted" }, "request aborted"],
    ];
    for (const [overrides, message] of cases) {
        const registry: TestRegistry = createRegistry({ classify: (used: DecisionModel): ClassifierResult => resultOf(used, {}, overrides) });
        await assert.rejects(ask(registry, model, [requestFor("a")], undefined), { message });
        assert.equal(registry.requests.length, 1);
    }
});

test("the first failure cancels the other requests without waiting for them", async (): Promise<void> => {
    const late: ((reason: Error) => void)[] = [];
    const registry: TestRegistry = createRegistry({
        classify: (used: DecisionModel, { questions }: TestClassifierContext): ClassifierResult | Promise<ClassifierResult> => ("q1" in questions
            ? resultOf(used, {}, { stopReason: "error", errorMessage: "first failure" })
            : new Promise<ClassifierResult>((_: unknown, reject: (reason: Error) => void): void => { late.push(reject); })),
    });
    const pending: Promise<Scores> = ask(registry, model, Array.from({ length: 20 }, (_: unknown, index: number): DecisionRequest => requestFor(`q${index}`)), undefined);
    await assert.rejects(promptly(pending), { message: "first failure" });
    assert.ok(registry.requests.length <= 8, "no request starts after the failure");
    for (const { questions, options } of registry.requests) {
        if (!("q1" in questions)) assert.equal(options.signal.aborted, true);
    }
    // An unhandled late rejection would fail this test file.
    for (const reject of late) reject(new Error("late failure"));
    await settle();
});

test("a call that has not finished after 70 seconds fails even when it ignores its signal", async (t: TestContext): Promise<void> => {
    t.mock.timers.enable({ apis: TIMERS });
    const registry: TestRegistry = createRegistry({ classify: (): Promise<ClassifierResult> => new Promise<ClassifierResult>((): void => {}) });
    let failure: unknown;
    const failureNow: () => unknown = (): unknown => failure;
    const pending: Promise<void | Scores> = ask(registry, model, [requestFor("a")], undefined).catch((error: unknown): void => { failure = error; });
    await settle();
    t.mock.timers.tick(69_999);
    await settle();
    assert.equal(failureNow(), undefined);
    t.mock.timers.tick(1);
    await settle();
    assert.ok(failure instanceof DecisionRequestError);
    await pending;
    assert.equal(registry.requests[0].options.signal.aborted, true);
    assert.equal(registry.requests.length, 1);
});

test("a cancelled caller gets the reason of its own signal", async (): Promise<void> => {
    const registry: TestRegistry = createRegistry({ classify: (): Promise<ClassifierResult> => new Promise<ClassifierResult>((): void => {}) });
    const controller: AbortController = new AbortController();
    const pending: Promise<Scores> = ask(registry, model, [requestFor("a")], controller.signal);
    const rejected: Promise<void> = assert.rejects(pending, (error: unknown): boolean => error === controller.signal.reason);
    await settle();
    controller.abort(new Error("cancelled by the user"));
    await rejected;
    assert.equal(registry.requests[0].options.signal.aborted, true);
});

test("serialized requests fit at the exact limit and with one or two characters left", (): void => {
    const window: number = 4_000;
    const head: string = '"HEAD\n';
    for (const count of [1, 2]) {
        const blocks: Block[] = [block("a", "\\\n"), block("b", '"')].slice(0, count);
        const questions: { [k: string]: ClassifierChoiceQuestion } = Object.fromEntries(blocks.map(({ id }: Block): [string, ClassifierChoiceQuestion] => [id, QUESTION]));
        const base: string = head + blocks.map(({ text }: Block): string => text).join("\n");
        const used: number = JSON.stringify({ model: DECISION_MODEL, state: { session: base }, questions }).length + count * (32 + 16 * 2) * 3;
        const room: number = Math.floor(window * 0.9) * 3 - used;
        for (const spare of [0, 1, 2]) {
            const start: string = "x".repeat(room - spare);
            const requests: DecisionRequest[] = planRequests(DECISION_MODEL, window, start + head, blocks, about(blocks));
            assert.deepEqual(requests, [{ state: start + base, questions }]);
            assertWithinLimits(requests, window);
        }
        if (count === 1) assert.throws((): DecisionRequest[] => planRequests(DECISION_MODEL, window, "x".repeat(room + 1) + head, blocks, about(blocks)), tooLarge);
    }
});

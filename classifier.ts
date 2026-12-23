import type { ClassifierChoiceQuestion, Usage } from "@earendil-works/pi-ai";
import type { DecisionModel, ModelRegistry } from "./config.ts";
import { headEnd } from "./transcript.ts";

/** For the text sent to the decision model. The chat model's value is measured by `estimateChat`. */
const CHARS_PER_TOKEN = 3;
const WINDOW_SHARE = 0.9;
const STATE_SHARE = 0.7;
/** Share for outlines of the rest of the session when it is split. Taken from the share of the state. */
const OUTLINE_SHARE = 0.2;
/** OpenRouter reports no question limit per model. This is the limit of `subquadratic/subq-snap-1.3`, the lowest found among models with a large enough window. */
const MAX_QUESTIONS = 256;
const MAX_PARALLEL = 8;
/** Free OpenRouter models allow 20 requests per minute. Asking in both orders must not exceed it. */
const MAX_REQUESTS_BOTH_ORDERS = 20;
/** For one request including its retry. */
const TIMEOUT_MS = 70_000;
/** Largest share of all questions that may stay without a valid answer. */
const MAX_UNANSWERED = 0.1;
/** Smallest slice in characters to aim for. */
const MIN_SLICE = 500;

const EARLIER = "[earlier in the session, incomplete: the beginnings of the user's messages]";
const EXCERPT = "[a part of the session in full]";
const LATER = "[later in the session, incomplete: the beginnings of messages, tool inputs and tool outputs]";

/** Stands for a block in requests that do not hold it. Those of the user also stand for earlier blocks. */
export interface Outline {
    text: string;
    fromUser: boolean;
}
/** One piece of evidence. */
export interface Block {
    id: string;
    text: string;
    outline?: Outline;
}
export type Questions = Record<string, ClassifierChoiceQuestion>;
export type Scores = Record<string, Record<string, number>>;
export interface DecisionRequest {
    state: string;
    questions: Questions;
}
/** Counts what requests cost, also when they fail. */
export interface Meter {
    /** Requests sent. A retry by pi-ai is not counted. */
    requests: number;
    /** Sum over the responses that report usage. */
    usage?: Usage;
}
export class DecisionRequestError extends Error {}

/** A block or question with its weighted share of the serialized request. */
interface PlannedQuestion {
    id: string;
    question: ClassifierChoiceQuestion;
    size: number;
}
interface PlannedBlock {
    /** Position of the original block in the session. */
    index: number;
    text: string;
    size: number;
    questions: PlannedQuestion[];
}

const tooLarge = () => new DecisionRequestError("the request text does not fit the decision model's context window");

/** Some decision models reject text that contains media URLs. */
function withoutMediaUrls(text: string): string {
    return text.replace(/data:(?=[a-z]+\/[\w.+-]*[;,])/gi, "data :");
}

/**
 * Size of serialized text in characters at `CHARS_PER_TOKEN`. Digits and characters outside ASCII count as one token each,
 * because many tokenizers do not merge them. Otherwise logs, hashes and non-Latin text could exceed the real window.
 */
function weigh(serialized: string): number {
    let size = serialized.length;
    for (let index = 0; index < serialized.length; index++) {
        const code = serialized.charCodeAt(index);
        if (code > 127 || (code >= 48 && code <= 57)) size += CHARS_PER_TOKEN - 1;
    }
    return size;
}

/** Weighted size of a text inside a JSON string. */
function escapedSize(text: string): number {
    return weigh(JSON.stringify(text)) - 2;
}

const LINE_END = escapedSize("\n");

function answerSize({ criteria }: ClassifierChoiceQuestion): number {
    return (32 + 16 * Object.keys(criteria).length) * CHARS_PER_TOKEN;
}

function planQuestion(id: string, { type, instructions, criteria }: ClassifierChoiceQuestion): PlannedQuestion {
    const labels = Object.entries(criteria).map(([label, text]) => [label, withoutMediaUrls(text)]);
    const question: ClassifierChoiceQuestion = { type, instructions: withoutMediaUrls(instructions), criteria: Object.fromEntries(labels) };
    // Count the key and colon here. Separators belong only between entries.
    return { id, question, size: weigh(JSON.stringify(id)) + weigh(JSON.stringify(question)) + 1 + answerSize(question) };
}

function planBlock(index: number, text: string, questions: PlannedQuestion[]): PlannedBlock {
    return { index, text, size: escapedSize(text), questions };
}

interface PlannedOutline {
    index: number;
    text: string;
    size: number;
    fromUser: boolean;
}

/** The outlines of a session, most useful first: the user's first message, the user's other messages, then the rest, each newest first. */
function rankOutlines(blocks: Block[]): PlannedOutline[] {
    const outlines = blocks.flatMap(({ outline }, index) => {
        if (!outline) return [];
        const text = withoutMediaUrls(outline.text);
        return [{ index, text, size: escapedSize(text), fromUser: outline.fromUser }];
    }).reverse();
    const user = outlines.filter(({ fromUser }) => fromUser);
    return [...user.slice(-1), ...user.slice(0, -1), ...outlines.filter(({ fromUser }) => !fromUser)];
}

/** The text of a group between the ranked outlines of the session around it that fit `room`. */
function surround(group: PlannedBlock[], outlines: PlannedOutline[], room: number): { text: string; added: number } {
    const text = group.map((block) => block.text).join("\n");
    const first = group[0].index;
    const last = group[group.length - 1].index;
    const labels = [EARLIER, EXCERPT, LATER].reduce((sum, label) => sum + escapedSize(label) + LINE_END, 0);
    const selected: PlannedOutline[] = [];
    let added = labels;
    for (const outline of outlines) {
        if (outline.index <= last && !(outline.fromUser && outline.index < first)) continue;
        const size = outline.size + LINE_END;
        if (added + size > room) continue;
        selected.push(outline);
        added += size;
    }
    if (selected.length === 0) return { text, added: 0 };
    selected.sort((a, b) => a.index - b.index);
    const earlier = selected.filter(({ index }) => index < first).map((outline) => outline.text);
    const later = selected.filter(({ index }) => index > last).map((outline) => outline.text);
    const lines = [...(earlier.length ? [EARLIER, ...earlier] : []), EXCERPT, text, ...(later.length ? [LATER, ...later] : [])];
    return { text: lines.join("\n"), added };
}

/** End of the longest slice from `from` whose escaped text fits `room`. Never ends inside a surrogate pair. */
function sliceEnd(text: string, from: number, room: number): number {
    let low = from;
    let high = Math.min(text.length, from + Math.max(0, room));
    while (low < high) {
        const middle = Math.ceil((low + high) / 2);
        if (escapedSize(text.slice(from, middle)) <= room) low = middle;
        else high = middle - 1;
    }
    const end = headEnd(text, low);
    if (end <= from) throw tooLarge();
    return end;
}

/**
 * Divides blocks and questions into requests that fit 90% of the window with room for the answers.
 * Each question is in a request with its block. When the session is split, outlines stand for the blocks that a request does not hold.
 */
export function planRequests(
    modelId: string, window: number, head: string, blocks: Block[], questions: Map<string, { block: string; question: ClassifierChoiceQuestion }>,
): DecisionRequest[] {
    if (questions.size === 0) return [];
    const total = Math.floor(window * WINDOW_SHARE) * CHARS_PER_TOKEN;
    const stateTarget = Math.floor(total * STATE_SHARE);
    const outlines = rankOutlines(blocks);
    const outlineTarget = outlines.length > 0 ? Math.floor(total * OUTLINE_SHARE) : 0;
    const groupTarget = stateTarget - outlineTarget;
    const start = withoutMediaUrls(head);
    // The head touches the first block. Only subsequent blocks need a separator.
    const fixed = weigh(JSON.stringify({ model: modelId, state: { session: "" }, questions: {} })) + escapedSize(start);
    if (fixed > total) throw tooLarge();

    const questionsOf = new Map<string, PlannedQuestion[]>();
    for (const [id, { block, question }] of questions) {
        questionsOf.set(block, [...(questionsOf.get(block) ?? []), planQuestion(id, question)]);
    }

    /** Splits a block without questions that is too large. What does not fit beside a large head is left out. */
    const split = (block: Block, index: number): PlannedBlock[] => {
        const text = withoutMediaUrls(block.text);
        const planned = planBlock(index, text, questionsOf.get(block.id) ?? []);
        if (planned.questions.length > 0 || fixed + planned.size <= groupTarget) return [planned];
        const parts: PlannedBlock[] = [];
        const room = groupTarget - fixed;
        for (let from = 0; room >= MIN_SLICE && from < text.length;) {
            const to = sliceEnd(text, from, room);
            parts.push(planBlock(index, text.slice(from, to), []));
            from = to;
        }
        return parts;
    };

    const sizeOf = (group: PlannedBlock[]) => group.reduce((sum, { size }, index) => sum + size + (index ? LINE_END : 0), fixed);

    /** Requests that repeat the blocks of a group and divide its questions. Halves the group when a question does not fit beside it. */
    const pack = (group: PlannedBlock[]): DecisionRequest[] => {
        const asked = group.flatMap((block) => block.questions);
        if (asked.length === 0) return [];
        const groupSize = sizeOf(group);
        const largest = Math.max(...asked.map(({ size }) => size));
        if (groupSize + largest > total) {
            if (group.length === 1) throw tooLarge();
            const middle = Math.ceil(group.length / 2);
            return [...pack(group.slice(0, middle)), ...pack(group.slice(middle))];
        }
        const { text, added: outlineSize } = surround(group, outlines, Math.min(outlineTarget, total - groupSize - largest));
        const state = start + text;
        const stateSize = groupSize + outlineSize;
        const requests: DecisionRequest[] = [];
        let size = Number.POSITIVE_INFINITY;
        let count = 0;
        for (const { id, question, size: added } of asked) {
            if (size + 1 + added > total || count === MAX_QUESTIONS) {
                requests.push({ state, questions: {} });
                size = stateSize;
                count = 0;
            }
            requests[requests.length - 1].questions[id] = question;
            size += added + (count ? 1 : 0);
            count++;
        }
        for (const { questions } of requests) {
            const body = weigh(JSON.stringify({ model: modelId, state: { session: state }, questions }));
            const answers = Object.values(questions).reduce((sum, question) => sum + answerSize(question), 0);
            if (body + answers > total) throw tooLarge();
        }
        return requests;
    };

    const whole = blocks.map(({ id, text }, index) => planBlock(index, withoutMediaUrls(text), questionsOf.get(id) ?? []));
    const wholeSize = sizeOf(whole);
    const sizes = whole.flatMap((block) => block.questions.map(({ size }) => size));
    const oneRequest = questions.size <= MAX_QUESTIONS && wholeSize + sizes.reduce((sum, size) => sum + size, 0) + questions.size - 1 <= total;
    // A state within its target is repeated whole, so only the questions are divided.
    const oneState = wholeSize <= stateTarget && sizes.every((size) => wholeSize + size <= total);
    if (oneRequest || oneState) return pack(whole);

    const groups: PlannedBlock[][] = [];
    let groupSize = Number.POSITIVE_INFINITY;
    for (const block of blocks.flatMap(split)) {
        if (groupSize + LINE_END + block.size > groupTarget) {
            groups.push([]);
            groupSize = fixed;
        }
        const group = groups[groups.length - 1];
        groupSize += block.size + (group.length ? LINE_END : 0);
        group.push(block);
    }
    return groups.flatMap(pack);
}

/**
 * Adds every request with its questions in reversed order. In a long request the model overlooks some needed text, and which text depends on the order.
 * `ask` returns the mean of both answers. When there are too many requests, each is sent once.
 */
export function inBothOrders(requests: DecisionRequest[]): DecisionRequest[] {
    if (2 * requests.length > MAX_REQUESTS_BOTH_ORDERS) return requests;
    return [...requests, ...requests.map(({ state, questions }) => ({ state, questions: Object.fromEntries(Object.entries(questions).reverse()) }))];
}

/** Pi's `combineUsage`, which is not exported. */
export function combineUsage(first: Usage | undefined, second: Usage | undefined): Usage | undefined {
    if (!first || !second) return first ?? second;
    const optional = (["cacheWrite1h", "reasoning", "imageOutput"] as const).filter((key) => first[key] !== undefined || second[key] !== undefined);
    return {
        input: first.input + second.input,
        output: first.output + second.output,
        cacheRead: first.cacheRead + second.cacheRead,
        cacheWrite: first.cacheWrite + second.cacheWrite,
        ...Object.fromEntries(optional.map((key) => [key, (first[key] ?? 0) + (second[key] ?? 0)])),
        totalTokens: first.totalTokens + second.totalTokens,
        cost: {
            input: first.cost.input + second.cost.input,
            output: first.cost.output + second.cost.output,
            cacheRead: first.cost.cacheRead + second.cost.cacheRead,
            cacheWrite: first.cost.cacheWrite + second.cost.cacheWrite,
            total: first.cost.total + second.cost.total,
            totalFromProvider: first.cost.totalFromProvider === true && second.cost.totalFromProvider === true,
        },
    };
}

function isAnswer(answer: unknown, labels: string[]): answer is { probabilities: Record<string, number> } {
    if (typeof answer !== "object" || answer === null) return false;
    const { type, choice, probabilities } = answer as { type?: unknown; choice?: unknown; probabilities?: Record<string, unknown> | null };
    return type === "choice" && typeof choice === "string" && labels.includes(choice) && labels.every((label) => {
        const probability = probabilities?.[label];
        return typeof probability === "number" && probability >= 0 && probability <= 1;
    });
}

/**
 * Sends one request and returns the valid answers. pi-ai retries it once after a transient error and waits as long as the server asks.
 * The deadline also covers the retry and what the registry does before the transport starts.
 */
async function send(registry: ModelRegistry, model: DecisionModel, request: DecisionRequest, signals: AbortSignal[], meter: Meter): Promise<Scores> {
    const deadline = new AbortController();
    const signal = AbortSignal.any([...signals, deadline.signal]);
    signal.throwIfAborted();
    const timer = setTimeout(() => deadline.abort(new DecisionRequestError(`the decision model did not answer within ${TIMEOUT_MS / 1_000} seconds`)), TIMEOUT_MS);
    let stop = () => {};
    const stopped = new Promise<never>((_, reject) => { stop = () => reject(signal.reason); });
    signal.addEventListener("abort", stop);
    /** The response as sent. pi-ai reports an error without any answers when a single one is missing or malformed. */
    let received: { answers?: Record<string, unknown> } | null | undefined;
    const fetchResponse: typeof fetch = async (...args) => {
        try {
            const response = await fetch(...args);
            if (response.ok) received = await response.clone().json();
            return response;
        } catch (error) {
            // pi-ai retries a network error only when it has these fields.
            throw Object.assign(error as Error, { status: undefined, headers: undefined });
        }
    };
    try {
        const options = { signal, timeoutMs: TIMEOUT_MS, maxRetries: 1, fetch: fetchResponse };
        meter.requests++;
        const pending = registry.classify(model, { state: { session: request.state }, questions: request.questions }, options);
        // The race also handles a rejection that arrives after the request was given up.
        const result = await Promise.race([stopped, pending]);
        // A response with an error can still be billed.
        meter.usage = combineUsage(meter.usage, result.usage);
        const given: Record<string, unknown> | undefined = result.stopReason === "stop" ? result.answers : received?.answers;
        if (!given) throw new DecisionRequestError(result.errorMessage || `request ${result.stopReason}`);
        return Object.fromEntries(Object.entries(request.questions).flatMap(([id, { criteria }]) => {
            const answer = given[id];
            const labels = Object.keys(criteria);
            return isAnswer(answer, labels) ? [[id, Object.fromEntries(labels.map((label) => [label, answer.probabilities[label]]))]] : [];
        }));
    } finally {
        clearTimeout(timer);
        signal.removeEventListener("abort", stop);
    }
}

/** The mean probability of each label. */
function meanOf(answers: Record<string, number>[]): Record<string, number> {
    return Object.fromEntries(Object.keys(answers[0]).map((label) => [label, answers.reduce((sum, answer) => sum + answer[label], 0) / answers.length]));
}

/**
 * Returns the probabilities by question ID, as the mean when several requests ask the same question.
 * Questions without a valid answer are left out, and too many missing answers are a failure.
 * The first failure cancels all other requests and is the only one reported. `meter` is updated with each request.
 */
export async function ask(
    registry: ModelRegistry, model: DecisionModel, requests: DecisionRequest[], signal: AbortSignal | undefined, meter: Meter = { requests: 0 },
): Promise<Scores> {
    signal?.throwIfAborted();
    const batch = new AbortController();
    const signals = signal ? [batch.signal, signal] : [batch.signal];
    const answers: Record<string, Record<string, number>[]> = {};
    const total = requests.reduce((sum, { questions }) => sum + Object.keys(questions).length, 0);
    const unanswered: string[] = [];
    let next = 0;
    const work = async () => {
        while (next < requests.length && !batch.signal.aborted) {
            try {
                const request = requests[next++];
                const given = await send(registry, model, request, signals, meter);
                for (const [id, answer] of Object.entries(given)) (answers[id] ??= []).push(answer);
                unanswered.push(...Object.keys(request.questions).filter((id) => !(id in given)));
                if (unanswered.length / total > MAX_UNANSWERED) throw new DecisionRequestError(`the decision model returned no valid answer for ${unanswered[0]}`);
            } catch (error) {
                batch.abort(error);
                throw error;
            }
        }
    };
    try {
        await Promise.all(Array.from({ length: Math.min(MAX_PARALLEL, requests.length) }, work));
    } catch (error) {
        if (signal?.aborted) throw signal.reason;
        if (error instanceof DecisionRequestError) throw error;
        throw new DecisionRequestError(error instanceof Error ? error.message : String(error));
    }
    return Object.fromEntries(Object.entries(answers).map(([id, given]) => [id, meanOf(given)]));
}

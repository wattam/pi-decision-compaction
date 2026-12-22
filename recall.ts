import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { writeArchive } from "./archive.ts";
import { ask, DecisionRequestError, planRequests, type Scores } from "./classifier.ts";
import type { DecisionModel } from "./config.ts";
import { bashCallBody, bashResultBody, bodyText, branchSummaryBody, buildArchive, callBody, CHUNK, headEnd, pieces, readBranch, sliceText, type AgentMessage, type Item, type Transcript } from "./transcript.ts";

/** Lowest probability of answering a question. */
const RECALL_FLOOR = 0.2;
const MAX_PASSAGES = 3;
/** Characters of passages for each question. */
const QUESTION_CHARS = 3_000;
const MAX_QUESTIONS = 10;
/** Characters of a tool input that label its output. */
const PREVIEW = 160;
/** Characters that a passage costs besides its text and label. */
const PASSAGE_OVERHEAD = 40;
/** Characters of a question that its criterion repeats. */
const CRITERION_CHARS = 200;
/** Characters of a piece that identify it in its scoring question. */
const PIECE_START = 100;
const NOTHING_FOUND = "The archive holds nothing more that answers these questions. What there is, is already in your context.";

export interface Passage {
    id: string;
    label: string;
    text: string;
    archive: [number, number];
    /** Whether the passage is one of several pieces of its item. */
    split: boolean;
}

const headOf = (text: string, limit: number) => text.slice(0, headEnd(text, limit));

function labelOf(item: Item, preview: string | undefined): string {
    switch (item.kind) {
        case "user":
            return `the user's message ${item.id}`;
        case "text":
            return `the assistant's message ${item.id}`;
        case "call":
            return `input of tool call ${item.id}, ${item.toolName}`;
        case "result":
            return `output ${item.id} of ${item.toolName}${preview ? ` ${preview}` : ""}`;
    }
}

function splitItem(item: Item): { id: string; from: number; to: number; lines: [number, number]; archive: [number, number] }[] {
    if (item.kind === "result") return item.parts;
    // The archive does not hold the text of a replacement, so its pieces refer to the whole original entry.
    const replaced = item.id.startsWith(`${item.entryId}@`);
    const first = item.archive[0];
    return pieces(item.body, CHUNK).map((piece, index) => ({
        id: `${item.id}.p${index + 1}`, ...piece,
        archive: replaced ? item.archive : [first + piece.lines[0] - 1, first + piece.lines[1] - 1],
    }));
}

/** All text of the active branch in pieces that can be returned. */
function passagesOf(transcript: Transcript): Passage[] {
    const passages: Passage[] = [];
    const inputs = new Map<string | undefined, string>();
    for (const { items, hidden } of transcript.entries) {
        if (hidden) continue;
        for (const item of items) {
            if (item.kind === "call") inputs.set(item.callId, headOf(item.body, PREVIEW));
            const label = labelOf(item, inputs.get(item.callId));
            if (item.kind === "result") inputs.delete(item.callId);
            const parts = splitItem(item);
            const split = parts.length > 1;
            for (const part of parts) {
                const text = sliceText(item.body, part);
                if (!text.trim()) continue;
                passages.push({ id: part.id, label: split ? `${label}, its lines ${part.lines[0]}–${part.lines[1]}` : label, text, archive: part.archive, split });
            }
        }
    }
    return passages;
}

/** The passages whose full text is not in `have`. */
export function candidates(transcript: Transcript, have: string): Passage[] {
    return passagesOf(transcript).filter(({ text }) => !have.includes(text.trim()));
}

/** The text that the model has in its context, in the form of the passages. */
export function contextText(messages: AgentMessage[]): string {
    const texts: string[] = [];
    for (const message of messages) {
        switch (message.role) {
            case "user":
            case "custom":
            case "toolResult":
                texts.push(bodyText(message.content));
                break;
            case "assistant":
                texts.push(bodyText(message.content));
                for (const block of message.content ?? []) if (block.type === "toolCall") texts.push(callBody(block.arguments));
                break;
            case "bashExecution":
                if (!message.excludeFromContext) texts.push(bashCallBody(message), bashResultBody(message));
                break;
            case "branchSummary":
                texts.push(branchSummaryBody(message.summary));
                break;
            case "compactionSummary":
                texts.push(message.summary);
                break;
        }
    }
    return texts.join("\n");
}

function planRecall(model: DecisionModel, transcript: Transcript, asked: Passage[], questions: string[]) {
    const tag = "what the agent is asked now";
    const head = `<${tag}>\n${questions.map((question, index) => `Q${index + 1}. ${question}`).join("\n")}\n</${tag}>\n\n`;
    const criteria = Object.fromEntries([
        ...questions.map((question, index) => [`q${index + 1}`, `It holds what the answer to Q${index + 1} rests on, an exact name, value, piece of code, error or reason: ${headOf(question, CRITERION_CHARS)}`]),
        ["none", "It holds nothing that any of them needs."],
    ]);
    const blocks = passagesOf(transcript).map(({ id, label, text }) => ({ id, text: `[passage ${id}] [${label}]\n${text}` }));
    const about = new Map(asked.map(({ id, label, text, split }) => {
        const what = split ? `${label}, which starts with "${headOf(text, PIECE_START)}"` : label;
        const instructions = "A coding agent's session is above, oldest first, and at the top what the agent is asked now. Parts of the session were cut from the agent's context. "
            + `Judge ${what} [passage ${id}]: which of the things asked now does it hold the answer to?`;
        return [id, { block: id, question: { type: "choice" as const, instructions, criteria } }];
    }));
    return planRequests(model.id, model.contextWindow, head, blocks, about).requests;
}

/** Selects passages in rounds of one rank per question. Both lists keep the order of `asked`, which is oldest first. */
function select(asked: Passage[], scores: Scores, count: number): { selected: Passage[]; skipped: Passage[] } {
    const selected = new Set<Passage>();
    const skipped = new Set<Passage>();
    const states = Array.from({ length: count }, (_, index) => {
        const probability = ({ id }: Passage) => scores[id][`q${index + 1}`];
        return { ranked: asked.filter((passage) => probability(passage) >= RECALL_FLOOR).sort((a, b) => probability(b) - probability(a)), taken: 0, room: QUESTION_CHARS };
    });
    const rounds = Math.max(...states.map(({ ranked }) => ranked.length));
    for (let rank = 0; rank < rounds; rank++) {
        for (const state of states) {
            const passage = state.ranked[rank];
            if (!passage || state.taken === MAX_PASSAGES) continue;
            const cost = selected.has(passage) ? 0 : passage.text.length + passage.label.length + PASSAGE_OVERHEAD;
            if (rank > 0 && cost > state.room) {
                if (rank < MAX_PASSAGES) skipped.add(passage);
                continue;
            }
            selected.add(passage);
            state.taken++;
            state.room -= cost;
        }
    }
    return { selected: asked.filter((passage) => selected.has(passage)), skipped: asked.filter((passage) => skipped.has(passage) && !selected.has(passage)) };
}

const lineRange = ([from, to]: [number, number]) => `L${from}–${to}`;

function format(selected: Passage[], skipped: Passage[]): string {
    if (selected.length === 0) return NOTHING_FOUND;
    const blocks = selected.map(({ label, text, archive }) => `[${label}; archive ${lineRange(archive)}]\n${text}`);
    const ranges = new Set(skipped.map(({ archive }) => lineRange(archive)));
    if (ranges.size > 0) blocks.push(`Also relevant but not returned for space: archive ${[...ranges].join(", ")}.`);
    return blocks.join("\n\n");
}

export function registerRecall(pi: ExtensionAPI, model: DecisionModel): void {
    pi.registerTool({
        name: "recall",
        label: "Recall",
        description: "Ask the session archive. After a compaction, parts of the earlier session are cut from your context and a note marks each cut. "
            + "recall takes plain questions and returns the original passages of the earlier session that hold the answers, with their archive lines. "
            + "When cut notes hide something you need, call recall before rereading files or guessing.",
        promptSnippet: "Get back what a compaction cut from this session: ask plain questions, get the original passages that answer them",
        promptGuidelines: [
            'When your context has cut notes ("… omitted …; archive L…") that hide an exact name, value, piece of code, or output you need, call recall before rereading files or guessing.',
        ],
        parameters: Type.Object({
            questions: Type.Array(Type.String({ minLength: 1 }), { minItems: 1, maxItems: MAX_QUESTIONS, description: "Each thing you need to know, as a plain question." }),
        }),
        async execute(_toolCallId, params, signal, _onUpdate, ctx) {
            const questions = params.questions.map((question) => question.trim());
            if (questions.length < 1 || questions.length > MAX_QUESTIONS || questions.includes("")) throw new Error(`questions must hold 1 to ${MAX_QUESTIONS} nonblank strings`);
            const { sessionManager, modelRegistry } = ctx;
            if (sessionManager.getSessionFile() === undefined) throw new Error("recall has no archive: this session is not saved (--no-session).");
            const archive = buildArchive(sessionManager.getEntries());
            let path: string;
            try {
                path = writeArchive(sessionManager.getSessionId(), archive.text);
            } catch (error) {
                throw new Error(`recall could not write the archive: ${error instanceof Error ? error.message : String(error)}`);
            }
            const transcript = readBranch(sessionManager.getBranch(), archive);
            const asked = candidates(transcript, contextText(sessionManager.buildSessionProjection().messages));
            let scores: Scores;
            try {
                scores = await ask(modelRegistry, model, planRecall(model, transcript, asked, questions), signal);
            } catch (error) {
                if (!(error instanceof DecisionRequestError)) throw error;
                throw new Error(`recall failed: ${error.message}. The full session text is in ${path}; read it by line number.`);
            }
            const { selected, skipped } = select(asked, scores, questions.length);
            return {
                content: [{ type: "text", text: format(selected, skipped) }],
                details: { archive: path, passages: selected.map(({ id, archive: lines }) => ({ id, archive: lines })) },
            };
        },
    });
}

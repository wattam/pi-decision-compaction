import { getCurrentSystemMessage, type SystemMessage } from "@earendil-works/pi-ai";
import { buildSessionProjection, sessionEntryToContextMessages, type CompactionEntry, type ExtensionContext, type FileOperations, type SessionBoundaryDraft, type SessionEntry } from "@earendil-works/pi-coding-agent";
import { ask, type Meter, type Scores } from "./classifier.ts";
import type { DecisionModel } from "./config.ts";
import { collectFileOps } from "./pi-compaction.ts";
import { prune } from "./prune.ts";
import { editedBranch, messageChars, readBranch, systemChars, type AgentMessage } from "./transcript.ts";

/** Share of the limit for the newest messages. */
const TAIL_SHARE = 0.25;
/** Characters kept free at `turn_end` for entries of later handlers. */
const TURN_END_RESERVE = 500;
/** Characters per token of the chat model without usable usage data. Below the usual 2.1 to 4, so that the kept size is rather too small. */
const DEFAULT_DENSITY = 2;
/** Plausible characters per token. */
const MIN_DENSITY = 1;
const MAX_DENSITY = 6;

export interface OwnDetails {
    /** Version 2 decision compactions hold the complete message for the model. Pi wraps those of version 1. */
    version: 1 | 2;
    kind: "decision" | "pi";
}
/** Scores in the order of `labels`, by question ID. Questions without a valid answer are left out. */
export interface SavedScores {
    labels: string[];
    byId: Record<string, number[]>;
}
/** What a run of the decision model did, saved for analysis. */
export interface Attempt extends Meter {
    model: string;
    durationMs: number;
    /** Missing when the requests did not succeed. */
    scores?: SavedScores;
}
/** Why Pi compacts instead, and the attempt before it if there was one. */
export interface Fallback {
    reason: string;
    attempt?: Attempt;
}
/** What is written to `details.decisionCompaction`. Only the fields of `OwnDetails` are read again. */
export type SavedDetails = { version: 2; kind: "decision"; attempt: Attempt } | ({ version: 2; kind: "pi" } & Fallback);
export interface FileLists {
    readFiles: string[];
    modifiedFiles: string[];
}
export interface DecisionInput {
    ctx: ExtensionContext;
    model: DecisionModel;
    trigger: number;
    keepShare: number;
    atTurnEnd: boolean;
    drafts: SessionBoundaryDraft[];
    instructions?: string;
    signal: AbortSignal | undefined;
    /** Filled in during the run, so that it is also complete after an error. */
    attempt: Attempt;
}
export type DecisionOutcome =
    | { kind: "none"; reason: string }
    | { kind: "done"; summary: string; firstKeptEntryId: string; files: FileLists };

export function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === "object" && value !== null && !Array.isArray(value);
}

function strings(value: unknown): string[] {
    return Array.isArray(value) ? value.filter((item) => typeof item === "string") : [];
}

/** The file lists of a compaction's details, which any extension may have written. */
export function fileLists(details: unknown): FileLists {
    const { readFiles, modifiedFiles } = isRecord(details) ? details : {};
    return { readFiles: strings(readFiles), modifiedFiles: strings(modifiedFiles) };
}

/** The details of a compaction made by this extension. */
export function ownDetails(entry: SessionEntry): OwnDetails | undefined {
    if (entry.type !== "compaction" || !isRecord(entry.details) || !isRecord(entry.details.decisionCompaction)) return undefined;
    const { version, kind } = entry.details.decisionCompaction;
    if ((version !== 1 && version !== 2) || (kind !== "decision" && kind !== "pi")) return undefined;
    return { version, kind };
}

/** Whether the summary of an entry is the complete message for the model. */
export function isTranscript(entry: SessionEntry): boolean {
    const own = ownDetails(entry);
    return own?.version === 2 && own.kind === "decision";
}

function savedScores(scores: Scores): SavedScores {
    // All questions of a compaction have the same labels.
    const labels = Object.keys(Object.values(scores)[0] ?? {});
    const byId = Object.entries(scores).map(([id, given]) => [id, labels.map((label) => Math.round(given[label] * 1_000) / 1_000)]);
    return { labels, byId: Object.fromEntries(byId) };
}

/** What one branch entry adds to the context, in the order of the transcript. */
interface Visible {
    id: string;
    messages: AgentMessage[];
    /** 0 when the entry is not visible. */
    chars: number;
}

function visibleEntries(branch: SessionEntry[], drafts: SessionBoundaryDraft[]): Visible[] {
    return editedBranch(branch, drafts).map(({ entry, edit }) => {
        const messages = edit === "removed" ? [] : sessionEntryToContextMessages(entry);
        return { id: entry.id, messages, chars: messageChars(messages) };
    });
}

const hasRole = ({ chars, messages }: Visible, role: AgentMessage["role"]) => chars > 0 && messages.some((message) => message.role === role);

/** Index of the last result whose call is not kept, or -1. */
function lastOrphan(entries: Visible[], start: number): number {
    const calls = new Set<string>();
    let orphan = -1;
    for (let index = start; index < entries.length; index++) {
        for (const message of entries[index].messages) {
            if (message.role === "assistant") {
                for (const block of message.content ?? []) if (block.type === "toolCall") calls.add(block.id);
            } else if (message.role === "toolResult" && !calls.delete(message.toolCallId)) {
                orphan = index;
            }
        }
    }
    return orphan;
}

/** Index of the first entry that stays unchanged. It is visible and no later result lacks its call. */
function findTail(entries: Visible[], room: number, draftChars: number): number | undefined {
    const lastTurn = entries.map((entry) => hasRole(entry, "assistant")).lastIndexOf(true);
    if (lastTurn < 0) return undefined;
    const isStart = (entry: Visible) => entry.chars > 0 && !hasRole(entry, "toolResult");
    const startFrom = (from: number) => {
        const start = entries.findIndex((entry, index) => index >= from && isStart(entry));
        return start < 0 || start > lastTurn ? lastTurn : start;
    };
    let from = entries.length;
    for (let size = draftChars; from > 0 && size + entries[from - 1].chars <= room; from--) size += entries[from - 1].chars;
    let start = startFrom(from);
    for (let orphan = lastOrphan(entries, start); orphan >= 0; orphan = lastOrphan(entries, start)) {
        if (orphan > lastTurn) return undefined;
        start = startFrom(orphan + 1);
    }
    return start;
}

function draftSize(drafts: SessionBoundaryDraft[]): number {
    const messages = drafts.filter((draft) => draft.type === "custom_message").map((draft): AgentMessage => ({ ...draft, role: "custom", timestamp: 0 }));
    return messageChars(messages);
}

function listFiles(entries: Visible[]): FileLists {
    const files: FileOperations = { read: new Set(), written: new Set(), edited: new Set() };
    collectFileOps(entries.flatMap(({ messages }) => messages), files);
    const modified = new Set([...files.written, ...files.edited]);
    return { readFiles: [...files.read].filter((path) => !modified.has(path)).sort(), modifiedFiles: [...modified].sort() };
}

const INTRODUCTION = "The conversation history before this point was compacted into the following transcript.\n\n"
    + "- Tool inputs and outputs were truncated.\n"
    + "- User messages were preserved in full.\n"
    + "- Some assistant and extension messages were removed.";
const TRANSCRIPT_END = "\n\n</transcript>";

function fileSection(tag: string, paths: string[]): string {
    return paths.length ? `\n\n<${tag}>\n${paths.join("\n")}\n</${tag}>` : "";
}

/** The complete message for the model. */
function formatTranscript(text: string, { modifiedFiles }: FileLists): string {
    return `${INTRODUCTION}\n\n<transcript>\n\n<session>\n${text}\n</session>${fileSection("modified-files", modifiedFiles)}${TRANSCRIPT_END}`;
}

/** The summary of a compaction without the file lists that were appended to it. Equal text elsewhere in it stays. */
export function withoutFileLists(entry: CompactionEntry): string {
    const { summary, details } = entry;
    const { readFiles, modifiedFiles } = fileLists(details);
    const modified = fileSection("modified-files", modifiedFiles);
    const [lists, end] = isTranscript(entry) ? [modified, TRANSCRIPT_END] : [fileSection("read-files", readFiles) + modified, ""];
    return lists && summary.endsWith(lists + end) ? summary.slice(0, -(lists + end).length) + end : summary;
}

/** What the chat model's tokens hold, measured on the session. */
export interface ChatEstimate {
    charsPerToken: number;
    /** Tokens of the system prompt and the tools. */
    overhead: number;
}

/**
 * Compares the context size that each response reports with the characters that were in its context, system prompt and tools included, and takes the
 * median. Only responses of the newest model count, and only after the latest compaction or context edit, because older ones had another context.
 * `keepsSystemMessages` tells whether the model gets later system messages in place. Otherwise Pi merges them into the first one.
 */
export function estimateChat(branch: SessionEntry[], keepsSystemMessages: boolean): ChatEstimate {
    const changed = branch.findLastIndex(({ type }) => type === "compaction" || type === "context_edit");
    const comparable = new Set(branch.slice(changed + 1).map(({ id }) => id));
    const systems: SystemMessage[] = [];
    const currentSystemChars = () => {
        const current = getCurrentSystemMessage(systems);
        return current ? systemChars(current) : 0;
    };
    let system = 0;
    let conversation = 0;
    const samples: { model: string; density: number }[] = [];
    for (const { sourceEntry, messages } of buildSessionProjection(branch).entries) {
        for (const message of messages) {
            if (message.role === "system") {
                systems.push(message);
                system = keepsSystemMessages ? system + systemChars(message) : currentSystemChars();
                continue;
            }
            if (message.role === "assistant" && comparable.has(sourceEntry.id) && message.stopReason !== "aborted" && message.stopReason !== "error") {
                // The output is not part of the context that was sent. Pi reports cached tokens apart from `input`.
                const { input, cacheRead, cacheWrite } = message.usage;
                const tokens = input + cacheRead + cacheWrite;
                if (tokens > 0) samples.push({ model: `${message.provider}/${message.model}`, density: (system + conversation) / tokens });
            }
            conversation += messageChars([message]);
        }
    }
    const densities = samples.filter(({ model }) => model === samples.at(-1)?.model).map(({ density }) => density).sort((a, b) => a - b);
    const middle = densities.length / 2;
    const median = densities.length ? (densities[Math.ceil(middle) - 1] + densities[Math.floor(middle)]) / 2 : DEFAULT_DENSITY;
    const charsPerToken = Math.min(MAX_DENSITY, Math.max(MIN_DENSITY, median));
    return { charsPerToken, overhead: currentSystemChars() / charsPerToken };
}

/** The size that the conversation may keep: `keepShare` of the room that the trigger leaves beside the system prompt and the tools. */
export function keptSize(ctx: ExtensionContext, trigger: number, keepShare: number): { tokens: number; chars: number } {
    const compat = ctx.model?.compat;
    const keepsSystemMessages = compat !== undefined && "supportsMidConvoSystemMessages" in compat && compat.supportsMidConvoSystemMessages === true;
    const { charsPerToken, overhead } = estimateChat(ctx.sessionManager.getBranch(), keepsSystemMessages);
    const tokens = Math.floor(keepShare * Math.max(0, trigger - overhead));
    return { tokens, chars: Math.floor(tokens * charsPerToken) };
}

/** Trims the conversation to the size that `keptSize` allows. `none` means that Pi should compact instead. */
export async function compactByDecision({ ctx, model, trigger, keepShare, atTurnEnd, drafts, instructions, signal, attempt }: DecisionInput): Promise<DecisionOutcome> {
    const { sessionManager, modelRegistry } = ctx;
    const branch = sessionManager.getBranch();
    const transcript = readBranch(branch, drafts);
    // Both lists have one element per branch entry except compactions, so they share indexes.
    const entries = visibleEntries(branch, drafts);

    const limit = keptSize(ctx, trigger, keepShare).chars;
    const draftChars = draftSize(drafts);
    const tail = findTail(entries, limit * TAIL_SHARE, draftChars);
    if (tail === undefined) return { kind: "none", reason: "no newest messages can stay unchanged" };
    if (!transcript.entries.slice(0, tail).some(({ items }) => items.length > 0)) return { kind: "none", reason: "nothing is before the newest messages" };

    const files = listFiles(entries.slice(0, tail));
    const tailChars = entries.slice(tail).reduce((sum, { chars }) => sum + chars, draftChars);
    const room = limit - (atTurnEnd ? TURN_END_RESERVE : 0) - tailChars - formatTranscript("", files).length;
    if (room <= 0) return { kind: "none", reason: "the newest messages leave no room" };

    const result = await prune({
        transcript, tail, room, instructions, window: model.contextWindow, modelId: model.id,
        async ask(requests) {
            const scores = await ask(modelRegistry, model, requests, signal, attempt);
            attempt.scores = savedScores(scores);
            return scores;
        },
    });
    if (result.kind !== "trimmed") return { kind: "none", reason: result.kind === "nothing" ? "nothing would be cut" : "the result is over the limit" };
    signal?.throwIfAborted();
    return { kind: "done", summary: formatTranscript(result.text, files), firstKeptEntryId: entries[tail].id, files };
}

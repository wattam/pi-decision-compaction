import { getCurrentSystemMessage, type SystemMessage } from "@earendil-works/pi-ai";
import { buildSessionProjection, sessionEntryToContextMessages, type ExtensionContext, type FileOperations, type SessionBoundaryDraft, type SessionEntry } from "@earendil-works/pi-coding-agent";
import { archivePath, writeArchive } from "./archive.ts";
import { ask, type Meter, type Scores } from "./classifier.ts";
import type { DecisionModel } from "./config.ts";
import { collectFileOps } from "./pi-compaction.ts";
import { prune } from "./prune.ts";
import { buildArchive, editedBranch, messageChars, readBranch, systemChars, type AgentMessage } from "./transcript.ts";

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
    version: 1;
    kind: "decision" | "pi";
    archive?: string;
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
export type SavedDetails = (OwnDetails & { kind: "decision"; attempt: Attempt }) | (OwnDetails & { kind: "pi" } & Fallback);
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
    | { kind: "done"; summary: string; firstKeptEntryId: string; files: FileLists; archive: string };

export class ArchiveError extends Error {}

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
    const { version, kind, archive } = entry.details.decisionCompaction;
    if (version !== 1 || (kind !== "decision" && kind !== "pi")) return undefined;
    if (archive !== undefined && typeof archive !== "string") return undefined;
    return { version, kind, ...(archive === undefined ? {} : { archive }) };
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

/** The exact suffix Pi also appends to its own summaries. */
export function fileSuffix({ readFiles, modifiedFiles }: FileLists): string {
    const read = readFiles.length ? `\n\n<read-files>\n${readFiles.join("\n")}\n</read-files>` : "";
    const modified = modifiedFiles.length ? `\n\n<modified-files>\n${modifiedFiles.join("\n")}\n</modified-files>` : "";
    return read + modified;
}

function formatSummary(text: string, archive: string, files: FileLists): string {
    const sections = [
        "What follows is not a summary. It is the session before this point in its own words, cut to size: parts of tool outputs, tool inputs and, for lack of space, messages of the assistant and of extensions were taken out. "
        + "The user's messages are complete. "
        + "A note in square brackets marks each cut and gives its lines in the session archive, where the full text still is.\n"
        + "To get something back, call the recall tool with plain questions. It returns the original passages that answer them. "
        + `The archive is the file ${archive}, readable by line number.`,
        `<session>\n${text}\n</session>`,
    ];
    return sections.join("\n\n") + fileSuffix(files);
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
    const archive = buildArchive(sessionManager.getEntries());
    const transcript = readBranch(branch, archive, drafts);
    // Both lists have one element per branch entry except compactions, so they share indexes.
    const entries = visibleEntries(branch, drafts);

    const limit = keptSize(ctx, trigger, keepShare).chars;
    const draftChars = draftSize(drafts);
    const tail = findTail(entries, limit * TAIL_SHARE, draftChars);
    if (tail === undefined) return { kind: "none", reason: "no newest messages can stay unchanged" };
    if (!transcript.entries.slice(0, tail).some(({ items }) => items.length > 0)) return { kind: "none", reason: "nothing is before the newest messages" };

    const sessionId = sessionManager.getSessionId();
    const path = archivePath(sessionId);
    const files = listFiles(entries.slice(0, tail));
    const tailChars = entries.slice(tail).reduce((sum, { chars }) => sum + chars, draftChars);
    const room = limit - (atTurnEnd ? TURN_END_RESERVE : 0) - tailChars - formatSummary("", path, files).length;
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
    try {
        writeArchive(sessionId, archive.text);
    } catch (error) {
        throw new ArchiveError(`the archive could not be written: ${error instanceof Error ? error.message : String(error)}`);
    }
    return { kind: "done", summary: formatSummary(result.text, path, files), firstKeptEntryId: entries[tail].id, files, archive: path };
}

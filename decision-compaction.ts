import { sessionEntryToContextMessages, type ExtensionContext, type FileOperations, type SessionBoundaryDraft, type SessionEntry } from "@earendil-works/pi-coding-agent";
import { archivePath, writeArchive } from "./archive.ts";
import { ask } from "./classifier.ts";
import { CHARS_PER_TOKEN, type DecisionModel } from "./config.ts";
import { collectFileOps } from "./pi-compaction.ts";
import { prune, type Cut } from "./prune.ts";
import { buildArchive, editedBranch, messageChars, readBranch, type AgentMessage } from "./transcript.ts";

/** Share of the limit for the newest messages. */
const TAIL_SHARE = 0.25;
/** Characters kept free at `turn_end` for entries of later handlers. */
const TURN_END_RESERVE = 500;

export interface OwnDetails {
    version: 1;
    kind: "decision" | "pi";
    archive?: string;
    cut?: Cut;
}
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
}
export type DecisionOutcome =
    | { kind: "none" }
    | { kind: "done"; summary: string; firstKeptEntryId: string; details: FileLists & { decisionCompaction: OwnDetails } };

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

function isCut(value: unknown): value is Cut {
    return isRecord(value) && Object.values(value).every((scores) => Array.isArray(scores) && scores.length === 2 && scores.every(Number.isFinite));
}

/** The details of a compaction made by this extension. */
export function ownDetails(entry: SessionEntry): OwnDetails | undefined {
    if (entry.type !== "compaction" || !isRecord(entry.details) || !isRecord(entry.details.decisionCompaction)) return undefined;
    const { version, kind, archive, cut } = entry.details.decisionCompaction;
    if (version !== 1 || (kind !== "decision" && kind !== "pi")) return undefined;
    if (archive !== undefined && typeof archive !== "string") return undefined;
    if (cut !== undefined && !isCut(cut)) return undefined;
    return { version, kind, ...(archive === undefined ? {} : { archive }), ...(cut === undefined ? {} : { cut }) };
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
        "What follows is not a summary. It is the session before this point in its own words, cut to size: tool outputs and tool inputs that the remaining work no longer needs were taken out. "
        + "A note in square brackets marks each cut and gives its lines in the session archive, where the full text still is.\n"
        + "To get something back, call the recall tool with plain questions. It returns the original passages that answer them. "
        + `The archive is the file ${archive}, readable by line number.`,
        `<session>\n${text}\n</session>`,
    ];
    return sections.join("\n\n") + fileSuffix(files);
}

/** Trims the session to `keepShare * trigger`. `none` means that Pi should compact instead. */
export async function compactByDecision({ ctx, model, trigger, keepShare, atTurnEnd, drafts, instructions, signal }: DecisionInput): Promise<DecisionOutcome> {
    const { sessionManager, modelRegistry } = ctx;
    const branch = sessionManager.getBranch();
    const archive = buildArchive(sessionManager.getEntries());
    const transcript = readBranch(branch, archive, drafts);
    // Both lists have one element per branch entry except compactions, so they share indexes.
    const entries = visibleEntries(branch, drafts);

    const limit = Math.floor(keepShare * trigger * CHARS_PER_TOKEN);
    const draftChars = draftSize(drafts);
    const tail = findTail(entries, limit * TAIL_SHARE, draftChars);
    if (tail === undefined || !transcript.entries.slice(0, tail).some(({ items }) => items.length > 0)) return { kind: "none" };

    const sessionId = sessionManager.getSessionId();
    const path = archivePath(sessionId);
    const files = listFiles(entries.slice(0, tail));
    const tailChars = entries.slice(tail).reduce((sum, { chars }) => sum + chars, draftChars);
    const room = limit - (atTurnEnd ? TURN_END_RESERVE : 0) - tailChars - formatSummary("", path, files).length;
    if (room <= 0) return { kind: "none" };

    const prior = branch.map(ownDetails).filter((details) => details?.kind === "decision").at(-1)?.cut ?? {};
    const result = await prune({
        transcript, tail, room, prior, instructions, window: model.contextWindow, modelId: model.id,
        ask: (requests) => ask(modelRegistry, model, requests, signal),
    });
    if (result.kind !== "trimmed") return { kind: "none" };
    signal?.throwIfAborted();
    try {
        writeArchive(sessionId, archive.text);
    } catch (error) {
        throw new ArchiveError(`the archive could not be written: ${error instanceof Error ? error.message : String(error)}`);
    }
    return {
        kind: "done", summary: formatSummary(result.text, path, files), firstKeptEntryId: entries[tail].id,
        details: { ...files, decisionCompaction: { version: 1, kind: "decision", archive: path, cut: result.cut } },
    };
}

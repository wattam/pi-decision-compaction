import {
    buildSessionProjection, compact, findCutPoint, getLatestCompactionEntry, SettingsManager,
    type CompactionEntryDraft, type ExtensionAPI, type ExtensionContext, type FileOperations, type ProjectedSessionEntry, type SessionBeforeCompactEvent, type SessionBoundaryDraft, type SessionEntry,
} from "@earendil-works/pi-coding-agent";
import { combineUsage } from "./classifier.ts";
import type { CompactionLimits } from "./config.ts";
import { fileLists, fileSuffix, isRecord, ownDetails, type Fallback, type SavedDetails } from "./decision-compaction.ts";
import { shellFiles } from "./shell-files.ts";
import type { AgentMessage } from "./transcript.ts";

type Preparation = SessionBeforeCompactEvent["preparation"];

/** Pi's timeout value for "no timeout". */
const NO_TIMEOUT_MS = 2_147_483_647;

function addFileOp(name: string, args: unknown, succeeded: boolean, fileOps: FileOperations): void {
    if (!isRecord(args)) return;
    const { path, command } = args;
    if (name === "bash" && typeof command === "string") {
        const { read, modified } = shellFiles(command, succeeded);
        for (const file of read) fileOps.read.add(file);
        for (const file of modified) fileOps.edited.add(file);
    }
    if (typeof path !== "string" || path === "") return;
    if (name === "read") fileOps.read.add(path);
    else if (name === "write") fileOps.written.add(path);
    else if (name === "edit") fileOps.edited.add(path);
}

/** Adds the files of tool calls and of their shell commands, including calls made from codemode scripts. */
export function collectFileOps(messages: AgentMessage[], fileOps: FileOperations): void {
    const succeeded = new Set<string>();
    for (const message of messages) if (message.role === "toolResult" && !message.isError) succeeded.add(message.toolCallId);
    for (const message of messages) {
        if (message.role === "toolResult") {
            for (const call of message.nestedCalls?.calls ?? []) addFileOp(call.name, call.arguments, call.status === "ok", fileOps);
        } else if (message.role === "assistant") {
            for (const block of message.content ?? []) if (block.type === "toolCall") addFileOp(block.name, block.arguments, succeeded.has(block.id), fileOps);
        }
    }
}

function addFileLists(details: unknown, fileOps: FileOperations): void {
    const { readFiles, modifiedFiles } = fileLists(details);
    for (const path of readFiles) fileOps.read.add(path);
    for (const path of modifiedFiles) fileOps.edited.add(path);
}

/**
 * Carries the file lists of the latest compaction in `fileOps` only. Pi ignores those of compactions made by extensions, so this adds those of this
 * extension. The lists are cut from the previous summary, because the chat model can copy them into the new one, to which Pi appends the cumulative lists.
 */
export function inheritFileOps(branch: SessionEntry[], preparation: Preparation): void {
    const entry = getLatestCompactionEntry(branch);
    if (!entry) return;
    if (ownDetails(entry)) addFileLists(entry.details, preparation.fileOps);
    else if (entry.fromHook) return;
    const { previousSummary } = preparation;
    if (previousSummary !== entry.summary) return;
    const suffix = fileSuffix(fileLists(entry.details));
    if (suffix && previousSummary.endsWith(suffix)) preparation.previousSummary = previousSummary.slice(0, -suffix.length);
}

/** The branch with the draft edits appended as if they were saved. */
function withDraftEdits(branch: SessionEntry[], drafts: SessionBoundaryDraft[]): SessionEntry[] {
    const entries = [...branch];
    for (const draft of drafts) {
        if (draft.type !== "context_edit") continue;
        entries.push({ ...draft, id: `draft-${entries.length - branch.length + 1}`, parentId: entries.at(-1)?.id ?? null, timestamp: new Date().toISOString() });
    }
    return entries;
}

/** An entry that `findCutPoint` reads like the projected one. */
function toCutPointEntry({ sourceEntry, messages: [message] }: ProjectedSessionEntry): SessionEntry {
    if (sourceEntry.type === "compaction") return { ...sourceEntry, summary: "", systemMessage: undefined };
    if (!message) {
        const { id, parentId, timestamp } = sourceEntry;
        return { type: "custom", customType: "omitted", id, parentId, timestamp };
    }
    if (sourceEntry.type === "message") return { ...sourceEntry, message };
    if (sourceEntry.type === "custom_message" && message.role === "custom") return { ...sourceEntry, content: message.content };
    return sourceEntry;
}

function conversation(entries: ProjectedSessionEntry[]): AgentMessage[] {
    return entries.filter(({ sourceEntry }) => sourceEntry.type !== "compaction").flatMap(({ messages }) => messages).filter(({ role }) => role !== "system");
}

/** Pi's `prepareCompaction`, which is not exported, with draft edits applied and the file lists of this extension inherited. */
export function rebuildPreparation(branch: SessionEntry[], drafts: SessionBoundaryDraft[], settings: CompactionLimits, tokensBefore: number): Preparation | undefined {
    if (branch.at(-1)?.type === "compaction") return undefined;
    const projected = buildSessionProjection(withDraftEdits(branch, drafts)).entries;
    const previousIndex = projected.findIndex(({ sourceEntry, messages }) => sourceEntry.type === "compaction" && messages.length > 0);
    const previousEntry = projected[previousIndex]?.sourceEntry;
    const previous = previousEntry?.type === "compaction" ? previousEntry : undefined;
    const start = previousIndex + 1;

    const cut = findCutPoint(projected.map(toCutPointEntry), start, projected.length, settings.keepRecentTokens);
    const firstKeptEntryId = projected[cut.firstKeptEntryIndex]?.sourceEntry.id;
    if (!firstKeptEntryId) return undefined;
    const messagesToSummarize = conversation(projected.slice(start, cut.isSplitTurn ? cut.turnStartIndex : cut.firstKeptEntryIndex));
    const turnPrefixMessages = cut.isSplitTurn ? conversation(projected.slice(cut.turnStartIndex, cut.firstKeptEntryIndex)) : [];
    if (messagesToSummarize.length === 0 && turnPrefixMessages.length === 0) return undefined;

    const fileOps: FileOperations = { read: new Set(), written: new Set(), edited: new Set() };
    if (previous && !previous.fromHook) addFileLists(previous.details, fileOps);
    collectFileOps([...messagesToSummarize, ...turnPrefixMessages], fileOps);
    const preparation = { firstKeptEntryId, messagesToSummarize, turnPrefixMessages, isSplitTurn: cut.isSplitTurn, tokensBefore, previousSummary: previous?.summary, fileOps, settings };
    inheritFileOps(branch, preparation);
    return preparation;
}

/** Runs Pi's compaction with the request settings that Pi itself would use. The usage includes the attempt before it. */
export async function runPiCompaction(
    pi: ExtensionAPI, ctx: ExtensionContext, preparation: Preparation, signal: AbortSignal | undefined, fallback: Fallback,
): Promise<CompactionEntryDraft> {
    if (!ctx.model) throw new Error("No model selected");
    const { retry, httpIdleTimeoutMs } = pi.getSettings();
    const manager = SettingsManager.inMemory({ retry, httpIdleTimeoutMs });
    const provider = manager.getProviderRetrySettings();
    const idle = manager.getHttpIdleTimeoutMs();
    const { summary, firstKeptEntryId, usage, details } = await compact(
        preparation, ctx.model, undefined, undefined, undefined, signal, pi.getThinkingLevel(),
        (model, context, options) => ctx.modelRegistry.streamSimple(model, context, {
            ...options,
            timeoutMs: options?.timeoutMs ?? provider.timeoutMs ?? (idle === 0 ? NO_TIMEOUT_MS : idle),
            maxRetries: options?.maxRetries ?? provider.maxRetries,
            maxRetryDelayMs: options?.maxRetryDelayMs ?? provider.maxRetryDelayMs,
        }),
        undefined, manager.getRetrySettings(),
    );
    const decisionCompaction: SavedDetails = { version: 1, kind: "pi", ...fallback };
    return {
        type: "compaction", summary, firstKeptEntryId, usage: combineUsage(fallback.attempt?.usage, usage),
        details: { ...(isRecord(details) ? details : {}), ...fileLists(details), decisionCompaction },
    };
}

import { createHash } from "node:crypto";
import type { SystemMessage } from "@earendil-works/pi-ai";
import { sessionEntryToContextMessages, type ContextEditableContent, type ContextEditEntry, type SessionBoundaryDraft, type SessionEntry } from "@earendil-works/pi-coding-agent";

export type AgentMessage = ReturnType<typeof sessionEntryToContextMessages>[number];
type BashMessage = Extract<AgentMessage, { role: "bashExecution" }>;

/** One piece of an item: `body.slice(from, to)`, its line end included. Lines and archive lines count from 1. */
export interface Part {
    id: string;
    from: number;
    to: number;
    lines: [number, number];
    archive: [number, number];
}

export interface Item {
    id: string;
    /** `extension` is a message that an extension added, `branch` the summary of a branch that was left. */
    kind: "user" | "text" | "extension" | "branch" | "call" | "result";
    entryId: string;
    /** Links a call and its result. */
    callId?: string;
    toolName?: string;
    body: string;
    /** The whole body in order, at least one. */
    parts: Part[];
    archive: [number, number];
    /** Changes when archive lines of another branch lie between two items. */
    segment: number;
}

export interface Archive {
    text: string;
    /** Items by entry ID. Empty for an entry that only has a placeholder line. */
    items: Map<string, Item[]>;
    order: string[];
    ranges: Map<string, [number, number]>;
}

export interface Transcript {
    entries: { entry: SessionEntry; items: Item[]; hidden: boolean }[];
}

/** Target size of a piece in characters. */
export const CHUNK = 2_000;
const IMAGE_CHARS = 4_500;
const MESSAGE_OVERHEAD = 12;

/** Whether a cut before `at` would separate the two halves of a surrogate pair. */
export function splitsPair(text: string, at: number): boolean {
    return /^[\uD800-\uDBFF][\uDC00-\uDFFF]$/.test(text.slice(Math.max(0, at - 1), at + 1));
}

/** End of the longest beginning of a text up to `limit` that does not split a surrogate pair. */
export function headEnd(text: string, limit: number): number {
    return splitsPair(text, limit) ? limit - 1 : limit;
}

/** Pieces of about `size` characters ending at line ends. A longer line is cut at `size`, but never inside a surrogate pair. Adapted from Drexpactor. */
export function pieces(body: string, size: number): { from: number; to: number; lines: [number, number] }[] {
    const out: { from: number; to: number; lines: [number, number] }[] = [];
    let start = 0;
    let startLine = 1;
    let line = 1;
    let position = 0;
    let midLine = false;
    if (body.length > size * 1.5) {
        let lineEnd = 0;
        while (position < body.length) {
            if (position === lineEnd) {
                const newline = body.indexOf("\n", position);
                lineEnd = newline < 0 ? body.length : newline + 1;
            }
            let end = headEnd(body, Math.min(lineEnd, position + size));
            // A pair that is longer than `size` stays whole, so that every step moves on.
            if (end === position) end += 2;
            if (position > start && end - start > size) {
                out.push({ from: start, to: position, lines: [startLine, midLine ? line : line - 1] });
                start = position;
                startLine = line;
            }
            position = end;
            midLine = end !== lineEnd;
            if (!midLine) line++;
        }
    }
    const total = Math.max(1, body.split("\n").length - (body.endsWith("\n") ? 1 : 0));
    out.push({ from: start, to: body.length, lines: [startLine, Math.max(startLine, total)] });
    return out;
}

/** End of a slice without its one trailing line end. */
export function trimmedEnd(body: string, from: number, to: number): number {
    return to > from && body[to - 1] === "\n" ? to - 1 : to;
}

export function sliceText(body: string, { from, to }: { from: number; to: number }): string {
    return body.slice(from, trimmedEnd(body, from, to));
}

export function bodyText(content: ContextEditableContent | null | undefined): string {
    if (typeof content === "string") return content;
    const texts: string[] = [];
    for (const block of content ?? []) {
        if (block.type === "text") texts.push(block.text);
        else if (block.type === "image") texts.push("[image omitted]");
    }
    return texts.join("\n");
}

export function callBody(args: unknown): string {
    return JSON.stringify(args ?? {});
}

export function bashCallBody(message: Pick<BashMessage, "command">): string {
    return JSON.stringify({ command: message.command });
}

/** The output with the notes that Pi shows the model. */
export function bashResultBody(message: BashMessage): string {
    const texts = [message.output];
    if (message.cancelled) texts.push("(command cancelled)");
    else if (typeof message.exitCode === "number" && message.exitCode !== 0) texts.push(`Command exited with code ${message.exitCode}`);
    if (message.truncated) {
        if (message.fullOutputPath) texts.push(`[Output truncated. Full output: ${message.fullOutputPath}]`);
        else if (message.fullOutputError) texts.push(`[Output truncated. Could not save the full output: ${message.fullOutputError}]`);
        else texts.push("[Output truncated]");
    }
    return texts.filter(Boolean).join("\n");
}

/** The items of one entry. They depend only on the entry. `buildArchive` fills in the archive ranges of the parts. */
export function readEntry(entry: SessionEntry): Omit<Item, "archive" | "segment">[] {
    const { id } = entry;
    const item = (kind: Item["kind"], body: string, itemId = id) => ({
        id: itemId, kind, entryId: id, body,
        parts: pieces(body, CHUNK).map((piece, index): Part => ({ id: `${itemId}.${index + 1}`, ...piece, archive: [0, 0] })),
    });
    const call = (n: number, callId: string, toolName: string, body: string) => ({ ...item("call", body, `${id}.c${n}`), callId, toolName });
    const result = (callId: string, toolName: string, body: string) => ({ ...item("result", body), callId, toolName });
    const extension = (body: string) => (body.trim() ? [item("extension", body)] : []);

    if (entry.type === "branch_summary") return [item("branch", entry.summary)];
    if (entry.type === "custom_message") return extension(bodyText(entry.content));
    if (entry.type !== "message") return [];
    const { message } = entry;
    switch (message.role) {
        case "user":
            return [item("user", bodyText(message.content))];
        case "custom":
            return extension(bodyText(message.content));
        case "assistant": {
            const text = bodyText(message.content);
            const calls = (message.content ?? []).filter((block) => block.type === "toolCall");
            return [
                ...(text.trim() ? [item("text", text)] : []),
                ...calls.map((block, index) => call(index + 1, block.id, block.name, callBody(block.arguments))),
            ];
        }
        case "toolResult":
            return [result(message.toolCallId, message.toolName, bodyText(message.content))];
        case "bashExecution": {
            if (message.excludeFromContext) return [];
            const callId = `user-bash-${id}`;
            return [call(1, callId, "user_bash", bashCallBody(message)), result(callId, "user_bash", bashResultBody(message))];
        }
        default:
            return [];
    }
}

/** The text before an item's body in the archive and in decision-model requests. */
export function itemHeading(item: Pick<Item, "id" | "kind" | "toolName">): string {
    switch (item.kind) {
        case "user":
            return `[user ${item.id}] `;
        case "text":
            return `[assistant ${item.id}] `;
        case "extension":
            return `[extension message ${item.id}] `;
        case "branch":
            return `[summary of a left branch ${item.id}]\n`;
        case "call":
            return `[call ${item.id}] ${item.toolName} `;
        case "result":
            return `[output ${item.id}] ${item.toolName}\n`;
    }
}

/** Names an item in questions to the decision model. */
export function itemName({ kind, id }: Item): string {
    switch (kind) {
        case "user":
            return `the user's message ${id}`;
        case "text":
            return `the assistant's message ${id}`;
        case "extension":
            return `the extension message ${id}`;
        case "branch":
            return `the summary of a left branch ${id}`;
        case "call":
            return `the input of tool call ${id}`;
        case "result":
            return `tool output ${id}`;
    }
}

export function partHeading(part: Pick<Part, "id">): string {
    return `[part ${part.id}]\n`;
}

/** Whether a context edit can change the entry. */
function isEditable(entry: SessionEntry): boolean {
    return entry.type === "custom_message" || (entry.type === "message" && ["user", "assistant", "toolResult"].includes(entry.message.role));
}

/** The original text of all branches in session-file order. Lines of earlier entries never change. */
export function buildArchive(entries: SessionEntry[]): Archive {
    const lines: string[] = [];
    const items = new Map<string, Item[]>();
    const ranges = new Map<string, [number, number]>();
    const append = (text: string): [number, number] => {
        const from = lines.length + 1;
        for (const line of text.split("\n")) lines.push(line);
        return [from, lines.length];
    };
    const place = (item: Omit<Item, "archive" | "segment">): Item => {
        const from = lines.length + 1;
        let { parts } = item;
        if (item.kind === "result") {
            append(itemHeading(item).trimEnd());
            parts = parts.map((part) => {
                if (parts.length > 1) append(partHeading(part).trimEnd());
                return { ...part, archive: append(sliceText(item.body, part)) };
            });
        } else {
            const heading = itemHeading(item);
            append(heading + item.body);
            const first = heading.endsWith("\n") ? from + 1 : from;
            parts = parts.map((part) => ({ ...part, archive: [first + part.lines[0] - 1, first + part.lines[1] - 1] }));
        }
        return { ...item, parts, archive: [from, lines.length], segment: 0 };
    };
    for (const entry of entries) {
        const from = lines.length + 1;
        const placed = readEntry(entry).map(place);
        if (placed.length === 0) {
            if (!isEditable(entry)) continue;
            append(`[empty ${entry.id}]`);
        }
        items.set(entry.id, placed);
        ranges.set(entry.id, [from, lines.length]);
    }
    return { text: lines.map((line) => `${line}\n`).join(""), items, order: [...items.keys()], ranges };
}

/** A copy of an editable entry with other content, in the form Pi saves. */
function replaceContent(entry: SessionEntry, content: ContextEditableContent): SessionEntry {
    if (entry.type === "custom_message") return { ...entry, content } as SessionEntry;
    if (entry.type !== "message") return entry;
    const blocks = typeof content === "string" && entry.message.role !== "user" ? [{ type: "text", text: content }] : content;
    return { ...entry, message: { ...entry.message, content: blocks } } as SessionEntry;
}

function contentHash(entry: SessionEntry): string {
    const content = entry.type === "custom_message" ? entry.content : entry.type === "message" && "content" in entry.message ? entry.message.content : undefined;
    return createHash("sha256").update(JSON.stringify(content), "utf8").digest("hex").slice(0, 12);
}

/** The original entries of a branch without compactions, with the last saved or draft edit applied to each. */
export function editedBranch(branch: SessionEntry[], drafts: SessionBoundaryDraft[] = []): { entry: SessionEntry; edit?: "removed" | "replaced" }[] {
    const edits = new Map<string, ContextEditEntry["replacement"]>();
    for (const change of [...branch, ...drafts]) {
        if (change.type === "context_edit") edits.set(change.targetId, change.replacement);
    }
    return branch.filter(({ type }) => type !== "compaction").map((entry) => {
        const replacement = edits.get(entry.id);
        if (replacement === undefined || !isEditable(entry)) return { entry };
        if (replacement === null) return { entry, edit: "removed" };
        return { entry: replaceContent(entry, replacement.content), edit: "replaced" };
    });
}

/** The items of the active branch. `drafts` are edits that are not saved yet. */
export function readBranch(branch: SessionEntry[], archive: Archive, drafts?: SessionBoundaryDraft[]): Transcript {
    const onBranch = new Set(branch.map(({ id }) => id));
    const segments = new Map<string, number>();
    let segment = 0;
    for (const id of archive.order) {
        if (onBranch.has(id)) segments.set(id, segment);
        else segment++;
    }
    const entries = editedBranch(branch, drafts).map(({ entry, edit }) => {
        let items: Omit<Item, "segment">[] = [];
        const range = archive.ranges.get(entry.id);
        if (edit === undefined) {
            items = archive.items.get(entry.id) ?? [];
        } else if (edit === "replaced" && range) {
            // The range names the original entry. The archive does not hold the replacement.
            items = readEntry({ ...entry, id: `${entry.id}@${contentHash(entry)}` }).map((item) => ({
                ...item, entryId: entry.id, archive: range, parts: item.parts.map((part) => ({ ...part, archive: range })),
            }));
        }
        return {
            entry,
            items: items.map((item) => ({ ...item, segment: segments.get(entry.id) ?? 0 })),
            hidden: entry.type === "custom_message" && entry.customType === "harness",
        };
    });
    return { entries };
}

function contentChars(content: ContextEditableContent | null | undefined): number {
    if (typeof content === "string") return content.length;
    let chars = 0;
    for (const block of content ?? []) {
        if (block.type === "text") chars += block.text.length;
        else if (block.type === "thinking") chars += block.thinking.length;
        else if (block.type === "image") chars += IMAGE_CHARS;
        else chars += block.name.length + callBody(block.arguments).length;
    }
    return chars;
}

/** Characters that messages count toward the kept size. Only messages outside the context count 0. */
export function messageChars(messages: AgentMessage[]): number {
    let chars = 0;
    for (const message of messages) {
        if (message.role === "system" || (message.role === "bashExecution" && message.excludeFromContext)) continue;
        chars += MESSAGE_OVERHEAD;
        if (message.role === "bashExecution") chars += bashCallBody(message).length + bashResultBody(message).length;
        else if (message.role === "branchSummary" || message.role === "compactionSummary") chars += message.summary.length;
        else chars += contentChars(message.content);
    }
    return chars;
}

/** Characters of a system prompt and its tool definitions. */
export function systemChars({ content, sections = {}, toolsAdded }: SystemMessage): number {
    const sectionChars = Object.values(sections).reduce((sum, section) => sum + (section?.length ?? 0), 0);
    return contentChars(content) + sectionChars + (toolsAdded?.length ? JSON.stringify(toolsAdded).length : 0);
}

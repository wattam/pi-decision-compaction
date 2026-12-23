import { sliceText, type Item, type Part, type Transcript } from "./transcript.ts";

/** Texts up to this length are too common for a copy to mean anything. */
const MIN_COPY = 240;
/** Notes of Pi's `read` tool after an output that ends before the file does. */
const CONTINUES = /\[(?:Showing lines \d+-\d+ of \d+|\d+ more lines in file\.|Line \d+ is )[^\n]*\]$/;
/** Stands between bodies, so that no match runs from one into the next. */
const SEPARATOR = "\0";

/** The path of a `read` call, and whether the call starts at the first line. */
function readTarget(body: string): { path: string; fromStart: boolean } | undefined {
    const { path, offset } = JSON.parse(body) as { path?: unknown; offset?: unknown };
    if (typeof path !== "string") return undefined;
    return { path, fromStart: offset === undefined || offset === null || offset === 0 || offset === 1 };
}

/** The outputs of `read` calls whose file was read again completely later. Edits in between only make them stale. Paths must be spelled the same. */
function repeatedReads({ entries }: Transcript): Set<Item> {
    const targets = new Map<string | undefined, ReturnType<typeof readTarget>>();
    const reads = new Map<string, Item[]>();
    const repeated = new Set<Item>();
    for (const { entry, items } of entries) {
        for (const item of items) {
            if (item.toolName !== "read") continue;
            if (item.kind === "call") {
                targets.set(item.callId, readTarget(item.body));
                continue;
            }
            const target = targets.get(item.callId);
            if (!target || (entry.type === "message" && entry.message.role === "toolResult" && entry.message.isError)) continue;
            const earlier = reads.get(target.path) ?? [];
            // An edited output has another ID than its entry and may no longer hold the file.
            if (target.fromStart && item.id === item.entryId && !CONTINUES.test(item.body)) {
                for (const read of earlier.splice(0)) repeated.add(read);
            }
            reads.set(target.path, [...earlier, item]);
        }
    }
    return repeated;
}

/**
 * Finds the parts that a newer text of the session certainly replaces: exact copies, wherever the newer one stands, and older reads of a file that was
 * read again completely. The newest copy is never among them, and copies in those older reads do not count. Commands are not interpreted, so files shown by `bash` count only as exact copies.
 */
export function supersededParts(transcript: Transcript): Set<Part> {
    const items = transcript.entries.flatMap(({ items, hidden }) => (hidden ? [] : items));
    const repeated = repeatedReads(transcript);
    const searched = items.map((item) => (repeated.has(item) ? "" : item.body) + SEPARATOR);
    const all = searched.join("");
    const superseded = new Set<Part>();
    let end = 0;
    for (const [index, item] of items.entries()) {
        const { body, parts } = item;
        end += searched[index]!.length;
        const copied = (text: string) => text.length > MIN_COPY && all.includes(text, end);
        for (const part of parts) {
            const text = sliceText(body, part);
            // A short last part goes with the whole body.
            if (repeated.has(item) || copied(text.length > MIN_COPY ? text : body)) superseded.add(part);
        }
    }
    return superseded;
}

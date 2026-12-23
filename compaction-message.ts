import { getCurrentSystemMessage } from "@earendil-works/pi-ai";
import { buildSessionProjection, estimateTokens, InteractiveMode, type ExtensionContext } from "@earendil-works/pi-coding-agent";
import type { AgentMessage } from "./transcript.ts";

const SIZE_PATCH = Symbol.for("pi-decision-compaction.size-patch");

type CompactionMessage = Extract<AgentMessage, { role: "compactionSummary" }>;

interface ChatInternals {
    sessionManager: ExtensionContext["sessionManager"];
    addMessageToChat(message: AgentMessage, options?: unknown): unknown;
    [SIZE_PATCH]?: SizePatch;
}

interface SizePatch {
    references: number;
    original: ChatInternals["addMessageToChat"];
    add: ChatInternals["addMessageToChat"];
}

/** The estimated size of a context. System messages are patches of one effective message. */
export function contextTokens(messages: AgentMessage[]): number {
    const system = getCurrentSystemMessage(messages);
    const conversation = messages.filter(({ role }) => role !== "system");
    return conversation.reduce((sum, message) => sum + estimateTokens(message), system ? estimateTokens(system) : 0);
}

/**
 * The context size right after the compaction that a chat message shows. Pi's estimate counts characters and can be far from the model's token count,
 * so the size before is scaled by the ratio of the two estimates.
 */
export function tokensAfter(sessionManager: ChatInternals["sessionManager"], { summary, tokensBefore }: CompactionMessage): number | undefined {
    const branch = sessionManager.getBranch();
    const index = branch.findLastIndex((entry) => entry.type === "compaction" && entry.summary === summary && entry.tokensBefore === tokensBefore);
    if (index < 0) return undefined;
    const estimate = (end: number) => contextTokens(buildSessionProjection(branch.slice(0, end)).messages);
    const before = estimate(index);
    return before > 0 ? Math.round(tokensBefore * estimate(index + 1) / before) : undefined;
}

const formatSize = (tokens: number) => (tokens < 1_000 ? String(tokens) : `${Math.round(tokens / 1_000)}k`);

/** Pi writes `Compacted from <tokensBefore.toLocaleString()> tokens`, so a number with its own `toLocaleString` adds the new size. */
function withSizes(message: CompactionMessage, after: number): CompactionMessage {
    const text = `${formatSize(message.tokensBefore)} to ${formatSize(after)}`;
    const tokensBefore = Object.assign(Object(message.tokensBefore), { toLocaleString: () => text }) as number;
    return { ...message, tokensBefore };
}

/** Shows the sizes before and after in Pi's compaction messages. Pi has no public renderer for them. Returns the undo function. */
export function showCompactionSizes(): () => void {
    const prototype = InteractiveMode.prototype as unknown as ChatInternals;
    const state: SizePatch = prototype[SIZE_PATCH] ??= {
        references: 0,
        original: prototype.addMessageToChat,
        add(this: ChatInternals, message, options) {
            const after = message.role === "compactionSummary" ? tokensAfter(this.sessionManager, message) : undefined;
            const shown = message.role === "compactionSummary" && after !== undefined ? withSizes(message, after) : message;
            return state.original.call(this, shown, options);
        },
    };
    state.references++;
    prototype.addMessageToChat = state.add;
    let released = false;
    return () => {
        if (released) return;
        released = true;
        if (--state.references > 0) return;
        if (prototype.addMessageToChat === state.add) prototype.addMessageToChat = state.original;
        delete prototype[SIZE_PATCH];
    };
}

import type { ExtensionContext } from "@earendil-works/pi-coding-agent";

/** `trigger` is `undefined` when automatic compaction cannot run. `limit` is the maximum kept size of the conversation in tokens, without the system prompt and the tools. */
export type CompactionStatus =
    | { mode: "decision"; trigger: number | undefined; limit: number }
    | { mode: "pi"; trigger: number | undefined };

/** Sent on `pi.events` as `pi-decision-compaction:status`. The extension calls `reply` once, synchronously. */
export interface StatusRequest {
    ctx: ExtensionContext;
    reply: (status: CompactionStatus) => void;
}

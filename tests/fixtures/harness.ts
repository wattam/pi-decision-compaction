import type { ExtensionAPI, TurnEndEvent, TurnEndEventResult } from "@earendil-works/pi-coding-agent";

/** A stand-in for another extension that adds a hidden status line after each completed turn with tool calls. */
export default function harness(pi: ExtensionAPI): void {
    pi.on("turn_end", ({ toolResults, outcome, entries }: TurnEndEvent): TurnEndEventResult | void => {
        if (toolResults.length === 0 || outcome !== "completed") return;
        return { entries: [...entries, { type: "custom_message", customType: "harness", content: "[harness] status", display: false }] };
    });
}

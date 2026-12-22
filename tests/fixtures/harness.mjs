/** A stand-in for another extension that adds a hidden status line after each completed turn with tool calls. */
export default function harness(pi) {
    pi.on("turn_end", ({ toolResults, outcome, entries }) => {
        if (toolResults.length === 0 || outcome !== "completed") return;
        return { entries: [...entries, { type: "custom_message", customType: "harness", content: "[harness] status", display: false }] };
    });
}

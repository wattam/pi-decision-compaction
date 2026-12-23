import assert from "node:assert/strict";
import test from "node:test";
import { stripVTControlCharacters } from "node:util";
import { initTheme, InteractiveMode, SessionManager } from "@earendil-works/pi-coding-agent";
import { showCompactionSizes, tokensAfter } from "../compaction-message.ts";

initTheme("dark");

const user = (chars) => ({ role: "user", content: "x".repeat(chars), timestamp: 1 });
const shown = (summary, tokensBefore) => ({ role: "compactionSummary", summary, tokensBefore, timestamp: 1 });

/** A session that was compacted once and then went on. */
function compacted() {
    const manager = SessionManager.inMemory("/tmp");
    manager.appendMessage(user(800_000));
    const kept = manager.appendMessage(user(8_000));
    manager.appendCompaction("s".repeat(40_000), kept, 250_008);
    manager.appendMessage(user(400_000));
    return manager;
}

/** The texts of the message as Pi adds it to the chat, collapsed and expanded. */
function render(manager, message) {
    const added = [];
    const mode = Object.assign(Object.create(InteractiveMode.prototype), {
        chatContainer: { children: added, addChild: (child) => added.push(child) },
        getMarkdownThemeWithSettings: () => undefined,
        getMarkdownTransformers: () => [],
        outputPad: 1,
        toolOutputExpanded: false,
    });
    Object.defineProperty(mode, "sessionManager", { value: manager });
    mode.addMessageToChat(message);
    const component = added.at(-1);
    const text = () => stripVTControlCharacters(component.render(100).join("\n"));
    const collapsed = text();
    component.setExpanded(true);
    return [collapsed, text()];
}

test("the size after a compaction scales the size before by what the summary and the kept messages leave", () => {
    // About 12,000 of 202,000 estimated tokens are left. The later message does not count.
    const after = tokensAfter(compacted(), shown("s".repeat(40_000), 250_008));
    assert.ok(after >= 14_850 && after < 15_100, String(after));
});

test("the chat shows both sizes until the last session releases the patch", () => {
    const manager = compacted();
    const message = shown("s".repeat(40_000), 250_008);
    const releaseFirst = showCompactionSizes();
    const releaseSecond = showCompactionSizes();
    releaseFirst();
    releaseFirst();
    for (const text of render(manager, message)) assert.match(text, /Compacted from 250k to 15k tokens/);
    assert.match(render(manager, shown("unknown", 250_008))[0], /Compacted from 250,008 tokens/);
    releaseSecond();
    assert.match(render(manager, message)[0], /Compacted from 250,008 tokens/);
});

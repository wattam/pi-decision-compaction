import assert from "node:assert/strict";
import test from "node:test";
import { stripVTControlCharacters } from "node:util";
import type { UserMessage } from "@earendil-works/pi-ai";
import { initTheme, InteractiveMode, SessionManager } from "@earendil-works/pi-coding-agent";
import { showCompactionSizes, tokensAfter } from "../compaction-message.ts";

initTheme("dark");

type CompactionMessage = Parameters<typeof tokensAfter>[1];

/** What the tests read of the component that Pi adds to the chat. */
interface ChatComponent {
    render(width: number): string[];
    setExpanded(expanded: boolean): void;
}

/** The private method of the interactive mode that the extension patches. */
interface ChatMode {
    addMessageToChat(message: CompactionMessage): void;
}

const user: (chars: number) => UserMessage = (chars: number): UserMessage => ({ role: "user", content: "x".repeat(chars), timestamp: 1 });
const shown: (summary: string, tokensBefore: number) => CompactionMessage = (summary: string, tokensBefore: number): CompactionMessage => ({ role: "compactionSummary", summary, tokensBefore, timestamp: 1 });

/** A session that was compacted once and then went on. */
function compacted(): SessionManager {
    const manager: SessionManager = SessionManager.inMemory("/tmp");
    manager.appendMessage(user(800_000));
    const kept: string = manager.appendMessage(user(8_000));
    manager.appendCompaction("s".repeat(40_000), kept, 250_008);
    manager.appendMessage(user(400_000));
    return manager;
}

/** The texts of the message as Pi adds it to the chat, collapsed and expanded. */
function render(manager: SessionManager, message: CompactionMessage): [collapsed: string, expanded: string] {
    const added: ChatComponent[] = [];
    const mode: ChatMode = Object.assign(Object.create(InteractiveMode.prototype), {
        chatContainer: { children: added, addChild: (child: ChatComponent): number => added.push(child) },
        getMarkdownThemeWithSettings: (): undefined => undefined,
        getMarkdownTransformers: (): never[] => [],
        outputPad: 1,
        toolOutputExpanded: false,
    });
    Object.defineProperty(mode, "sessionManager", { value: manager });
    mode.addMessageToChat(message);
    const component: ChatComponent | undefined = added.at(-1);
    assert.ok(component);
    const text: () => string = (): string => stripVTControlCharacters(component.render(100).join("\n"));
    const collapsed: string = text();
    component.setExpanded(true);
    return [collapsed, text()];
}

test("the size after a compaction scales the size before by what the summary and the kept messages leave", (): void => {
    // About 12,000 of 202,000 estimated tokens are left. The later message does not count.
    const after: number | undefined = tokensAfter(compacted(), shown("s".repeat(40_000), 250_008));
    assert.ok(after !== undefined && after >= 14_850 && after < 15_100, String(after));
});

test("the chat shows both sizes until the last session releases the patch", (): void => {
    const manager: SessionManager = compacted();
    const message: CompactionMessage = shown("s".repeat(40_000), 250_008);
    const releaseFirst: () => void = showCompactionSizes();
    const releaseSecond: () => void = showCompactionSizes();
    releaseFirst();
    releaseFirst();
    for (const text of render(manager, message)) assert.match(text, /Compacted from 250k to 15k tokens/);
    assert.match(render(manager, shown("unknown", 250_008))[0], /Compacted from 250,008 tokens/);
    releaseSecond();
    assert.match(render(manager, message)[0], /Compacted from 250,008 tokens/);
});

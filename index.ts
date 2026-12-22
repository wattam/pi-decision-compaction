import { getCurrentSystemMessage, isRecoverableLength } from "@earendil-works/pi-ai";
import { estimateTokens, getLatestCompactionEntry, type ExtensionAPI, type ExtensionContext, type TurnEndEvent } from "@earendil-works/pi-coding-agent";
import { compactionLimits, contextWindowOf, DEFAULT_KEEP_SHARE, DEFAULT_TRIGGER_TOKENS, readSettings, resolveDecisionModel, resolveTrigger, type DecisionModel, type DecisionSettings } from "./config.ts";
import { compactByDecision, type DecisionInput, type DecisionOutcome } from "./decision-compaction.ts";
import { inheritFileOps, rebuildPreparation, runPiCompaction } from "./pi-compaction.ts";
import { registerRecall } from "./recall.ts";
import type { StatusRequest } from "./status.ts";

const reasonOf = (error: unknown) => (error instanceof Error ? error.message : String(error));

function report(ctx: ExtensionContext, text: string, type: "warning" | "error"): void {
    if (ctx.hasUI) ctx.ui.notify(text, type);
    else process.stderr.write(`${text}\n`);
}

/** How often to check whether a manual compaction has ended, in milliseconds. */
const IDLE_CHECK_MS = 50;

/** The context size after a turn, including the drafts of earlier handlers. */
function projectedTokens({ entries, context }: TurnEndEvent, ctx: ExtensionContext): number {
    const known = ctx.getContextUsage()?.tokens ?? undefined;
    if (known !== undefined && !entries.some(({ type }) => type === "context_edit")) {
        const drafts = entries.filter((draft) => draft.type === "custom_message");
        return drafts.reduce((sum, draft) => sum + estimateTokens({ ...draft, role: "custom", timestamp: 0 }), known);
    }
    // Pi's estimate is missing or predates an edit. System messages are patches of one effective message.
    const system = getCurrentSystemMessage(context.contextMessages);
    const conversation = context.contextMessages.filter(({ role }) => role !== "system");
    return conversation.reduce((sum, message) => sum + estimateTokens(message), system ? estimateTokens(system) : 0);
}

/** Whether Pi's overflow recovery compacts and retries this response. Repeats the length condition of Pi's `_checkCompaction`. */
function leftToPi(event: TurnEndEvent, ctx: ExtensionContext): boolean {
    const { message } = event;
    if (message.role !== "assistant" || event.toolResults.length > 0) return false;
    const latest = getLatestCompactionEntry(ctx.sessionManager.getBranch());
    if (latest && message.timestamp <= new Date(latest.timestamp).getTime()) return false;
    const selected = ctx.model;
    let producer: typeof selected;
    if (selected?.api === "pi-virtual") {
        const found = ctx.modelRegistry.find(message.provider, message.model);
        producer = found?.api === "pi-virtual" ? undefined : found;
    } else if (selected?.provider === message.provider && selected.id === message.model) {
        producer = selected;
    }
    const projected = event.context.contextEntries.some((entry) => (
        entry.sourceEntry.id === event.messageEntryId && entry.messages.some((item) => item.role === "assistant")
    ));
    return producer !== undefined && projected && isRecoverableLength(message, producer.maxTokens);
}

export default function decisionCompaction(pi: ExtensionAPI): void {
    let settings: DecisionSettings = { triggerTokens: DEFAULT_TRIGGER_TOKENS, keepShare: DEFAULT_KEEP_SHARE };
    let model: DecisionModel | undefined;
    /** Set after a failed or cancelled compaction, so that Pi's threshold check does not repeat it at once. */
    let blocked = false;
    /** Fallback warnings to show after the compaction. Pi's interactive mode redraws the chat when it ends, which removes earlier notifications. */
    let pendingWarnings: string[] = [];
    let idleCheck: ReturnType<typeof setInterval> | undefined;

    const showWarnings = (ctx: ExtensionContext) => {
        clearInterval(idleCheck);
        const warnings = pendingWarnings;
        pendingWarnings = [];
        for (const warning of warnings) report(ctx, warning, "warning");
    };

    const current = (ctx: ExtensionContext) => {
        const limits = compactionLimits(pi.getSettings(), ctx.model);
        return { limits, trigger: resolveTrigger(contextWindowOf(ctx), limits.reserveTokens, settings.triggerTokens) };
    };

    /** The decision model, when decision compaction can run in this session. */
    const applicableModel = (ctx: ExtensionContext) => (ctx.sessionManager.getSessionFile() === undefined ? undefined : model);

    const tryDecision = async (input: Omit<DecisionInput, "keepShare">): Promise<DecisionOutcome | "aborted"> => {
        try {
            const outcome = await compactByDecision({ ...input, keepShare: settings.keepShare });
            return input.signal?.aborted ? "aborted" : outcome;
        } catch (error) {
            if (input.signal?.aborted) return "aborted";
            pendingWarnings.push(`pi-decision-compaction: ${reasonOf(error)}; fell back to Pi compaction.`);
            if (!input.ctx.hasUI) showWarnings(input.ctx);
            return { kind: "none" };
        }
    };

    pi.on("session_start", (_event, ctx) => {
        const configured = readSettings(pi.getSettings() as Record<string, unknown>);
        settings = configured.settings;
        const resolved = resolveDecisionModel(settings.decisionModel, ctx.modelRegistry);
        for (const warning of configured.warnings) report(ctx, warning, "warning");
        if ("warning" in resolved) {
            model = undefined;
            report(ctx, resolved.warning, "warning");
            return;
        }
        model = resolved.model;
        registerRecall(pi, model);
    });

    // Both events follow the redraw of a `turn_end` or automatic compaction.
    const onBoundary = (_event: unknown, ctx: ExtensionContext) => {
        blocked = false;
        showWarnings(ctx);
    };
    pi.on("turn_start", onBoundary);
    pi.on("agent_settled", onBoundary);

    pi.on("turn_end", async (event, ctx) => {
        if (event.outcome !== "completed" || event.entries.some(({ type }) => type === "compaction")) return;
        const { limits, trigger } = current(ctx);
        if (!limits.enabled || trigger === undefined || leftToPi(event, ctx)) return;
        const tokens = projectedTokens(event, ctx);
        if (tokens < trigger) return;

        const { signal } = ctx;
        const decisionModel = applicableModel(ctx);
        if (decisionModel) {
            const outcome = await tryDecision({ ctx, model: decisionModel, trigger, atTurnEnd: true, drafts: event.entries, signal });
            if (outcome === "aborted") {
                blocked = true;
                return;
            }
            if (outcome.kind === "done") {
                const { summary, firstKeptEntryId, details } = outcome;
                return { entries: [...event.entries, { type: "compaction" as const, summary, firstKeptEntryId, details }] };
            }
        }
        try {
            const preparation = rebuildPreparation(ctx.sessionManager.getBranch(), event.entries, limits, tokens);
            if (!preparation) {
                showWarnings(ctx);
                return;
            }
            const draft = await runPiCompaction(pi, ctx, preparation, signal);
            signal?.throwIfAborted();
            return { entries: [...event.entries, draft] };
        } catch (error) {
            blocked = true;
            showWarnings(ctx);
            if (!signal?.aborted) report(ctx, `pi-decision-compaction: Pi compaction failed: ${reasonOf(error)}`, "error");
        }
    });

    pi.on("session_before_compact", async (event, ctx) => {
        const { preparation, signal } = event;
        const { tokensBefore } = preparation;
        const { trigger } = current(ctx);
        if (event.reason === "threshold" && (blocked || trigger === undefined || tokensBefore < trigger)) return { cancel: true };
        const decisionModel = applicableModel(ctx);
        if (trigger !== undefined && decisionModel) {
            const outcome = await tryDecision({ ctx, model: decisionModel, trigger, atTurnEnd: false, drafts: [], instructions: event.customInstructions, signal });
            if (outcome === "aborted") return { cancel: true };
            if (outcome.kind === "done") {
                const { summary, firstKeptEntryId, details } = outcome;
                return { compaction: { summary, firstKeptEntryId, tokensBefore, details } };
            }
        }
        // Pi goes on with its own compaction, whose preparation does not hold this extension's file lists.
        inheritFileOps(event.branchEntries, preparation);
    });

    pi.on("session_compact", ({ reason }, ctx) => {
        if (reason !== "manual" || pendingWarnings.length === 0) return;
        // No event follows the redraw of a manual compaction. Pi becomes idle in the same step as the redraw.
        clearInterval(idleCheck);
        idleCheck = setInterval(() => {
            if (ctx.isIdle()) showWarnings(ctx);
        }, IDLE_CHECK_MS);
    });

    pi.on("session_compact_failed", ({ reason }, ctx) => {
        if (reason === "threshold") blocked = true;
        showWarnings(ctx);
    });

    pi.on("session_shutdown", () => { clearInterval(idleCheck); });

    pi.events.on("pi-decision-compaction:status", (data) => {
        const { ctx, reply } = data as StatusRequest;
        const { limits, trigger } = current(ctx);
        const active = limits.enabled ? trigger : undefined;
        if (applicableModel(ctx)) reply({ mode: "decision", trigger: active, limit: settings.keepShare * (active ?? 0) });
        else reply({ mode: "pi", trigger: active });
    });
}

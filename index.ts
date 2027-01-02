import { isRecoverableLength } from "@earendil-works/pi-ai";
import { estimateTokens, getLatestCompactionEntry, type CompactionResult, type ExtensionAPI, type ExtensionContext, type TurnEndEvent } from "@earendil-works/pi-coding-agent";
import { contextTokens, showCompactionSizes } from "./compaction-message.ts";
import { compactionLimits, contextWindowOf, DEFAULT_KEEP_SHARE, DEFAULT_TRIGGER_TOKENS, PROVIDER, readSettings, resolveDecisionModel, resolveTrigger, type DecisionModel, type DecisionSettings } from "./config.ts";
import { compactByDecision, isTranscript, keptSize, type Attempt, type DecisionInput, type DecisionOutcome, type Fallback, type SavedDetails } from "./decision-compaction.ts";
import { collectFileOps, inheritFileOps, rebuildPreparation, runPiCompaction } from "./pi-compaction.ts";
import { guardThreshold } from "./threshold.ts";
import type { StatusRequest } from "./status.ts";

/** What `tryDecision` gives: a finished compaction, or the reason why Pi should compact instead. */
type Decision = { kind: "aborted" } | { kind: "done"; compaction: Omit<CompactionResult, "tokensBefore"> } | { kind: "fallback"; fallback: Fallback };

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
    // Pi's estimate is missing or predates an edit.
    return contextTokens(context.contextMessages);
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
    let releaseThreshold: (() => void) | undefined;
    /** Fallback warnings to show after the compaction. Pi's interactive mode redraws the chat when it ends, which removes earlier notifications. */
    let pendingWarnings: string[] = [];
    let idleCheck: ReturnType<typeof setInterval> | undefined;

    // Pi can draw the chat before session_start.
    const hideCompactionSizes = showCompactionSizes();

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

    /** Counts the requests of an attempt that no compaction entry of this extension carries. */
    const recordUsage = (attempt: Attempt | undefined, note: string) => {
        if (attempt?.usage) pi.appendUsage({ kind: "decision_compaction", provider: PROVIDER, model: attempt.model, usage: attempt.usage, note });
    };

    const tryDecision = async (input: Omit<DecisionInput, "keepShare" | "model" | "attempt">): Promise<Decision> => {
        const { ctx, signal } = input;
        if (!model) return { kind: "fallback", fallback: { reason: "no usable decision model" } };
        const attempt: Attempt = { model: model.id, requests: 0, durationMs: 0 };
        const started = performance.now();
        let outcome: DecisionOutcome;
        try {
            outcome = await compactByDecision({ ...input, model, keepShare: settings.keepShare, attempt });
        } catch (error) {
            outcome = { kind: "none", reason: reasonOf(error) };
            if (!signal?.aborted) {
                pendingWarnings.push(`pi-decision-compaction: ${outcome.reason}; fell back to Pi compaction.`);
                if (!ctx.hasUI) showWarnings(ctx);
            }
        }
        attempt.durationMs = Math.round(performance.now() - started);
        if (signal?.aborted) {
            recordUsage(attempt, "cancelled");
            return { kind: "aborted" };
        }
        if (outcome.kind === "none") return { kind: "fallback", fallback: { reason: outcome.reason, attempt } };
        const { summary, firstKeptEntryId, files } = outcome;
        const decisionCompaction: SavedDetails = { version: 2, kind: "decision", attempt };
        return { kind: "done", compaction: { summary, firstKeptEntryId, usage: attempt.usage, details: { ...files, decisionCompaction } } };
    };

    pi.on("session_start", (_event, ctx) => {
        const configured = readSettings(pi.getSettings() as Record<string, unknown>);
        settings = configured.settings;
        releaseThreshold?.();
        releaseThreshold = guardThreshold(ctx.sessionManager, () => {
            const { trigger } = current(ctx);
            if (blocked || trigger === undefined) return false;
            // After compaction Pi reports null until fresh usage arrives. Match its projected estimate.
            const tokens = ctx.getContextUsage()?.tokens ?? contextTokens(ctx.sessionManager.buildSessionProjection().messages);
            return tokens >= trigger;
        });
        const resolved = resolveDecisionModel(settings.decisionModel, ctx.modelRegistry);
        for (const warning of configured.warnings) report(ctx, warning, "warning");
        if ("warning" in resolved) {
            model = undefined;
            report(ctx, resolved.warning, "warning");
            return;
        }
        model = resolved.model;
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
        const decision = await tryDecision({ ctx, trigger, atTurnEnd: true, drafts: event.entries, signal });
        if (decision.kind === "aborted") {
            blocked = true;
            return;
        }
        if (decision.kind === "done") return { entries: [...event.entries, { type: "compaction" as const, ...decision.compaction }] };
        const { fallback } = decision;
        try {
            const preparation = rebuildPreparation(ctx.sessionManager.getBranch(), event.entries, limits, tokens);
            if (!preparation) {
                recordUsage(fallback.attempt, fallback.reason);
                showWarnings(ctx);
                return;
            }
            const draft = await runPiCompaction(pi, ctx, preparation, signal, fallback);
            signal?.throwIfAborted();
            return { entries: [...event.entries, draft] };
        } catch (error) {
            blocked = true;
            recordUsage(fallback.attempt, fallback.reason);
            showWarnings(ctx);
            if (!signal?.aborted) report(ctx, `pi-decision-compaction: Pi compaction failed: ${reasonOf(error)}`, "error");
        }
    });

    pi.on("session_before_compact", async (event, ctx) => {
        const { preparation, signal } = event;
        const { tokensBefore } = preparation;
        const { trigger } = current(ctx);
        if (event.reason === "threshold" && (blocked || trigger === undefined || tokensBefore < trigger)) return { cancel: true };
        if (trigger !== undefined) {
            const decision = await tryDecision({ ctx, trigger, atTurnEnd: false, drafts: [], instructions: event.customInstructions, signal });
            if (decision.kind === "aborted") return { cancel: true };
            if (decision.kind === "done") return { compaction: { ...decision.compaction, tokensBefore } };
            recordUsage(decision.fallback.attempt, decision.fallback.reason);
        }
        // Pi goes on with its own compaction, whose preparation lacks the files of shell commands and this extension's file lists.
        collectFileOps([...preparation.messagesToSummarize, ...preparation.turnPrefixMessages], preparation.fileOps);
        inheritFileOps(event.branchEntries, preparation);
    });

    // Pi would put the text in `<summary>` tags. This hook keeps later system messages in place, `context` would merge them into the first one.
    pi.on("context_with_system", ({ messages }, ctx) => {
        const latest = getLatestCompactionEntry(ctx.sessionManager.getBranch());
        if (!latest || !isTranscript(latest)) return;
        return {
            messages: messages.map((message): typeof message => message.role === "compactionSummary" && message.summary === latest.summary
                ? { role: "user", content: [{ type: "text", text: message.summary }], timestamp: message.timestamp }
                : message),
        };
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

    pi.on("session_shutdown", () => {
        clearInterval(idleCheck);
        releaseThreshold?.();
        hideCompactionSizes();
    });

    pi.events.on("pi-decision-compaction:status", (data) => {
        const { ctx, reply } = data as StatusRequest;
        const { limits, trigger } = current(ctx);
        const active = limits.enabled ? trigger : undefined;
        if (model) reply({ mode: "decision", trigger: active, limit: active === undefined ? 0 : keptSize(ctx, active, settings.keepShare).tokens });
        else reply({ mode: "pi", trigger: active });
    });
}

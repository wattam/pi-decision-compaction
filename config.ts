import type { ClassifierApi, ClassifierModel } from "@earendil-works/pi-ai";
import { SettingsManager, type ExtensionAPI, type ExtensionContext } from "@earendil-works/pi-coding-agent";

export const PROVIDER = "openrouter";
export const MIN_CONTEXT_WINDOW = 262_144;
export const CHARS_PER_TOKEN = 3;
export const DEFAULT_TRIGGER_TOKENS = 200_000;
export const DEFAULT_KEEP_SHARE = 0.35;

export interface DecisionSettings {
    decisionModel?: string;
    triggerTokens: number;
    keepShare: number;
}
export type DecisionModel = ClassifierModel<ClassifierApi>;
export type CompactionLimits = { enabled: boolean; reserveTokens: number; keepRecentTokens: number };
export type ModelRegistry = ExtensionContext["modelRegistry"];
type Settings = ReturnType<ExtensionAPI["getSettings"]>;

const PREFIX = "pi-decision-compaction:";
const FALLBACK = "Pi compaction will be used.";

function isNonblank(value: unknown): value is string {
    return typeof value === "string" && value.trim() !== "";
}

export function readSettings(settings: Record<string, unknown>): { settings: DecisionSettings; warnings: string[] } {
    const warnings: string[] = [];
    const configured = settings.decisionCompaction;
    let own: Record<string, unknown> = {};
    if (typeof configured === "object" && configured !== null && !Array.isArray(configured)) {
        own = configured as Record<string, unknown>;
    } else if (configured !== undefined) {
        warnings.push(`${PREFIX} "decisionCompaction" must be an object; using the defaults and the top-level "decisionModel".`);
    }

    let triggerTokens = DEFAULT_TRIGGER_TOKENS;
    if (typeof own.triggerTokens === "number" && Number.isSafeInteger(own.triggerTokens) && own.triggerTokens > 0) {
        triggerTokens = own.triggerTokens;
    } else if (own.triggerTokens !== undefined) {
        warnings.push(`${PREFIX} "decisionCompaction.triggerTokens" must be a positive integer; using ${DEFAULT_TRIGGER_TOKENS}.`);
    }

    let keepShare = DEFAULT_KEEP_SHARE;
    if (typeof own.keepShare === "number" && own.keepShare > 0 && own.keepShare < 1) {
        keepShare = own.keepShare;
    } else if (own.keepShare !== undefined) {
        warnings.push(`${PREFIX} "decisionCompaction.keepShare" must be a number greater than 0 and less than 1; using ${DEFAULT_KEEP_SHARE}.`);
    }

    let decisionModel = isNonblank(settings.decisionModel) ? settings.decisionModel.trim() : undefined;
    if (isNonblank(own.decisionModel)) {
        decisionModel = own.decisionModel.trim();
    } else if (own.decisionModel !== undefined) {
        warnings.push(`${PREFIX} "decisionCompaction.decisionModel" must be a nonblank string; ignoring it.`);
    }
    return { settings: { decisionModel, triggerTokens, keepShare }, warnings };
}

export function resolveDecisionModel(id: string | undefined, registry: ModelRegistry): { model: DecisionModel } | { warning: string } {
    if (id === undefined) {
        return { warning: `${PREFIX} no decision model is set. Set "decisionCompaction.decisionModel" or "decisionModel" in settings.json. ${FALLBACK}` };
    }
    const model = registry.findOfType("classifier", PROVIDER, id);
    if (!model) return { warning: `${PREFIX} "${id}" is not an OpenRouter classifier model. ${FALLBACK}` };
    if (!registry.getProviderAuthStatus(PROVIDER).configured) {
        return { warning: `${PREFIX} no OpenRouter credential for "${id}". Run /login openrouter. ${FALLBACK}` };
    }
    // The negated comparison also rejects a window that is not a number.
    if (!(model.contextWindow >= MIN_CONTEXT_WINDOW)) {
        return { warning: `${PREFIX} "${id}" has a context window of ${model.contextWindow} tokens; at least ${MIN_CONTEXT_WINDOW} are required. ${FALLBACK}` };
    }
    return { model };
}

/** Pi's effective compaction settings, including `compaction.modelOverrides`. */
export function compactionLimits(settings: Settings, model: ExtensionContext["model"]): CompactionLimits {
    return SettingsManager.inMemory({ compaction: settings.compaction }).getCompactionSettings(model);
}

export function contextWindowOf(ctx: ExtensionContext): number | undefined {
    return ctx.getContextUsage()?.contextWindow ?? ctx.model?.contextWindow;
}

/** The context size that starts automatic compaction, or `undefined` when it cannot run. */
export function resolveTrigger(window: number | undefined, reserveTokens: number, triggerTokens: number): number | undefined {
    if (window === undefined || !(window > 0)) return undefined;
    const trigger = window > triggerTokens ? triggerTokens : window - reserveTokens;
    return trigger > 0 ? trigger : undefined;
}

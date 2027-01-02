import { AgentSession, type ExtensionContext } from "@earendil-works/pi-coding-agent";

const PATCH = Symbol.for("pi-decision-compaction.threshold");
type Manager = ExtensionContext["sessionManager"];

interface SessionInternals {
    sessionManager: Manager;
    _runAutoCompaction(reason: "threshold" | "overflow", willRetry: boolean): Promise<boolean>;
    [PATCH]?: ThresholdPatch;
}

interface ThresholdPatch {
    guards: WeakMap<Manager, () => boolean>;
    references: number;
    original: SessionInternals["_runAutoCompaction"];
    run: SessionInternals["_runAutoCompaction"];
}

/** Pi emits compaction_start before session_before_compact. Skip early checks before they become visible cancellations. */
export function guardThreshold(manager: Manager, ready: () => boolean): () => void {
    const prototype = AgentSession.prototype as unknown as SessionInternals;
    const state: ThresholdPatch = prototype[PATCH] ??= {
        guards: new WeakMap(),
        references: 0,
        original: prototype._runAutoCompaction,
        run(this: SessionInternals, reason, willRetry) {
            if (reason === "threshold" && state.guards.get(this.sessionManager)?.() === false) return Promise.resolve(false);
            return state.original.call(this, reason, willRetry);
        },
    };
    state.references++;
    state.guards.set(manager, ready);
    prototype._runAutoCompaction = state.run;
    let released = false;
    return () => {
        if (released) return;
        released = true;
        if (state.guards.get(manager) === ready) state.guards.delete(manager);
        if (--state.references > 0) return;
        if (prototype._runAutoCompaction === state.run) prototype._runAutoCompaction = state.original;
        delete prototype[PATCH];
    };
}

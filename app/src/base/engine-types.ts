/** Data the engine reports, as the server passes it on to the UI. The protocol that carries it is described in
 *  docs/contracts/requests.md and docs/contracts/memory.md. */

/** How a generation ended: at an end token, at its token limit, cancelled, or after non-finite logits.
 *  (`preempted` legs are combined by the engine client and never reach callers.) */
export type FinishReason = 'stop' | 'length' | 'cancel' | 'nonfinite';

/** Statistics of one finished generation, from the engine's `DONE` line (summed over preempted legs). */
export interface DoneStats {
    /** Tokens generated, including the end token if there was one. */
    produced: number;
    promptTokens: number;
    promptMs: number;
    decodeMs: number;
    finish: FinishReason;
    /** Prompt tokens the engine reused from a cached conversation instead of reading them. */
    reused?: number;
    draftsAccepted?: number;
    draftsOffered?: number;
}

/** One memory (a GPU, RAM or the SSD) in a memory report. Sizes are in bytes. */
export interface MemoryInfo {
    /** `gpu0`, `gpu1`, ..., `ram` or `ssd`. */
    id: string;
    name?: string;
    total?: number;
    free?: number;
    /** True if the GPU shares system RAM (an APU). */
    unified: boolean;
    /** Bytes per use category, e.g. `{ weights: ..., experts: ..., conversations: ... }`. */
    uses: Record<string, number>;
    /** The labelled allocations that make up `uses`. */
    blocks: MemoryBlock[];
    /** Size of the engine's resizable pool in this memory, set with `memory_mib.<id>` (or `ssd_pause_mib`). On a
     *  GPU of the page-pool engines it includes the dense weights the card holds besides (`settingWeights`). */
    setting?: number;
    /** The bytes of `setting` that are dense weights rather than the pool; a layer cut move trades them against
     *  the pool. */
    settingWeights?: number;
    /** Smallest and largest pool size the engine accepts now. */
    smallest?: number;
    largest?: number;
    /** Bytes before the pool on the memory's bar. */
    poolOffset?: number;
    pausedCount?: number;
    pausedBudget?: number;
    /** Other numbers the engine reported about this memory, by name. */
    extra: Record<string, number>;
}

/** A labelled allocation in a memory report. */
export interface MemoryBlock {
    category: string;
    pool: string;
    label: string;
    bytes: number;
}

/** A conversation the engine holds, in a memory report or conversation listing. */
export interface HeldConversation {
    /** The engine's address for it, e.g. `conversation3`, used to read its tokens. */
    id: string;
    /** Where it is: `vram`, `ram` or `ssd`. */
    place: string;
    state: string;
    /** Tokens it holds. */
    count: number;
    /** Most tokens it can hold. */
    capacity: number;
    bytes: number;
    used: number;
    /** Unix time in seconds of the last token that reached it. */
    lastTokensAt?: number;
}

/** The engine's answer to `GET_MEMORY_USE` and `CHANGE_SETTINGS`. */
export interface MemoryReport {
    memories: MemoryInfo[];
    /** Live settings by the engine's names, e.g. `{ concurrent: 2, tokens_max: 401000, 'memory_mib.gpu0': 55800 }`. */
    settings: Record<string, number>;
    /** Text facts for settings help, e.g. `drafter_label`, `draft_rule`, `kv_quantization`. */
    details: Record<string, string>;
    conversations: HeldConversation[];
    /** The paged engines' start-up fill of the expert pools: whether it has ended, and the experts the pools should
     *  hold and do not yet. Absent from engines that load their experts before `READY`. */
    expertFill?: { loaded: boolean; pending: number };
    /** What a change got less of than asked, in the engine's words. */
    shortfall?: string;
    pauseDirectory?: string;
}

/** The engine's once-a-second `STATS` line: running totals since it became ready (see requests.md). */
export interface EngineStats {
    seconds: number;
    gpus?: { id: string; to_gpu: number; from_gpu: number; experts?: number }[];
    decode?: {
        steps: number; rows: number; conversations: number; routings?: number; experts?: number;
        cpu_experts?: number; guesses?: number; kept?: number;
    };
    prefill?: { tokens: number; ms: number };
}

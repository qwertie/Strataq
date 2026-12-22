/** Data the engine reports, as the server passes it on to the UI. The protocol that carries it is described in
 *  docs/contracts/protocol.md and docs/contracts/memory.md. */

/** How a generation ended: at an end token, at its token limit, cancelled, or after non-finite logits.
 *  (`preempted` legs are combined by the engine client and never reach callers.) */
export type FinishReason = 'stop' | 'length' | 'cancel' | 'nonfinite';

/** Statistics of one finished generation, (summed over preempted legs). */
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
    /** Size in bytes; on an APU whose dedicated memory is known (Windows), only that dedicated part. */
    total?: number;
    /** System RAM an APU may borrow beyond its dedicated memory (`total`), which its driver counts as GPU memory;
     *  unset when there is none or the engine cannot tell the two apart. */
    shared?: number;
    /** Free bytes now; on an APU with `shared`, what the driver has free across the dedicated and shared parts. */
    free?: number;
    /** True if the GPU shares system RAM (an APU). */
    unified: boolean;
    /** Bytes per use category, e.g. `{ weights: ..., experts: ..., conversations: ... }`. */
    uses: Record<string, number>;
    /** The labelled allocations that make up `uses`. */
    blocks: MemoryBlock[];
    /** Size of the engine's resizable pool in this memory, set with `gpu-mib` (one per card), `ram-mib` or
     *  `ssd-pause-mib`. On a GPU of the page-pool engines it includes the dense weights the card holds besides
     *  (`settingWeights`). */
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
    /** Identifies the content shared across memories, e.g. `expert/experts/3` for layer 3's experts. */
    group?: string;
    /** Members held in this block (expert numbers), each taking an equal share of `bytes`. */
    ids?: number[];
}

/** A conversation the engine holds, in a memory report or conversation listing. */
export interface HeldConversation {
    /** The engine's address for it, e.g. `conversation3`, used to read its tokens. */
    id: string;
    /** Where it is: `vram`, `ram` or `disk`. */
    place: string;
    /** `holding`, `decoding`, `reading`, `empty` or `parked` (paused). */
    state: string;
    /** Tokens it holds. */
    count: number;
    /** Most tokens it can hold. */
    capacity: number;
    bytes: number;
    /** Unix time in seconds of the last token that reached it. */
    lastTokensAt?: number;
}

/** Values of settings as the engine reports them, by name (see MemoryReport's `settings`). */
export type LiveValues = Record<string, number | string | undefined>;

/** The engine's answer to `memory` and `set`. */
export interface MemoryReport {
    memories: MemoryInfo[];
    /** Live settings by their names (their flags without `--`), with values as `set` takes them, and
     *  figures that are not settings, whose names have `_`, e.g. `{ concurrent: 2, 'tokens-max': 401000, 'gpu-mib':
     *  '55800,9000', drafter: 'auto', context_capacity: 262144 }`. A value is a number where it is one. */
    settings: LiveValues;
    /** Text facts for settings help, e.g. `drafter_label`, `kv_quantization`. */
    details: Record<string, string>;
    conversations: HeldConversation[];
    /** The fill of the expert pools after the engine is ready: whether it has ended, and the experts the pools should
     *  hold and do not yet. */
    expertFill: { loaded: boolean; pending: number };
    /** What a change got less of than asked, in the engine's words. */
    shortfall?: string;
    pauseDirectory?: string;
}

/** The kinds of value a setting of the engine's own list takes: a switch (1 or 0), a whole number, a number or
 *  text. */
export const ENGINE_SETTING_KINDS = ['switch', 'int', 'number', 'text'] as const;
/** Who a setting of the engine's own list is for: the normal path, features off unless set, ways back to an older
 *  default, code paths and knobs for measuring, and prints, traces and checks. */
export const ENGINE_SETTING_STATUSES = ['default', 'opt-in', 'rollback', 'experimental', 'debug'] as const;

/** A setting from an engine's own list, which `--list-settings` prints (docs/contracts/settings.md). */
export interface EngineSetting {
    /** Its name: the engine takes it as `--<name>` or the variable `STRATA_<NAME>`. */
    name: string;
    kind: typeof ENGINE_SETTING_KINDS[number];
    status: typeof ENGINE_SETTING_STATUSES[number];
    /** True if it can change while the engine runs. */
    live: boolean;
    /** What it does and its default, in the engine's words. */
    doc: string;
    /** Its default as short text (e.g. `66` or `per card`), if the engine gives one. */
    default?: string;
}

/** An unfinished request in an engine's status. */
export interface RequestProgress {
    id: string;
    state: 'waiting' | 'reading' | 'generating';
    /** Prompt tokens in the model now, once it reads the prompt (an estimate within a prompt chunk), those of them
     *  that a kept conversation spared, and the prompt's length. */
    read?: number;
    reused?: number;
    total?: number;
}

/** What an engine says of itself twice a second, whatever its model does; `gpus`, `decode` and `prefill` are running
 *  totals (see protocol.md). */
export interface EngineStatus {
    /** Seconds since the program started. */
    seconds: number;
    /** What it is doing besides its requests, in its own (English) words, e.g. loading the experts. */
    doing?: string;
    /** Milliseconds since the model last got further; absent while it has nothing to do. */
    stepMs?: number;
    /** Commands (a settings change, say) that wait for the model's current step to end. */
    waiting?: number;
    requests?: RequestProgress[];
    gpus?: { id: string; to_gpu: number; from_gpu: number; experts: number }[];
    /** `guess_room`: the most guessed tokens the settings let each conversation submit, summed over the steps. */
    decode?: {
        steps: number; rows: number; conversations: number; routings: number; experts: number;
        cpu_experts: number; guesses: number; kept: number; guess_room: number;
    };
    prefill?: { tokens: number; ms: number };
}

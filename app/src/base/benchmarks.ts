/**
 *  Benchmark results: the files the benchmark script (app/scripts/benchmark.ts) writes and the benchmarks page
 *  reads, and the figures both derive from them.
 *
 *  Results live in the checkout's `benchmarks/` folder, one file per month and model:
 *  `benchmarks/<YYYY-MM>/benchmark-results-<model>.json` (a `BenchmarkFile`), listed in `benchmarks/index.json`
 *  (a `BenchmarkIndex`). A file holds one `BenchmarkEntry` per set of inputs (model, quant, commit, hardware and
 *  settings); running the same benchmark again adds a `BenchmarkRun` to the entry that has the same inputs.
 */

/** Identifies the format of a results file. */
export const BENCHMARK_FORMAT = 'strataq-benchmarks';
/** The version of the format this code writes; readers skip files of other versions. */
export const BENCHMARK_VERSION = 2;

/** `benchmarks/index.json`: the results files, as paths relative to the `benchmarks` folder. */
export interface BenchmarkIndex {
    /** Tells a person reading the file why it exists. */
    '//'?: string;
    files: string[];
}

/** One month's results for one model. */
export interface BenchmarkFile {
    format: typeof BENCHMARK_FORMAT;
    version: number;
    entries: BenchmarkEntry[];
}

/** The results of one set of inputs. Every field but `runs` identifies the entry (getEntryKey). */
export interface BenchmarkEntry {
    /** The model's name, e.g. `Qwen3.8-Flash-Next`. */
    model: string;
    /** The pack's quantization, e.g. `IQ3_S` or `ist-das-2.00bpw`. */
    quant: string;
    /** The sizes of the model's weights as the engine reported them (formatModelSpec), e.g. `51681 MiB (3719 MiB
     *  dense), 10 experts per token, 512 experts per layer`. */
    modelSpec: string;
    /** The git commit of the checkout that ran the benchmark (8 hex digits), with `-dirty` if its engine sources
     *  had uncommitted changes. */
    commit: string;
    /** Identifies the actual engine binary, which may have been built from a different checkout. */
    engineSha256?: string;
    hardware: Hardware;
    settings: BenchmarkSettings;
    runs: BenchmarkRun[];
}

/** The PC that ran a benchmark. */
export interface Hardware {
    /** `Windows`, `Linux` or `macOS`. */
    os: string;
    /** `x64` or `arm64`. */
    arch: string;
    cpu: string;
    /** The RAM in GB (2^30 bytes), as the operating system reports it: a little less than is installed. */
    ramTotalGB: number;
    /** The RAM's pool that the engine was given, in GB. */
    ramAlloc: number;
    /** The GPUs the engine used, in its order. */
    gpus: GpuInfo[];
}

/** A GPU that ran a benchmark, with sizes in GB (2^30 bytes). */
export interface GpuInfo {
    name: string;
    /** Its memory as the driver reports it: a little less than is installed or, on a GPU that shares the RAM,
     *  its own memory plus the RAM it may borrow. */
    vramGB: number;
    /** The memory the engine was given on it: its pool and the dense weights it holds besides. */
    alloc: number;
    /** The memory its experts took when the first generation measurement started (absent from older results). */
    experts?: number;
}

/** The settings a benchmark ran with. */
export interface BenchmarkSettings {
    /** True for the standard settings (the profile's model, engine and memory, the rest standard), false for all of
     *  the profile's settings. */
    standard: boolean;
    /** Conversations generating at once. */
    concurrency: number;
    /** Most tokens per step (conversations and draft tokens together). */
    rows: number;
    /** The drafter setting: `auto`, `on` or `off`. */
    drafter: string;
    temperature: number;
    /** Request keys after model defaults and profile overrides, including sampling and penalties. */
    sampling?: Record<string, string | number>;
    /** The draft acceptance rule, e.g. `typical`. */
    draftRule: string;
    /** The largest prompt chunk read in one pass, in tokens. */
    prefillChunk?: number;
    /** Which prompts the conversations got: `sp` for STANDARD_PROMPTS. */
    prompts: string;
    /** The size of the prompt that measures prompt reading, in tokens (LONG_PROMPT_TOKENS when it was made). */
    longPromptTokens: number;
    /** The engine's other arguments, without file paths, e.g. `--kv int8`. */
    args: string[];
    /** Environment variables set for the engine. */
    env: Record<string, string>;
}

/** The sizes of a model's weights in its layers (the embedding and DeepSeek's engram rows are not counted), which
 *  a BenchmarkEntry records as text (formatModelSpec). */
export interface ModelWeights {
    totalMiB: number;
    /** The routed experts' part of `totalMiB`. */
    expertMiB: number;
    expertsPerToken: number;
    expertsPerLayer: number;
}

/** One run of the benchmark script on an entry's inputs. */
export interface BenchmarkRun {
    /** When the run started (ISO 8601). */
    date: string;
    /** The engine program's file name. */
    engine: string;
    /** Speeds the engine measured at its start, in GB/s. */
    transfer: TransferSpeeds;
    /** Percent of the model's weights in the GPUs' memory when the first generation measurement started. */
    vramPct: number;
    trials: Trial[];
}

/** Speeds in GB/s; a speed the engine did not report is absent. */
export interface TransferSpeeds {
    /** Reading the SSD. */
    ssd?: number;
    /** Copying from RAM to the first GPU (the PCIe link, or the shared memory of an APU). */
    pcie?: number;
    /** Reading the RAM, with every CPU thread. Runs before 2026-12-07 measured copies within it, counting the bytes
     *  read plus the bytes written. */
    ram?: number;
    /** Each GPU reading its own memory. Runs before 2026-12-07 measured copies, as `ram` did. */
    vram?: number[];
}

/** One measurement of generation and of prompt reading. */
export interface Trial {
    /** Tokens all conversations generated while all of them were generating, after the warm-up. */
    genTokens: number;
    genSeconds: number;
    /** Prompt tokens read, and the engine's time reading them. */
    ppTokens: number;
    ppSeconds: number;
    /** Draft tokens checked and kept meanwhile (the engine's counts), when the drafter was loaded. */
    drafted?: number;
    kept?: number;
}

/** The figures of an entry over all its runs: medians of the trials and runs, and the speed bounds. */
export interface BenchmarkSummary {
    genTps: number;
    ppTps: number;
    /** Transfer-only estimates without a drafter if every expert is in RAM (getGenBound, getPromptBound).
     *  These omit compute and assume sequential transfers; they are not strict upper bounds. */
    genBound?: number;
    ppBound?: number;
    transfer: TransferSpeeds;
    vramPct: number;
    /** Share of the draft tokens kept (0 to 1), when the drafter checked any. */
    acceptance?: number;
    /** Most draft tokens per step: rows less conversations while the drafter was loaded, else 0. */
    draftTokens: number;
    /** The latest run's date. */
    date: string;
    trials: number;
}

/** The prompts the benchmark's conversations get, in order (`sp`). The first is the one upstream Strata uses. */
export const STANDARD_PROMPTS: readonly string[] = [
    'Explain how the seasons on Earth work, including the axial tilt, solstices, equinoxes, and differences between '
        + 'hemispheres. Write a detailed explanation of at least 600 words.',
    'Write a traditional Pac-Man clone in plain HTML with embedded JS (controls: arrow keys and WASD)',
    'Propose sprites written in SVG for a Pac-Man clone',
    'Write a recursive-descent parser and evaluator for floating-point math with standard unary/binary operators '
        + 'including + - * / % ^, in a modern C++ console app without 3rd-party libraries',
];

/**
 *  The size of the prompt that measures prompt reading, in the model's tokens: more than one prompt chunk of the
 *  engines' usual 8,192 tokens, so that a larger chunk (--prefill 16384) shows in the speed, but not a whole number
 *  of chunks of that size, as a real prompt seldom is.
 */
export const LONG_PROMPT_TOKENS = 14336;

/** Limits under which a figure counts as bad or slow, marked with `*` (isSlow). */
export const SLOW_LIMITS = { vramPct: 20, ssd: 1, pcie: 5, ram: 25, vram: 200 } as const;

/** The engine arguments that turn off the settings trading answer quality for speed: the benchmark script adds them
 *  to the standard settings so that every result is of the same answers. */
export const HACKS_OFF: readonly string[] = ['--expert-skip-hack', '0', '--expert-drop-pct-hack', '0',
    '--disk-skip-hack', '0', '--route-prior-pct', '0'];

/** Gets the key that tells whether two entries have the same inputs: every field but `runs`. */
export function getEntryKey(entry: Omit<BenchmarkEntry, 'runs'> | BenchmarkEntry): string {
    const { runs: _, ...inputs } = { runs: undefined, ...entry };
    return JSON.stringify(sortKeys(inputs));
}

/** Adds `run` to the entry of `file` that has the inputs of `entry`, or adds `entry` with it. */
export function addRun(file: BenchmarkFile, entry: Omit<BenchmarkEntry, 'runs'>, run: BenchmarkRun): void {
    const key = getEntryKey(entry);
    const existing = file.entries.find(e => getEntryKey(e) === key);
    if (existing)
        existing.runs.push(run);
    else
        file.entries.push({ ...entry, runs: [run] });
}

/** Summarizes an entry over all of its runs and trials. */
export function summarize(entry: BenchmarkEntry): BenchmarkSummary {
    const trials = entry.runs.flatMap(r => r.trials);
    const transfer: TransferSpeeds = {};
    for (const key of ['ssd', 'pcie', 'ram'] as const) {
        const values = entry.runs.map(r => r.transfer[key]).filter(v => v !== undefined);
        if (values.length)
            transfer[key] = median(values);
    }
    const gpus = Math.max(0, ...entry.runs.map(r => r.transfer.vram?.length ?? 0));
    if (gpus)
        transfer.vram = Array.from({ length: gpus }, (_, i) => median(entry.runs.map(r => r.transfer.vram?.[i])
            .filter(v => v !== undefined)));
    const drafted = sum(trials.map(t => t.drafted ?? 0)), kept = sum(trials.map(t => t.kept ?? 0));
    const s = entry.settings, weights = parseModelSpec(entry.modelSpec);
    return {
        genTps: median(trials.map(t => t.genTokens / t.genSeconds)),
        ppTps: median(trials.map(t => t.ppTokens / t.ppSeconds)),
        genBound: weights && getGenBound(weights, transfer, s.concurrency),
        ppBound: weights && getPromptBound(weights, transfer, median(trials.map(t => t.ppTokens)), s.prefillChunk),
        transfer,
        vramPct: median(entry.runs.map(r => r.vramPct)),
        acceptance: drafted > 0 ? kept / drafted : undefined,
        draftTokens: drafted > 0 ? Math.max(0, s.rows - s.concurrency) : 0,
        date: entry.runs.map(r => r.date).sort().at(-1) ?? '',
        trials: trials.length,
    };
}

/**
 *  Gets the generation speed (tokens per second, all conversations together) that the memory speeds allow without
 *  a drafter, if every expert is in RAM: each step reads the dense weights from the GPUs' memory once and, from the
 *  RAM, the experts the step's `concurrency` tokens pick (as many different ones as tokens that pick experts at
 *  random would). Undefined when the RAM's or the GPUs' speed is unknown.
 *  This transfer-only estimate omits compute and overlap.
 */
export function getGenBound(weights: ModelWeights, speeds: TransferSpeeds, concurrency: number)
    : number | undefined {
    const vram = speeds.vram?.length ? sum(speeds.vram) / speeds.vram.length : undefined;
    if (!speeds.ram || !vram || !weights.expertsPerLayer)
        return undefined;
    const picked = 1 - (1 - weights.expertsPerToken / weights.expertsPerLayer) ** concurrency;
    const seconds = getGB(weights.totalMiB - weights.expertMiB) / vram + getGB(weights.expertMiB) * picked / speeds.ram;
    return concurrency / seconds;
}

/**
 *  Gets the prompt-reading speed (tokens per second) that the memory speeds allow if every expert is in RAM: each
 *  prompt chunk of up to `chunk` tokens copies every expert to the GPU once over the PCIe link and reads the dense
 *  weights from the GPU's memory once. Undefined when a speed it needs is unknown.
 *  This is an estimate, not a strict bound: some chunks reach fewer experts, transfers can overlap, and compute
 *  costs are omitted. On unified memory the measured copy rate also shares bandwidth with the GPU's reads.
 */
export function getPromptBound(weights: ModelWeights, speeds: TransferSpeeds, tokens: number, chunk?: number)
    : number | undefined {
    const vram = speeds.vram?.length ? sum(speeds.vram) / speeds.vram.length : undefined;
    if (!speeds.pcie || !vram || !(tokens > 0))
        return undefined;
    const passes = Math.ceil(tokens / (chunk && chunk > 0 ? chunk : tokens));
    const seconds = passes * (getGB(weights.expertMiB) / speeds.pcie + getGB(weights.totalMiB - weights.expertMiB) / vram);
    return tokens / seconds;
}

/** Converts a model's weight sizes into the text of BenchmarkEntry.modelSpec. */
export function formatModelSpec(w: ModelWeights): string {
    return `${w.totalMiB} MiB (${w.totalMiB - w.expertMiB} MiB dense), ${w.expertsPerToken} experts per token, `
        + `${w.expertsPerLayer} experts per layer`;
}

/** Converts the text formatModelSpec makes back into weight sizes; undefined if it has another form. */
export function parseModelSpec(spec: string): ModelWeights | undefined {
    const m = /^(\d+) MiB \((\d+) MiB dense\), (\d+) experts per token, (\d+) experts per layer$/.exec(spec);
    return m ? { totalMiB: +m[1], expertMiB: +m[1] - +m[2], expertsPerToken: +m[3], expertsPerLayer: +m[4] }
        : undefined;
}

/** Tells whether a figure is under its limit in SLOW_LIMITS. */
export function isSlow(kind: keyof typeof SLOW_LIMITS, value: number | undefined): boolean {
    return value !== undefined && value < SLOW_LIMITS[kind];
}

/** Gets the key by which the benchmarks page's URL (`#new=<key>,<key>`) asks it to highlight the entry of the run
 *  started at `runDate` (BenchmarkRun.date): its digits, which need no escaping in a URL or a command line. */
export function getHighlightKey(runDate: string): string {
    return runDate.replace(/\D/g, '');
}

/** Gets a long prompt of repeated plain words, the same at every call, for measuring prompt reading. */
export function getLongPrompt(words = 6000): string {
    const list = ('river stone market lantern copper winter garden signal harbor needle orbit velvet canyon ember '
        + 'ledger quartz meadow anchor violet thunder').split(' ');
    let seed = 7;
    const body = Array.from({ length: words },
        () => list[(seed = (seed * 1103515245 + 12345) % 2 ** 31) % list.length]);
    return `Here is a list of words:\n${body.join(' ')}\n\n`
        + 'Summarize what kinds of words appear in the list, in five sentences.';
}

/** Gets the median of `values` (NaN for none). */
export function median(values: readonly number[]): number {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted.length ? (sorted[(sorted.length - 1) >> 1] + sorted[sorted.length >> 1]) / 2 : NaN;
}

function sum(values: readonly number[]): number {
    return values.reduce((a, b) => a + b, 0);
}

/** Converts MiB to GB (10^9 bytes), the unit of the speeds. */
function getGB(mib: number): number {
    return mib * 2 ** 20 / 1e9;
}

/** Gets a copy of `value` whose objects list their keys in sorted order, so that equal inputs stringify the same. */
function sortKeys(value: unknown): unknown {
    if (Array.isArray(value))
        return value.map(sortKeys);
    if (value && typeof value === 'object')
        return Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b))
            .map(([k, v]) => [k, sortKeys(v)]));
    return value;
}

/**
 *  Benchmark results: the files the benchmark script (app/scripts/benchmark.ts) writes and the benchmarks page
 *  reads, and the figures both derive from them.
 *
 *  Results live in the checkout's `benchmarks/` folder, one file per month and model:
 *  `benchmarks/<YYYY-MM>/benchmark-results-<model>.json` (a `BenchmarkFile`), listed in `benchmarks/index.json`
 *  (a `BenchmarkIndex`). A file holds one `BenchmarkEntry` per set of inputs (model, quant, commit, hardware and
 *  settings). Each start of the engine by the benchmark script measures a battery of tests, or one test of it with
 *  --unload-between; it adds an `EngineLoad` to the entry that has the same inputs (the memory given to the engine
 *  may differ a little: ALLOC_TOLERANCE), and a `TestRun` to each of the entry's tests it measured.
 */

/** Identifies the format of a results file. */
export const BENCHMARK_FORMAT = 'strataq-benchmarks';
/** The version of the format this code writes; readers skip files of other versions. */
export const BENCHMARK_VERSION = 3;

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

/** The results of one set of inputs. Every field but `loads` and `tests` identifies the entry (getInputsKey); the
 *  memory given to the engine need only match within ALLOC_TOLERANCE. */
export interface BenchmarkEntry {
    /** The model's name, e.g. `Qwen3.8-Flash-Next`. */
    model: string;
    /** The pack's quantization, e.g. `IQ3_S` or `ist-das-2.00bpw`. */
    quant: string;
    /** The sizes of the model's weights as the engine reported them (formatModelSpec), e.g. `51681 MiB (3719 MiB
     *  dense), 10 experts per token, 512 experts per layer`. */
    modelSpec: string;
    /** The average bits per weight of the model's files (getBitsPerWeight), which tells the quant's size whatever
     *  its files are named. Not part of the entry's inputs (getInputsKey), as the model's files decide it; absent
     *  from older results. */
    bitsPerWeight?: number;
    /** The git commit of the checkout that ran the benchmark (8 hex digits), with `-dirty` if its engine sources
     *  had uncommitted changes. */
    commit: string;
    /** Identifies the actual engine binary, which may have been built from a different checkout. */
    engineSha256?: string;
    hardware: Hardware;
    settings: BenchmarkSettings;
    engineReported: EngineReported;
    loads: EngineLoad[];
    tests: BenchmarkTest[];
}

/** The fields of a BenchmarkEntry that identify it. */
export type EntryInputs = Omit<BenchmarkEntry, 'loads' | 'tests'>;

/** The PC that ran a benchmark. */
export interface Hardware {
    /** `Windows`, `Linux` or `macOS`. */
    os: string;
    /** `x64` or `arm64`. */
    arch: string;
    cpu: string;
    /** The RAM in GiB, as the operating system reports it: a little less than is installed. */
    ramTotalGiB: number;
    /** The RAM's pool that the engine was given, in GiB. */
    ramAlloc: number;
    /** The GPUs the engine used, in its order. */
    gpus: GpuInfo[];
}

/** A GPU that ran a benchmark, with sizes in GiB. */
export interface GpuInfo {
    name: string;
    /** Its own memory as the driver reports it: a little less than is installed. */
    vramGiB: number;
    /** On a GPU that shares the RAM, the RAM it may borrow besides `vramGiB`. */
    sharedGiB?: number;
    /** The memory the engine was given on it when the first test started: its pool and the dense weights it holds
     *  besides. */
    alloc: number;
}

/** The settings a benchmark ran with, which its tests may override (TestSettings). */
export interface BenchmarkSettings {
    /** True for the standard settings (the model configuration's model, engine and memory, the rest standard),
     *  false for all of its own settings. */
    standard: boolean;
    /** Request keys after model defaults and model configuration overrides, including sampling and penalties. */
    sampling?: Record<string, string | number>;
    /** Which prompts the conversations got: `sp` for STANDARD_PROMPTS. */
    prompts: string;
    /** The size of the prompt that measures prompt reading, in tokens (LONG_PROMPT_TOKENS when it was made). */
    longPromptTokens: number;
    /** The engine's other arguments, without file paths, e.g. `--kv int8`; the settings of the model configuration's
     *  `env` among them as flags. */
    args: string[];
}

/** What the engine said it chose for settings that the arguments may leave to it. */
export interface EngineReported {
    /** The drafter setting: `auto`, `on` or `off` (also `off` for a model without a drafter). */
    drafter: string;
    /** The draft acceptance rule, e.g. `typical`. */
    draftRule: string;
    /** The largest prompt chunk read in one pass, in tokens. */
    prefillChunk?: number;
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

/** One start of the engine by the benchmark script, with what it measured once per start. */
export interface EngineLoad {
    /** When the engine started (ISO 8601). The TestRuns measured in this start have the same date. */
    date: string;
    /** The engine program's file name. */
    engine: string;
    /** Speeds the engine measured at its start, in GB/s. */
    transfer: TransferSpeeds;
    /** Measurements of reading the long prompt (getLongPrompt), with the drafter loaded and without. */
    prompt: PromptTrial[];
    /** The greedy answers (temperature 0, one conversation at a time, in the engine's starting settings) to each of
     *  STANDARD_PROMPTS, of up to 64 tokens each: a change of code or settings that changes them shows the model's
     *  output changed. Absent from results recorded before 8 December 2026. */
    answers?: AnswerPrint[];
    /** What went wrong in this start that its figures do not show, in the benchmark script's words, e.g. the
     *  engine's note that it got fewer conversations than a test asked for. Absent when nothing did. */
    warnings?: string[];
}

/** A short fingerprint of a model's answer, by which two runs can tell whether they answered the same. */
export interface AnswerPrint {
    /** The answer's first characters, to help identify it when comparing runs. */
    start: string;
    /** The first 12 hex digits of the SHA-256 of the whole answer's text. */
    hash: string;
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

/** One measurement of prompt reading: the prompt tokens read and the engine's time reading them. */
export interface PromptTrial {
    tokens: number;
    seconds: number;
    /** Whether the drafter was loaded, which reads the prompt too and takes memory from the experts. */
    drafter: boolean;
}

/** The settings that make one test of the battery; they override the entry's. */
export interface TestSettings {
    /** Conversations generating at once. */
    concurrency: number;
    /** Most tokens per step: the conversations' and the drafter's guesses together, which take the rows the
     *  conversations leave free. */
    rows: number;
    /** The settings the test changes, by name: request keys (as `BenchmarkSettings.sampling` names them, e.g.
     *  `temperature`) and the engine's settings (as its `--list-settings` names them, e.g. `lookahead`). */
    set?: Record<string, string | number>;
}

/** One test of an entry and its runs, each in another start of the engine. */
export interface BenchmarkTest extends TestSettings {
    runs: TestRun[];
}

/** The measurements of a test in one start of the engine. */
export interface TestRun {
    /** The date of the EngineLoad it was measured in. */
    date: string;
    /** Percent of the model's weights in the GPUs' memory when the test's first measurement started. */
    vramPct: number;
    /** Each GPU's memory that experts took then, in GiB. */
    experts?: number[];
    /** The RAM's pool that the engine had then, in GiB. It and `gpuAlloc` are present only when one of them differs
     *  from its entry's Hardware (getRunAllocs). */
    ramAlloc?: number;
    /** The memory the engine had on each GPU then, in GiB, as `GpuInfo.alloc` counts it: it grows by the drafter's
     *  weights once the drafter has loaded. */
    gpuAlloc?: number[];
    trials: GenTrial[];
}

/** One measurement of generation. */
export interface GenTrial {
    /** Tokens all conversations generated while all of them were generating, after the warm-up. */
    tokens: number;
    seconds: number;
    /** Draft tokens checked and kept meanwhile (the engine's counts), when the drafter was loaded. */
    drafted?: number;
    kept?: number;
}

/** A TestRun with the test it belongs to, as the benchmark script measured it. */
export interface TestResult {
    test: TestSettings;
    run: TestRun;
}

/** The figures of a test over all its runs: medians of the trials and runs, and the speed bounds. */
export interface BenchmarkSummary {
    genTps: number;
    /** The prompt-reading speed of the entry's engine starts with the drafter loaded if the test leaves rows free
     *  for its guesses, else without. */
    ppTps: number;
    /** Transfer-only estimates without a drafter (getGenBound, getPromptBound). These omit compute and assume
     *  sequential transfers; they are not strict upper bounds. */
    genBound?: number;
    ppBound?: number;
    transfer: TransferSpeeds;
    vramPct: number;
    /** Share of the draft tokens kept (0 to 1), when the drafter checked any. */
    acceptance?: number;
    /** The latest run's date. */
    date: string;
    trials: number;
    /** The answer fingerprints of the latest engine start of the test that recorded any (EngineLoad.answers). */
    answers?: AnswerPrint[];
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

/**
 *  The limits by which findHobbles judges a run. `experts`: the share of the experts that, with the dense weights,
 *  the GPUs must hold for any memory to be enough. `gpu` and `ram`: the shares of a memory's size under which the
 *  memory the engine got counts as low; the RAM's is lower, as the system and other programs take more of it. Like
 *  isSlow's limits, these are applied when the results are shown, not stored, so they can change.
 */
export const HOBBLE_LIMITS = { experts: 0.5, gpu: 0.75, ram: 0.5 } as const;

/** The engine arguments that turn off the settings trading answer quality for speed: the benchmark script adds them
 *  to the standard settings so that every result is of the same answers. */
export const HACKS_OFF: readonly string[] = ['--expert-skip-hack', '0', '--expert-drop-pct-hack', '0',
    '--disk-skip-hack', '0', '--route-prior-pct', '0'];

/**
 *  How much the memory given to the engine (Hardware's `ramAlloc` and each GPU's `alloc`) may differ between two
 *  engine starts that share an entry, as a share of the larger figure. The engine takes what the operating system
 *  has free at its start, which varies by a few percent, and a GPU's figure grows by the drafter's weights when the
 *  drafter loads; a separate entry for each would split the runs of one setup.
 */
export const ALLOC_TOLERANCE = 0.05;

/** Gets the key that tells whether two entries, or two tests, have the same inputs: every field but their
 *  measurements (`loads`, `tests` and `runs`), `bitsPerWeight` and the memory given to the engine, which addLoad
 *  compares within ALLOC_TOLERANCE. */
export function getInputsKey(item: EntryInputs | TestSettings): string {
    const { loads: _, tests: __, runs: ___, bitsPerWeight: ____, ...inputs } = { loads: undefined, tests: undefined,
        runs: undefined, bitsPerWeight: undefined, ...item };
    // (JSON leaves out the memory figures, made undefined)
    const hardware = 'hardware' in inputs ? { ...inputs.hardware, ramAlloc: undefined,
        gpus: inputs.hardware.gpus.map(g => ({ ...g, alloc: undefined })) } : undefined;
    return JSON.stringify(sortKeys({ ...inputs, hardware }));
}

/** Adds an engine start's `load` and test `results` to the entry of `file` that has the inputs `inputs` (and to its
 *  tests that have the results' settings), adding the entry and tests that are not there yet. The entry keeps its
 *  memory figures; a run keeps its own (`TestRun.ramAlloc`, `gpuAlloc`) only where they differ from them. */
export function addLoad(file: BenchmarkFile, inputs: EntryInputs, load: EngineLoad,
    results: readonly TestResult[]): void {
    const key = getInputsKey(inputs), allocs = getAllocs(inputs.hardware);
    let entry = file.entries.find(e => getInputsKey(e) === key && getAllocs(e.hardware)
        .every((gb, i) => Math.abs(gb - allocs[i]) <= ALLOC_TOLERANCE * Math.max(gb, allocs[i])));
    if (!entry)
        file.entries.push(entry = { ...inputs, loads: [], tests: [] });
    entry.bitsPerWeight ??= inputs.bitsPerWeight;
    entry.loads.push(load);
    for (const { test, run } of results) {
        const testKey = getInputsKey(test), recorded = omitEntryAllocs(run, entry.hardware);
        const existing = entry.tests.find(t => getInputsKey(t) === testKey);
        if (existing)
            existing.runs.push(recorded);
        else
            entry.tests.push({ ...test, runs: [recorded] });
    }
}

/** Gets the memory the engine had when `run` started, in GiB: the RAM's pool, then each GPU's. */
export function getRunAllocs(hardware: Hardware, run: TestRun | undefined): number[] {
    return run?.ramAlloc !== undefined && run.gpuAlloc ? [run.ramAlloc, ...run.gpuAlloc] : getAllocs(hardware);
}

/** Summarizes one of an entry's tests over all of its runs and trials. */
export function summarize(entry: BenchmarkEntry, test: BenchmarkTest): BenchmarkSummary {
    const trials = test.runs.flatMap(r => r.trials);
    const drafter = test.rows > test.concurrency;
    const dates = new Set(test.runs.map(r => r.date));
    const loads = entry.loads.filter(l => dates.has(l.date));
    const prompts = loads.flatMap(l => l.prompt).filter(p => p.drafter === drafter);
    const transfer: TransferSpeeds = {};
    for (const key of ['ssd', 'pcie', 'ram'] as const) {
        const values = loads.map(l => l.transfer[key]).filter(v => v !== undefined);
        if (values.length)
            transfer[key] = median(values);
    }
    const gpus = Math.max(0, ...loads.map(l => l.transfer.vram?.length ?? 0));
    if (gpus)
        transfer.vram = Array.from({ length: gpus }, (_, i) => median(loads.map(l => l.transfer.vram?.[i])
            .filter(v => v !== undefined)));
    const drafted = sum(trials.map(t => t.drafted ?? 0)), kept = sum(trials.map(t => t.kept ?? 0));
    const weights = parseModelSpec(entry.modelSpec);
    return {
        genTps: median(trials.map(t => t.tokens / t.seconds)),
        ppTps: median(prompts.map(p => p.tokens / p.seconds)),
        genBound: weights && getGenBound(weights, transfer, test.concurrency),
        ppBound: weights && getPromptBound(weights, transfer, median(prompts.map(p => p.tokens)),
            entry.engineReported.prefillChunk),
        transfer,
        vramPct: median(test.runs.map(r => r.vramPct)),
        acceptance: drafted > 0 ? kept / drafted : undefined,
        date: test.runs.map(r => r.date).sort().at(-1) ?? '',
        trials: trials.length,
        answers: loads.filter(l => l.answers).sort((a, b) => a.date.localeCompare(b.date)).at(-1)?.answers,
    };
}

/** Describes a test as the benchmarks page and the benchmark script show it: conversations + draft rows, with the
 *  settings it changes, e.g. `2 + 6, temperature=0`. */
export function formatTest(test: TestSettings): string {
    return [`${test.concurrency} + ${test.rows - test.concurrency}`, ...formatSet(test)].join(', ');
}

/** Gets the settings a test changes as `name=value` texts. */
export function formatSet(test: TestSettings): string[] {
    return Object.entries(test.set ?? {}).map(([name, value]) => `${name}=${value}`);
}

/** Gets the temperature of a test's requests. */
export function getTemperature(entry: BenchmarkEntry, test: TestSettings): number {
    return Number(test.set?.temperature ?? entry.settings.sampling?.temperature ?? 0);
}

/**
 *  Gets the generation speed (tokens per second, all conversations together) that the GPUs' memory speed allows
 *  without a drafter: each step reads from the GPUs' memory the dense weights once and the experts the step's
 *  `concurrency` tokens pick (as many different ones as tokens that pick experts at random would). It ignores where
 *  the experts actually are: the share of the reads that the GPUs hold is unknown, and higher than their share of the
 *  experts, since they hold the most used ones. Undefined when the GPUs' speed is unknown.
 *  This transfer-only estimate omits compute and overlap.
 */
export function getGenBound(weights: ModelWeights, speeds: TransferSpeeds, concurrency: number)
    : number | undefined {
    const vram = speeds.vram?.length ? sum(speeds.vram) / speeds.vram.length : undefined;
    if (!vram || !weights.expertsPerLayer)
        return undefined;
    const picked = 1 - (1 - weights.expertsPerToken / weights.expertsPerLayer) ** concurrency;
    return concurrency * vram / getGB(weights.totalMiB - weights.expertMiB + weights.expertMiB * picked);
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
    const seconds = passes * (getGB(weights.expertMiB) / speeds.pcie
        + getGB(weights.totalMiB - weights.expertMiB) / vram);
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

/**
 *  Finds unusually low memory allocations for the benchmark script and page, using HOBBLE_LIMITS. None counts when
 *  the GPUs hold the dense weights and HOBBLE_LIMITS.experts of the experts; RAM counts only when the weights do not
 *  fit in the GPUs and RAM together. Unknown or zero weight sizes are left unclassified. The allocations are those of `run`
 *  (getRunAllocs), or `hardware` without one. On a GPU that shares RAM, RAM is not judged separately.
 *  Gets one text per low allocation, e.g. `NVIDIA GeForce RTX 3060 got 1.0 of 11.6 GiB`; none if no limit applies.
 */
export function findHobbles(hardware: Hardware, run: TestRun | undefined, weights: ModelWeights | undefined)
    : string[] {
    if (!weights || !(weights.totalMiB > 0))
        return [];
    const [ram, ...gpus] = getRunAllocs(hardware, run), modelGiB = weights.totalMiB / 1024;
    const gpuGiB = sum(gpus), shared = hardware.gpus.some(g => g.sharedGiB !== undefined);
    if (gpuGiB >= (weights.totalMiB - (1 - HOBBLE_LIMITS.experts) * weights.expertMiB) / 1024)
        return [];
    const low = hardware.gpus.flatMap((g, i) => gpus[i] < HOBBLE_LIMITS.gpu * g.vramGiB
        ? [formatHobble(g.name, gpus[i], g.vramGiB)] : []);
    if (!shared && gpuGiB + ram < modelGiB && ram < HOBBLE_LIMITS.ram * hardware.ramTotalGiB)
        low.push(formatHobble('the RAM', ram, hardware.ramTotalGiB));
    return low;
}

/** Gets the key by which the benchmarks page's URL (`#new=<key>,<key>`) asks it to highlight the tests measured in
 *  the engine start of `loadDate` (EngineLoad.date): its digits, which need no escaping in a URL or a command line. */
export function getHighlightKey(loadDate: string): string {
    return loadDate.replace(/\D/g, '');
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

/** Gets the memory given to the engine as Hardware records it, in GiB: the RAM's pool, then each GPU's. */
function getAllocs(hardware: Hardware): number[] {
    return [hardware.ramAlloc, ...hardware.gpus.map(g => g.alloc)];
}

/** Gets `run` without its memory figures when they are its entry's (`hardware`). */
function omitEntryAllocs(run: TestRun, hardware: Hardware): TestRun {
    const { ramAlloc: _, gpuAlloc: __, ...rest } = run, entryAllocs = getAllocs(hardware);
    return getRunAllocs(hardware, run).every((gb, i) => gb === entryAllocs[i]) ? rest : run;
}

function formatHobble(memory: string, gib: number, size: number): string {
    return `${memory} got ${gib.toFixed(1)} of ${size.toFixed(1)} GiB`;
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

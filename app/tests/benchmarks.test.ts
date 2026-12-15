import { describe, expect, it } from 'vitest';

import {
    addLoad, BENCHMARK_FORMAT, BENCHMARK_VERSION, findHobbles, formatModelSpec, formatTest, getGenBound, getPromptBound,
    getRunAllocs, parseModelSpec, summarize, type BenchmarkFile, type EngineLoad, type EntryInputs, type ModelWeights,
    type TestResult,
} from '../src/base/benchmarks.ts';

/** A model's weights and an entry's inputs; the figures are made up for the tests. */
const WEIGHTS: ModelWeights = { totalMiB: 10000, expertMiB: 9000, expertsPerToken: 8, expertsPerLayer: 128 };
const INPUTS: EntryInputs = {
    model: 'Test-Model', quant: 'Q4_TEST', modelSpec: formatModelSpec(WEIGHTS), commit: '00000000',
    hardware: { os: 'Linux', arch: 'x64', cpu: 'Test CPU', ramTotalGiB: 64, ramAlloc: 32,
        gpus: [{ name: 'Test GPU', vramGiB: 16, alloc: 14 }] },
    settings: { standard: true, prompts: 'sp', longPromptTokens: 14336, args: ['--max-context 128000'],
        sampling: { temperature: 0.7 } },
    engineReported: { drafter: 'auto', draftRule: 'typical', prefillChunk: 4096 },
};

/** Makes an engine start's load whose prompt trials read `pp` tokens per second without the drafter and half that
 *  with it, and the results of two tests: 2 + 0 and 2 + 2 generating `gen` tokens per second. */
function makeLoad(date: string, gen: number[], pp: number[]): { load: EngineLoad; results: TestResult[] } {
    const trials = gen.map(g => ({ tokens: g * 20, seconds: 20, drafted: 100, kept: 80 }));
    return {
        load: { date, engine: 'test-engine', transfer: { ssd: 2, pcie: 20, ram: 60, vram: [400] },
            prompt: pp.flatMap(p => [{ tokens: p * 10, seconds: 10, drafter: false },
                { tokens: p * 10, seconds: 20, drafter: true }]) },
        results: [{ test: { concurrency: 2, rows: 2 }, run: { date, vramPct: 30, trials } },
            { test: { concurrency: 2, rows: 4 }, run: { date, vramPct: 25, trials } }],
    };
}

describe('addLoad', () => {
    it('adds a load to the entry with the same inputs, and runs to its tests, whatever the order of their keys', () => {
        const file: BenchmarkFile = { format: BENCHMARK_FORMAT, version: BENCHMARK_VERSION, entries: [] };
        const first = makeLoad('2026-12-01T00:00:00Z', [10, 11], [500, 510]);
        addLoad(file, INPUTS, first.load, first.results);
        const second = makeLoad('2026-12-02T00:00:00Z', [12], [520]);
        const reordered = Object.fromEntries(Object.entries(INPUTS).reverse()) as typeof INPUTS;
        addLoad(file, reordered, second.load, [{ ...second.results[1], test: { rows: 4, concurrency: 2 } }]);
        expect(file.entries).toHaveLength(1);
        expect(file.entries[0].loads).toHaveLength(2);
        expect(file.entries[0].tests.map(t => t.runs.length)).toEqual([1, 2]);
        addLoad(file, { ...INPUTS, commit: '11111111' }, second.load, second.results);
        expect(file.entries).toHaveLength(2);
    });

    it('adds bits per weight to an entry recorded without them, as they are not an input', () => {
        const file: BenchmarkFile = { format: BENCHMARK_FORMAT, version: BENCHMARK_VERSION, entries: [] };
        const { load, results } = makeLoad('2026-12-01T00:00:00Z', [10], [500]);
        addLoad(file, INPUTS, load, results);
        addLoad(file, { ...INPUTS, bitsPerWeight: 4.85 }, load, results);
        addLoad(file, { ...INPUTS, bitsPerWeight: 5 }, load, results);
        expect(file.entries).toHaveLength(1);
        expect(file.entries[0].bitsPerWeight).toBe(4.85);
    });

    it('keeps optional answer fingerprints and puts the latest in the page summary', () => {
        const file: BenchmarkFile = { format: BENCHMARK_FORMAT, version: BENCHMARK_VERSION, entries: [] };
        const { load, results } = makeLoad('2026-12-01T00:00:00Z', [10], [500]);
        addLoad(file, INPUTS, load, results);
        const entry = file.entries[0], before = summarize(entry, entry.tests[0]);
        const answers = [{ start: 'Hello', hash: '185f8db32271' }];
        addLoad(file, INPUTS, { ...load, answers }, results);
        const saved = JSON.parse(JSON.stringify(file)) as BenchmarkFile;
        expect(saved.entries).toHaveLength(1);
        expect(saved.entries[0].loads[0].answers).toBeUndefined();
        expect(saved.entries[0].loads[1].answers).toEqual(answers);
        expect(summarize(entry, entry.tests[0])).toEqual({ ...before, trials: before.trials * 2, answers });
    });

    it('keeps different engine binaries, sampling requests and tests\' settings separate', () => {
        const file: BenchmarkFile = { format: BENCHMARK_FORMAT, version: BENCHMARK_VERSION, entries: [] };
        const { load, results } = makeLoad('2026-12-01T00:00:00Z', [10], [500]);
        const inputs = { ...INPUTS, engineSha256: 'binary-a' };
        addLoad(file, inputs, load, results);
        addLoad(file, { ...inputs, engineSha256: 'binary-b' }, load, results);
        addLoad(file, { ...inputs, settings: { ...inputs.settings, sampling: { temperature: 0.7, top_k: 40 } } },
            load, results);
        expect(file.entries).toHaveLength(3);
        addLoad(file, inputs, load, [{ ...results[1], test: { ...results[1].test, set: { temperature: 0 } } }]);
        addLoad(file, inputs, load, [{ ...results[1], test: { ...results[1].test, set: { lookahead: 3 } } }]);
        addLoad(file, inputs, load, [{ ...results[1], test: { ...results[1].test, set: { temperature: 0 } } }]);
        expect(file.entries[0].tests.map(t => t.runs.length)).toEqual([1, 1, 2, 1]);
    });

    it('shares an entry among starts given memory within ALLOC_TOLERANCE, keeping the first one\'s', () => {
        const file: BenchmarkFile = { format: BENCHMARK_FORMAT, version: BENCHMARK_VERSION, entries: [] };
        const { load, results } = makeLoad('2026-12-01T00:00:00Z', [10], [500]);
        const withAllocs = (ram: number, gpu: number): EntryInputs => ({ ...INPUTS,
            hardware: { ...INPUTS.hardware, ramAlloc: ram, gpus: [{ ...INPUTS.hardware.gpus[0], alloc: gpu }] } });
        addLoad(file, INPUTS, load, results);
        addLoad(file, withAllocs(33, 13.5), load, results);
        expect(file.entries).toHaveLength(1);
        expect(file.entries[0].hardware).toEqual(INPUTS.hardware);
        addLoad(file, withAllocs(34, 14), load, results);
        addLoad(file, withAllocs(32, 14.8), load, results);
        expect(file.entries).toHaveLength(3);
    });

    it('records a run\'s memory figures only where they differ from its entry\'s', () => {
        const file: BenchmarkFile = { format: BENCHMARK_FORMAT, version: BENCHMARK_VERSION, entries: [] };
        const { load, results: [plain, drafting] } = makeLoad('2026-12-01T00:00:00Z', [10], [500]);
        addLoad(file, INPUTS, load, [{ ...plain, run: { ...plain.run, ramAlloc: 32, gpuAlloc: [14] } },
            { ...drafting, run: { ...drafting.run, ramAlloc: 32, gpuAlloc: [14.3] } }]);
        const [plainRun, draftingRun] = file.entries[0].tests.map(t => t.runs[0]);
        expect(plainRun).not.toHaveProperty('ramAlloc');
        expect(plainRun).not.toHaveProperty('gpuAlloc');
        expect(getRunAllocs(INPUTS.hardware, plainRun)).toEqual([32, 14]);
        expect(draftingRun).toMatchObject({ ramAlloc: 32, gpuAlloc: [14.3] });
        expect(getRunAllocs(INPUTS.hardware, draftingRun)).toEqual([32, 14.3]);
    });
});

describe('summarize', () => {
    it('takes medians over every trial of a test, and the prompt speed of its drafter state', () => {
        const file: BenchmarkFile = { format: BENCHMARK_FORMAT, version: BENCHMARK_VERSION, entries: [] };
        for (const [date, gen, pp] of [['2026-12-01T00:00:00Z', [10, 11], [500, 510]],
            ['2026-12-02T00:00:00Z', [12], [520]]] as const) {
            const { load, results } = makeLoad(date, [...gen], [...pp]);
            addLoad(file, INPUTS, load, results);
        }
        const entry = file.entries[0];
        const [plain, drafting] = entry.tests.map(t => summarize(entry, t));
        expect(plain.genTps).toBeCloseTo(11);
        expect(plain.ppTps).toBeCloseTo(510);
        expect(drafting.ppTps).toBeCloseTo(255);
        expect(plain.vramPct).toBe(30);
        expect(drafting.acceptance).toBeCloseTo(0.8);
        expect(plain.trials).toBe(3);
        expect(plain.date).toBe('2026-12-02T00:00:00Z');
        expect(plain.transfer).toEqual({ ssd: 2, pcie: 20, ram: 60, vram: [400] });
    });

    it('uses load measurements only from starts that ran the test', () => {
        const first = makeLoad('2026-12-01T00:00:00Z', [10], [500]);
        const other = makeLoad('2026-12-02T00:00:00Z', [12], [9000]);
        other.load.transfer = { ram: 9000, vram: [9000] };
        const file: BenchmarkFile = { format: BENCHMARK_FORMAT, version: BENCHMARK_VERSION, entries: [] };
        addLoad(file, INPUTS, first.load, first.results);
        addLoad(file, INPUTS, other.load, [other.results[1]]);
        const entry = file.entries[0], plain = summarize(entry, entry.tests[0]);
        expect(plain.ppTps).toBe(500);
        expect(plain.transfer).toEqual(first.load.transfer);
    });
});

describe('formatTest', () => {
    it('shows conversations + draft rows, and the settings it changes', () => {
        expect(formatTest({ concurrency: 2, rows: 8 })).toBe('2 + 6');
        expect(formatTest({ concurrency: 2, rows: 8, set: { temperature: 0, 'draft-rule': 'exact' } }))
            .toBe('2 + 6, temperature=0, draft-rule=exact');
    });
});

describe('the model spec', () => {
    it('reads back the weights it was made of', () => {
        expect(INPUTS.modelSpec).toBe('10000 MiB (1000 MiB dense), 8 experts per token, 128 experts per layer');
        expect(parseModelSpec(INPUTS.modelSpec)).toEqual(WEIGHTS);
        expect(parseModelSpec('10000 MiB')).toBeUndefined();
    });
});

describe('findHobbles', () => {
    /** A model larger than these tests' GPU allocations (made-up sizes). */
    const BIG: ModelWeights = { ...WEIGHTS, totalMiB: 51681, expertMiB: 48000 };
    const makeHardware = (ram: number, gpus: number[], shared?: number): EntryInputs['hardware'] => ({
        ...INPUTS.hardware, ramTotalGiB: 46.9, ramAlloc: ram,
        gpus: [{ name: 'Card A', vramGiB: 19.6, alloc: gpus[0], sharedGiB: shared },
            { name: 'Card B', vramGiB: 11.6, alloc: gpus[1] }] });

    it('names each GPU that got under 75% of its memory while the model did not fit', () => {
        expect(findHobbles(makeHardware(31.6, [10.1, 1]), undefined, BIG))
            .toEqual(['Card A got 10.1 of 19.6 GiB', 'Card B got 1.0 of 11.6 GiB']);
        expect(findHobbles(makeHardware(31.6, [18.1, 10]), undefined, BIG)).toEqual([]);
    });

    it('accepts any memory when the GPUs hold the dense weights and half of the experts', () => {
        // BIG's dense weights and half its experts are 3681 + 24000 MiB, or 27.03 GiB
        expect(findHobbles(makeHardware(31.6, [19.6, 7.5]), undefined, BIG)).toEqual([]);
        expect(findHobbles(makeHardware(31.6, [19.6, 7.4]), undefined, BIG)).toEqual(['Card B got 7.4 of 11.6 GiB']);
    });

    it('accepts any memory when the model fits in the GPUs, and leaves unknown model sizes unclassified', () => {
        expect(findHobbles(makeHardware(31.6, [10.1, 1]), undefined, WEIGHTS)).toEqual([]);
        expect(findHobbles(makeHardware(31.6, [10.1, 1]), undefined, undefined)).toEqual([]);
        expect(findHobbles(makeHardware(31.6, [10.1, 1]), undefined, { ...WEIGHTS, totalMiB: 0 })).toEqual([]);
    });

    it('judges the RAM at half its size, unless a GPU shares it', () => {
        expect(findHobbles(makeHardware(20, [15, 9]), undefined, BIG)).toEqual(['the RAM got 20.0 of 46.9 GiB']);
        expect(findHobbles(makeHardware(20, [15, 9], 30), undefined, BIG)).toEqual([]);
        expect(findHobbles(makeHardware(24, [15, 9]), undefined, BIG)).toEqual([]);
    });

    it('accepts allocations exactly at the limits, and a model that exactly fits', () => {
        expect(findHobbles(makeHardware(46.9 / 2, [19.6 * 0.75, 11.6 * 0.75]), undefined, BIG)).toEqual([]);
        expect(findHobbles(makeHardware(0, [8, 2]), undefined, { ...WEIGHTS, totalMiB: 10 * 1024 })).toEqual([]);
        expect(findHobbles(makeHardware(20, [18, 10]), undefined, { ...BIG, totalMiB: 48 * 1024 })).toEqual([]);
    });

    it('judges the memory of the run when it has its own', () => {
        const run = { date: '', vramPct: 0, trials: [], ramAlloc: 31.6, gpuAlloc: [18.1, 1] };
        expect(findHobbles(makeHardware(31.6, [18.1, 10]), run, BIG)).toEqual(['Card B got 1.0 of 11.6 GiB']);
    });
});

describe('the speed bounds', () => {
    const GB = 2 ** 20 / 1e9; // GB per MiB
    it('read the dense weights and the picked experts from VRAM per step, wherever the experts are', () => {
        const picked = 1 - (1 - 8 / 128) ** 2;
        const seconds = (1000 + 9000 * picked) * GB / 400;
        expect(getGenBound(WEIGHTS, { ram: 60, vram: [400] }, 2)).toBeCloseTo(2 / seconds);
        expect(getGenBound(WEIGHTS, { vram: [400] }, 2)).toBeCloseTo(2 / seconds);
        expect(getGenBound(WEIGHTS, { ram: 60 }, 2)).toBeUndefined();
    });

    it('copy every expert over PCIe once per prompt chunk', () => {
        const pass = 9000 * GB / 20 + 1000 * GB / 400;
        expect(getPromptBound(WEIGHTS, { pcie: 20, vram: [400] }, 5000, 4096)).toBeCloseTo(5000 / (2 * pass));
        expect(getPromptBound(WEIGHTS, { pcie: 20 }, 5000, 4096)).toBeUndefined();
    });
});

import { describe, expect, it } from 'vitest';

import {
    addRun, BENCHMARK_FORMAT, BENCHMARK_VERSION, formatModelSpec, getGenBound, getPromptBound, parseModelSpec,
    summarize, type BenchmarkEntry, type BenchmarkFile, type BenchmarkRun, type ModelWeights,
} from '../src/base/benchmarks.ts';

/** A model's weights and an entry's inputs; the figures are made up for the tests. */
const WEIGHTS: ModelWeights = { totalMiB: 10000, expertMiB: 9000, expertsPerToken: 8, expertsPerLayer: 128 };
const INPUTS: Omit<BenchmarkEntry, 'runs'> = {
    model: 'Test-Model', quant: 'Q4_TEST', modelSpec: formatModelSpec(WEIGHTS), commit: '00000000',
    hardware: { os: 'Linux', arch: 'x64', cpu: 'Test CPU', ramTotalGB: 64, ramAlloc: 32,
        gpus: [{ name: 'Test GPU', vramGB: 16, alloc: 14, experts: 12 }] },
    settings: {
        standard: true, concurrency: 2, rows: 4, drafter: 'auto', temperature: 0.7, draftRule: 'typical',
        prefillChunk: 4096, prompts: 'sp', longPromptTokens: 14336, args: ['--max-context 128000'], env: {},
    },
};

function makeRun(date: string, gen: number[], pp: number[]): BenchmarkRun {
    return {
        date, engine: 'test-engine', vramPct: 30, transfer: { ssd: 2, pcie: 20, ram: 60, vram: [400] },
        trials: gen.map((g, i) => ({ genTokens: g * 20, genSeconds: 20, ppTokens: pp[i] * 10, ppSeconds: 10,
            drafted: 100, kept: 80 })),
    };
}

describe('addRun', () => {
    it('adds a run to the entry with the same inputs, whatever the order of their keys', () => {
        const file: BenchmarkFile = { format: BENCHMARK_FORMAT, version: BENCHMARK_VERSION, entries: [] };
        addRun(file, INPUTS, makeRun('2026-12-01T00:00:00Z', [10, 11], [500, 510]));
        const reordered = Object.fromEntries(Object.entries(INPUTS).reverse()) as typeof INPUTS;
        addRun(file, reordered, makeRun('2026-12-02T00:00:00Z', [12], [520]));
        expect(file.entries).toHaveLength(1);
        expect(file.entries[0].runs).toHaveLength(2);
        addRun(file, { ...INPUTS, commit: '11111111' }, makeRun('2026-12-03T00:00:00Z', [9], [400]));
        expect(file.entries).toHaveLength(2);
    });

    it('keeps different engine binaries and sampling requests separate', () => {
        const file: BenchmarkFile = { format: BENCHMARK_FORMAT, version: BENCHMARK_VERSION, entries: [] };
        const run = makeRun('2026-12-01T00:00:00Z', [10], [500]);
        const inputs = { ...INPUTS, engineSha256: 'binary-a',
            settings: { ...INPUTS.settings, sampling: { temperature: 0.7, top_k: 20 } } };
        addRun(file, inputs, run);
        addRun(file, { ...inputs, engineSha256: 'binary-b' }, run);
        addRun(file, { ...inputs, settings: { ...inputs.settings, sampling: { temperature: 0.7, top_k: 40 } } }, run);
        expect(file.entries).toHaveLength(3);
    });
});

describe('summarize', () => {
    it('takes medians over every trial of every run', () => {
        const entry = { ...INPUTS, runs: [makeRun('2026-12-01T00:00:00Z', [10, 11], [500, 510]),
            makeRun('2026-12-02T00:00:00Z', [12], [520])] };
        const s = summarize(entry);
        expect(s.genTps).toBeCloseTo(11);
        expect(s.ppTps).toBeCloseTo(510);
        expect(s.acceptance).toBeCloseTo(0.8);
        expect(s.draftTokens).toBe(2);
        expect(s.trials).toBe(3);
        expect(s.date).toBe('2026-12-02T00:00:00Z');
        expect(s.transfer).toEqual({ ssd: 2, pcie: 20, ram: 60, vram: [400] });
    });
});

describe('the model spec', () => {
    it('reads back the weights it was made of', () => {
        expect(INPUTS.modelSpec).toBe('10000 MiB (1000 MiB dense), 8 experts per token, 128 experts per layer');
        expect(parseModelSpec(INPUTS.modelSpec)).toEqual(WEIGHTS);
        expect(parseModelSpec('10000 MiB')).toBeUndefined();
    });
});

describe('the speed bounds', () => {
    const GB = 2 ** 20 / 1e9; // GB per MiB
    it('read the dense weights from VRAM and the picked experts from RAM per step', () => {
        const picked = 1 - (1 - 8 / 128) ** 2;
        const seconds = 1000 * GB / 400 + 9000 * GB * picked / 60;
        expect(getGenBound(WEIGHTS, { ram: 60, vram: [400] }, 2)).toBeCloseTo(2 / seconds);
        expect(getGenBound(WEIGHTS, { vram: [400] }, 2)).toBeUndefined();
    });

    it('copy every expert over PCIe once per prompt chunk', () => {
        const pass = 9000 * GB / 20 + 1000 * GB / 400;
        expect(getPromptBound(WEIGHTS, { pcie: 20, vram: [400] }, 5000, 4096)).toBeCloseTo(5000 / (2 * pass));
        expect(getPromptBound(WEIGHTS, { pcie: 20 }, 5000, 4096)).toBeUndefined();
    });
});

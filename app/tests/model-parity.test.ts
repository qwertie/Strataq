import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { type DoneStats, type MemoryReport } from '../src/base/engine-types.ts';
import { type ExpertPlacement, type ExpertRecord, type GenerateOptions } from '../src/engine/engine.ts';
import { compareRows, findSnapshot, getKlDivergence, getPackKey, report, SNAPSHOTS, type ParityResult, type Row,
    type Setup } from '../scripts/parity/results.ts';
import { chooseGpuExperts, countLayers, draw, runOnGpus, runStreamed, toRow,
    type ParityEngine } from '../scripts/parity/setups.ts';

/** Every third expert of 48 layers of 512. */
const EXPERTS = new Set(Array.from({ length: 48 }, (_, layer) =>
    Array.from({ length: 171 }, (_, i) => `${layer}:${3 * i}`)).flat());

let printed: string[];
beforeEach(() => {
    printed = [];
    vi.spyOn(console, 'log').mockImplementation((line: string) => void printed.push(line));
});
afterEach(() => vi.restoreAllMocks());

describe('choosing the mixed setups\' experts', () => {
    it('draws as the Python tool did', () => {
        // Expected values from int.from_bytes(sha256(repr(key).encode()).digest()[:8], 'big') / 2**64
        expect(draw(1)).toBe(0.15934775407018462);
        expect(draw(1, 5)).toBe(0.43909619182080195);
        expect(draw(1, 5, 3)).toBe(0.09220136483966829);
        expect(draw(2, 47, 511)).toBe(0.28640337238159613);
        expect(draw(7, 0, 0)).toBe(0.8393064999606679);
    });

    it('divides the experts into complementary halves with one-sided layers', () => {
        const mix80 = chooseGpuExperts(EXPERTS, 0.8, 1), mix20 = chooseGpuExperts(EXPERTS, 0.2, 1);
        expect(new Set([...mix80.gpu, ...mix20.gpu])).toEqual(EXPERTS);
        expect([...mix80.gpu].filter(e => mix20.gpu.has(e))).toEqual([]);
        expect(mix80.layers.size).toBeGreaterThan(0);
        expect(mix20.layers.size).toBe(0);
        expect([...EXPERTS].filter(e => mix80.layers.has(Number(e.split(':')[0]))).every(e => mix80.gpu.has(e)))
            .toBe(true);
        expect(Math.abs(mix80.gpu.size / EXPERTS.size - 0.8)).toBeLessThan(0.05);
        const sides = (gpu: Set<string>) => countLayers({ gpu, cpu: new Set([...EXPERTS].filter(e => !gpu.has(e))) });
        const sides80 = sides(mix80.gpu), sides20 = sides(mix20.gpu);
        expect(sides80.layers_all_gpu).toBeGreaterThan(0);
        expect(sides80.layers_all_cpu).toBe(0);
        expect(sides20.layers_all_cpu).toBe(sides80.layers_all_gpu);
        expect(sides20.layers_all_gpu).toBe(0);
    });

    it('depends on the seed and not on the other experts', () => {
        const gpu = (experts: Set<string>, share: number, seed: number) => chooseGpuExperts(experts, share, seed).gpu;
        expect(gpu(EXPERTS, 0.8, 1)).not.toEqual(gpu(EXPERTS, 0.8, 2));
        const fewer = new Set([...EXPERTS].filter(e => Number(e.split(':')[0]) < 24));
        expect(gpu(fewer, 0.8, 1)).toEqual(new Set([...gpu(EXPERTS, 0.8, 1)].filter(e => fewer.has(e))));
        expect(gpu(EXPERTS, 1, 1)).toEqual(EXPERTS);
        expect(gpu(EXPERTS, 0, 1).size).toBe(0);
    });
});

describe('rows and their comparison', () => {
    it('reads log-probability events and compares rows', () => {
        const row = toRow({ type: 'logprob', logprob: -0.5, top: [[5, -0.4], [6, -1.2], [7, -3]], hash: '00ff' });
        expect(row).toEqual([-0.5, '00ff', [5, 6, 7], [-0.4, -1.2, -3]]);
        expect(compareRows([row, row], [row, row])).toEqual({ top1: 1, klMean: 0, klMax: 0, identical: true });
        const moved: Row = [-0.5, '0100', [6, 5, 7], [-0.4, -1.2, -3]];
        const m = compareRows([row, row], [row, moved]);
        expect(m.top1).toBe(0.5);
        expect(m.identical).toBe(false);
        expect(m.klMean).toBeGreaterThan(0);
        expect(m.klMean).toBeLessThan(m.klMax);
        expect(m.klMax).toBeCloseTo(getKlDivergence(row, moved), 12);
        // A token Q does not list counts at Q's least listed log probability
        expect(getKlDivergence(row, [-0.5, '0', [5, 6, 8], [-0.4, -1.2, -4]])).toBeGreaterThan(0);
    });

    it('calls incomplete rows and missing hashes not identical, and refuses bad events', () => {
        const row: Row = [-0.5, '00ff', [5, 6], [-0.4, -1.2]];
        expect(compareRows([], []).identical).toBe(false);
        expect(compareRows([row], [row, row]).identical).toBe(false);
        const withoutHash: Row = [-0.5, '', [5, 6], [-0.4, -1.2]];
        expect(compareRows([withoutHash], [withoutHash]).identical).toBe(false);
        for (const e of [{ logprob: NaN, top: [], hash: '00ff' }, { logprob: NaN, top: [[5, -0.4]], hash: '00ff' },
            { logprob: -0.5, top: [[5, NaN]], hash: '00ff' }, { logprob: -0.5, top: [[5, -0.4]] }])
            expect(() => toRow({ type: 'logprob', ...e } as Parameters<typeof toRow>[0])).toThrow();
    });

    it('names packs as the snapshots do', () => {
        expect(getPackKey('./build-hip-win/strata-qwen4.exe', '../Strata-data/packs/iq3_s/')).toBe('q38-iq3_s');
        expect(getPackKey('./build-hip-win/strata-q38.exe', '../Strata-data/packs/iq3_s/')).toBe('q38-iq3_s');
        expect(getPackKey('strata-ds41', undefined)).toBe('ds41-nopack');
    });
});

describe('report', () => {
    const row: Row = [-0.5, '00ff', [5, 6], [-0.4, -1.2]];
    const makeSetup = (rows = 1): Setup => ({ rows: Array(rows).fill(row), tok_s: 1, cpu_computed: 0,
        reached: countLayers({ gpu: new Set(['0:1']), cpu: new Set() }) });
    const makeResult = (names: string[], rows = 1): ParityResult => ({
        format: 'strata-model-parity', version: 1, prompt: { text: '', ids: [1] }, forced: Array(rows).fill(5),
        meta: { commit: 'abc', date: '', seed: 1, pure_layers: 0.1, noise_rows: 4, pack: 'test', exe: '',
            exe_sha256: '', args: [], env: {} },
        setups: Object.fromEntries(names.map(name => [name, makeSetup(rows)])),
    });

    it('rejects incomplete or incompatible runs and accepts a prefix', () => {
        const old = makeResult(['gpu', 'cpu'], 2);
        expect(report(structuredClone(old), old, true)).toBe(true);
        const prefix = makeResult(['gpu', 'cpu'], 1);
        expect(report(prefix, old, true)).toBe(true);
        prefix.setups.cpu.rows = [];
        expect(report(prefix, old, true)).toBe(false);
        const otherPrompt = structuredClone(old);
        otherPrompt.prompt.ids = [2];
        expect(report(otherPrompt, old)).toBe(false);
        const cpuInGpu = structuredClone(old);
        cpuInGpu.setups.gpu.reached.cpu = 1;
        expect(report(cpuInGpu, old)).toBe(false);
    });

    it.each(['gpu', 'noise', 'pair', 'noise_env'])('tells capacity from unplaced experts in `%s`', name => {
        const result = makeResult(['gpu', name]);
        const target = result.setups[name];
        target.reached.cpu = 1;
        target.placed = { gpu: 1, listed: 2 };
        expect(report(result)).toBe(true);
        expect(printed).toContain(`note: the GPUs hold too few experts, so the \`${name}\` setup used CPU experts`);
        target.placed.gpu = 2;
        expect(report(result)).toBe(false);
        expect(printed).toContain(`FAIL: the \`${name}\` setup used CPU experts`);
    });

    it.each(['new', 'old'])('skips placements over capacity in the %s run but checks `cpu`', limitedRun => {
        const old = makeResult(['gpu', 'mix80', 'cpu']);
        for (const name of ['gpu', 'mix80'])
            old.setups[name].placed = { gpu: 1, listed: 1 };
        old.setups.cpu.placed = { gpu: 0, listed: 0 };
        const fresh = structuredClone(old);
        const limited = limitedRun === 'new' ? fresh : old;
        for (const name of ['gpu', 'mix80']) {
            limited.setups[name].placed!.gpu = 0;
            limited.setups[name].reached.cpu = 1;
            limited.setups[name].rows = [[-0.5, 'different', [5, 6], [-0.4, -1.2]]];
        }
        expect(report(fresh, old, true)).toBe(true);
        expect(printed.join('\n').match(/not comparable/g)).toHaveLength(2);
        fresh.setups.cpu.rows = [[-0.5, 'changed_cpu', [5, 6], [-0.4, -1.2]]];
        expect(report(fresh, old, true)).toBe(false);
    });

    it('allows a missing optional start but not a missing placement', () => {
        const old = makeResult(['gpu', 'cpu', 'noise_env']);
        const fresh = makeResult(['gpu', 'cpu']);
        expect(report(fresh, old, true)).toBe(true);
        expect(printed).toContain('note: noise_env not run (--noise-env)');
        delete fresh.setups.cpu;
        expect(report(fresh, old, true)).toBe(false);
        expect(printed.some(line => line.startsWith('FAIL: setups missing from result:'))).toBe(true);
    });

    it('compares gpu_stream with the snapshot\'s gpu and needs no CPU expert', () => {
        const old = makeResult(['gpu', 'cpu']);
        const fresh = structuredClone(old);
        const stream = fresh.setups.gpu_stream = { ...makeSetup(), placed: { ram: 2, listed: 2 },
            reached: countLayers({ gpu: new Set(), cpu: new Set(['0:1']) }) };
        expect(report(fresh, old, true)).toBe(true);
        expect(printed.some(line => line.includes('identical (its gpu)'))).toBe(true);
        stream.rows = [[-0.5, '0100', [5, 6], [-0.4, -1.2]]];
        expect(report(fresh, old, true)).toBe(false);
        stream.cpu_computed = 3;
        expect(report(fresh, old, true)).toBe(false);
        expect(printed).toContain('FAIL: the `gpu_stream` setup used CPU experts');
        printed.length = 0;
        stream.placed.ram = 1;
        expect(report(fresh, old, true)).toBe(true);
        expect(printed).toContain("note: the RAM's pool holds too few experts, so the `gpu_stream` setup used CPU "
            + 'experts');
        expect(printed.some(line => line.includes('not comparable: the CPU computed 3'))).toBe(true);
        delete fresh.setups.gpu_stream;
        old.setups.gpu_stream = stream;
        expect(report(fresh, old, true)).toBe(true);
        expect(printed).toContain('note: gpu_stream not run (--gpu-stream)');
    });
});

describe('the kept snapshots', () => {
    const packs = { 'q38-iq3_s': [0.9765625, 0.001305169583168942, 0.009468674677738334],
        'ds41-deepseek-v4.1-flash-ist-das-2.00bpw': [0.9453125, 0.031227136440051543, 0.44094117966506124] };

    it.each(Object.entries(packs))('reads the newest of %s and compares as the Python tool did', (pack, expected) => {
        const snapshot = findSnapshot(pack)!;
        expect(snapshot.meta.date.slice(0, 10)).toBe('2026-11-29');
        expect(report(snapshot, snapshot, true)).toBe(true);
        // Expected values from the Python tool's compare_rows(cpu rows, gpu rows) on the same file
        const m = compareRows(snapshot.setups.cpu.rows, snapshot.setups.gpu.rows);
        expect(m.top1).toBe(expected[0]);
        expect(m.klMean).toBeCloseTo(expected[1], 14);
        expect(m.klMax).toBeCloseTo(expected[2], 14);
        const older = findSnapshot(pack, path.join(SNAPSHOTS, pack, `2026-11-29-${snapshot.meta.commit.slice(0, 9)}`
            + '.json.gz'))!;
        expect(older.meta.date.slice(0, 10)).toBe('2026-11-28');
    });
});

describe('setups on a fake engine', () => {
    it.each([[false, 3], [true, 1]])('repeats `gpu` with newly reached experts (GPUs full: %s)', async (full, runs) => {
        const placed: string[][] = [], keys: GenerateOptions['keys'][] = [];
        const engine = makeEngine({
            place: lists => {
                placed.push(lists.gpu!);
                return { gpu: lists.gpu!.length - Number(full), gpuListed: lists.gpu!.length, ram: 0, ramListed: 0 };
            },
            record: () => ({ gpu: placed.at(-1)!, cpu: placed.length < 3 ? [`0:${placed.length}`] : [],
                cpuComputed: 0 }),
            run: options => {
                keys.push(options.keys);
                return { hash: '00ff', decodeMs: 10 };
            },
        });
        await runOnGpus(engine, [1], [5], new Set(['0:0']), { rows: 4, conversations: 2 });
        const expected = Array.from({ length: runs }, (_, i) => Array.from({ length: i + 1 }, (_, x) => `0:${x}`));
        expect(placed).toEqual(expected);
        expect(keys).toHaveLength(2 * runs);
        expect(keys[0]).toEqual({ logprobs: 20, force: '5', force_rows: 4 });
    });

    it('keeps the last copy of `pair` even when it finishes first', async () => {
        let calls = 0;
        const engine = makeEngine({
            place: () => ({ gpu: 1, gpuListed: 1, ram: 0, ramListed: 0 }),
            record: () => ({ gpu: ['0:1'], cpu: [], cpuComputed: 0 }),
            run: () => (calls++ === 0 ? { hash: 'first', decodeMs: 10, delayMs: 20 }
                : { hash: 'second', decodeMs: 20 }),
        });
        const [setup, reached] = await runOnGpus(engine, [1], [5], new Set(['0:1']), { conversations: 2 });
        expect(setup.rows[0][1]).toBe('second');
        expect(setup.tok_s).toBe(50);
        expect(reached).toEqual({ gpu: new Set(['0:1']), cpu: new Set() });
    });

    it.each([[false, 2], [true, 1]])('repeats `gpu_stream` with the experts it reached (RAM full: %s)',
        async (full, runs) => {
            const placed: string[][] = [];
            const engine = makeEngine({
                place: lists => {
                    placed.push(lists.ram!);
                    const listed = lists.ram!.length;
                    return { gpu: 0, gpuListed: 0, ram: listed - Number(full), ramListed: listed };
                },
                record: () => (placed.length === 1 ? { gpu: ['0:0'], cpu: ['1:2'], cpuComputed: 4 }
                    : { gpu: ['0:0'], cpu: [], cpuComputed: 0 }),
                run: () => ({ hash: '00ff', decodeMs: 10 }),
            });
            const setup = await runStreamed(engine, [1], [5], new Set(['0:0']));
            expect(placed).toHaveLength(runs);
            expect(placed.at(-1)).toEqual(full ? ['0:0'] : ['0:0', '1:2']);
            expect(setup.cpu_computed).toBe(full ? 4 : 0);
        });
});

/** Makes an engine whose placements, records and forced requests (one row each) the test describes. */
function makeEngine(how: {
    place(lists: { gpu?: string[]; ram?: string[] }): ExpertPlacement;
    record(): ExpertRecord;
    run(options: GenerateOptions): { hash: string; decodeMs: number; delayMs?: number };
}): ParityEngine {
    return {
        placeExperts: async lists => how.place(lists ?? {}),
        startExpertRecord: async () => {},
        stopExpertRecord: async () => how.record(),
        getMemory: async () => NO_MEMORY,
        changeSettings: async () => NO_MEMORY,
        async *generate(_tokens, options) {
            const { hash, decodeMs, delayMs } = how.run(options);
            await new Promise(resolve => setTimeout(resolve, delayMs ?? 0));
            yield { type: 'logprob', logprob: -0.5, top: [[5, -0.4]], hash };
            const stats: DoneStats = { produced: 1, promptTokens: 1, promptMs: 1, decodeMs, finish: 'length' };
            yield { type: 'done', stats };
        },
    };
}

const NO_MEMORY: MemoryReport = { memories: [], settings: {}, details: {}, conversations: [],
    expertFill: { loaded: true, pending: 0 } };

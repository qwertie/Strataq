import { describe, expect, it } from 'vitest';

import { type EngineStats } from '../src/base/engine-types.ts';
import { type RequestSummary } from '../src/base/monitor-types.ts';
import { describeDecode, describePrefill, sumSpeeds } from '../src/ui/tabs/monitor/speed-figures.ts';

describe('sumSpeeds', () => {
    it('averages what each second of work added', () => {
        const sums = sumSpeeds(makeHistory(0, 3));
        expect(sums.generation.ratio('tokens', 'seconds', false)).toBeCloseTo(15);   // 10 conversations + 5 kept
        expect(sums.prefill.ratio('tokens', 'ms', true, 1000)).toBeCloseTo(2000);
        expect(sums.moved.ratio('experts', 'seconds', false)).toBeCloseTo(30);
        expect(sums.moved.ratio('bytes', 'seconds', false)).toBeCloseTo(3e6);
    });

    it('starts again where the engine did', () => {
        const restarted = [...makeHistory(0, 3, 4), ...makeHistory(0, 2)];
        expect(sumSpeeds(restarted).generation.ratio('tokens', 'seconds', false)).toBeCloseTo(15);
    });
});

describe('describeDecode', () => {
    it('gives rows per step, experts per token, the CPU and PRES, and the guesses kept', () => {
        const lines = describeDecode(sumSpeeds(makeHistory(0, 3)).decode, false, 8).map(([text]) => text);
        expect(lines).toEqual(['2.0 tokens/step', '6 experts/token', '1 on CPU, 25% PRES', '63% MTP acceptance']);
    });
});

describe('describePrefill', () => {
    it('gives the prompt read so far, the reused part and the requests waiting', () => {
        const active = [{ state: 'reading', read: 100, promptTokens: 400, reused: 50 },
            { state: 'waiting' }] as RequestSummary[];
        const lines = describePrefill(active, sumSpeeds(makeHistory(0, 3)).prefill, true).map(([text]) => text);
        expect(lines).toEqual(['100 of 400 read', '50 reused', '50% of time reading', '1 waiting']);
    });
});

/** Gets `count` STATS lines a second apart from second `start`, each second adding 10 decode steps of 2 rows
 *  (8 experts a row alone, 6 shared), 1,000 prompt tokens read in 500 ms, and 30 experts (3 MB) sent. `scale`
 *  multiplies the totals, for an engine that ran longer before. */
function makeHistory(start: number, count: number, scale = 1): EngineStats[] {
    return Array.from({ length: count }, (_, i) => {
        const n = (start + i) * scale;
        return {
            seconds: start + i,
            gpus: [{ id: 'gpu0', to_gpu: 2e6 * n, from_gpu: 1e6 * n, experts: 30 * n }],
            decode: { steps: 10 * n, rows: 20 * n, conversations: 10 * n, routed_rows: 20 * n, routings: 160 * n,
                experts: 120 * n, cpu_experts: 10 * n, guesses: 8 * n, kept: 5 * n, guess_room: 30 * n },
            prefill: { tokens: 1000 * n, ms: 500 * n },
        };
    });
}

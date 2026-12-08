import { describe, expect, it } from 'vitest';

import { compareAnswers, findCpuExpertMicros, formatSummary, type StartResult } from '../scripts/ab/results.ts';
import { findLatestStart, getAnswerPrint } from '../scripts/common/engine-runs.ts';

/** Gets a made-up start of `arm` in `round` with two chats (decode speeds `decode`) and one long prompt. */
function makeStart(arm: string, round: number, decode: [number, number], prompt: number, answer = 'Same.',
    cpuExpertMicros?: number): StartResult {
    const request = (name: string, decodeTps: number, promptTps: number, text = answer) =>
        ({ name, decodeTps, promptTps, promptRead: 100, answer: text });
    return { arm, round, cpuExpertMicros, requests: [request('chat1', decode[0], 50), request('chat2', decode[1], 50),
        request('prompt14336', 9, prompt, `Long ${answer}`)] };
}

describe('the A/B summary', () => {
    it('gives each arm its chats\' decode medians and each long prompt\'s reading median', () => {
        const lines = formatSummary(['A', 'B'], [makeStart('A', 1, [10, 40], 500), makeStart('B', 1, [20, 20], 600),
            makeStart('A', 2, [10, 40], 700)]);
        expect(lines[0]).toBe('arm  decode median  decode geomean  prompt14336 tok/s');
        expect(lines[1].split(/\s+/)).toStrictEqual(['A', '25.00', '20.00', '600.0']);
        expect(lines[2].split(/\s+/)).toStrictEqual(['B', '20.00', '20.00', '600.0']);
    });

    it('summarizes a single round and rounds after the first independently', () => {
        const starts = [makeStart('A', 1, [100, 100], 1000), makeStart('A', 2, [10, 10], 200),
            makeStart('A', 3, [20, 20], 400)];
        const row = (selected: StartResult[]) => formatSummary(['A'], selected)[1].split(/\s+/);
        expect(row(starts.filter(s => s.round === 1))).toEqual(['A', '100.00', '100.00', '1000.0']);
        expect(row(starts.filter(s => s.round > 1))).toEqual(['A', '15.00', '14.14', '300.0']);
    });

    it('shows the CPU\'s time per expert only when a start logged it', () => {
        const lines = formatSummary(['A'], [makeStart('A', 1, [1, 1], 1, 'x', 40),
            makeStart('A', 2, [1, 1], 1, 'x', 50), makeStart('A', 3, [1, 1], 1)]);
        expect(lines[0]).toMatch(/CPU µs\/expert$/);
        expect(lines[1]).toMatch(/ 45$/);
    });
});

describe('the A/B answer comparison', () => {
    it('says when every start answered the same', () => {
        expect(compareAnswers([makeStart('A', 1, [1, 1], 1), makeStart('B', 1, [1, 1], 1)])).toStrictEqual([
            `chat1: the same in every start: ${getAnswerPrint('Same.').hash} "Same."`,
            `chat2: the same in every start: ${getAnswerPrint('Same.').hash} "Same."`,
            `prompt14336: the same in every start: ${getAnswerPrint('Long Same.').hash} "Long Same."`,
        ]);
    });

    it('lists which starts gave which answer when they differ', () => {
        const lines = compareAnswers([makeStart('A', 1, [1, 1], 1, 'One'), makeStart('B', 1, [1, 1], 1, 'Two'),
            makeStart('A', 2, [1, 1], 1, 'One')]);
        expect(lines.slice(0, 3)).toStrictEqual(['chat1: 2 different answers:',
            `    ${getAnswerPrint('One').hash} (A r1, A r2): "One"`,
            `    ${getAnswerPrint('Two').hash} (B r1): "Two"`]);
    });
});

describe('answer prints', () => {
    it('keep the beginning and hash the whole answer', () => {
        const long = 'a'.repeat(200), print = getAnswerPrint(long);
        expect(print.start).toBe('a'.repeat(120));
        expect(print.hash).toMatch(/^[0-9a-f]{12}$/);
        expect(getAnswerPrint(long + 'b').hash).not.toBe(print.hash);
        expect(getAnswerPrint(long + 'b').start).toBe(print.start);
    });
});

describe('an engine log', () => {
    const log = '[strataq] 2026-12-08T01:00:00Z engine started: a.exe --serve\n'
        + 'strata-qwen4: PCIe share: the CPU pool takes 42 us per missed expert (9.0 GB/s of expert bytes)\n'
        + '[strataq] 2026-12-08T02:00:00Z engine started: b.exe --serve\n'
        + 'strata-qwen4: PCIe share: the CPU pool takes 45 us per missed expert (9.0 GB/s of expert bytes)\n'
        + 'strata-qwen4: PCIe share: the CPU pool takes 47 us per missed expert (9.0 GB/s of expert bytes)\n';

    it('gives the latest start\'s lines', () => {
        const latest = findLatestStart(log);
        expect(latest.startsWith('\n[strataq] 2026-12-08T02:00:00Z')).toBe(true);
        expect(findCpuExpertMicros(latest)).toBe(47);
        expect(findLatestStart('no start line')).toBe('no start line');
    });

    it('has no CPU time per expert when the engine did not log one', () => {
        expect(findCpuExpertMicros('[strataq] engine started: x\n')).toBeUndefined();
    });
});

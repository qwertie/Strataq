import { describe, expect, it } from 'vitest';

import { makeCoolDown, needsTrial, readPace, type Pace } from '../scripts/benchmark/pace.ts';

/** Trials of the given speeds, in tokens a second. */
function getTrials(...speeds: number[]): { tokens: number; seconds: number }[] {
    return speeds.map(speed => ({ tokens: speed, seconds: 1 }));
}

/** Counts the trials a measurement of the speeds `speeds` runs at the pace `pace`. */
function countTrials(pace: Pace, ...speeds: number[]): number {
    let n = 0;
    while (needsTrial(getTrials(...speeds.slice(0, n)), pace))
        ++n;
    return n;
}

describe('the pace of a benchmark', () => {
    it('reads the options, and says what is wrong with a faulty one', () => {
        expect(readPace(undefined, undefined)).toStrictEqual({ trials: 3, coolSeconds: 0 });
        expect(readPace('1', ' 90 ')).toStrictEqual({ trials: 1, coolSeconds: 90 });
        expect(() => readPace('0', undefined)).toThrow('--trials takes a whole number from 1 to 3, not "0"');
        expect(() => readPace('4', undefined)).toThrow('--trials takes a whole number');
        expect(() => readPace('two', undefined)).toThrow('not "two"');
        expect(() => readPace(undefined, '-1')).toThrow('--cool-seconds takes a whole number from 0 to 3600');
        expect(() => readPace(undefined, '0.5')).toThrow('--cool-seconds takes a whole number');
    });

    it('runs the trials the pace asks for, the third only when the first two disagree', () => {
        const pace = (trials: number): Pace => ({ trials, coolSeconds: 0 });
        expect(countTrials(pace(1), 100, 100, 100)).toBe(1);
        expect(countTrials(pace(2), 100, 50, 100)).toBe(2);
        expect(countTrials(pace(3), 100, 100, 100)).toBe(2);        // the two agree
        expect(countTrials(pace(3), 100, 99.5, 100)).toBe(2);       // within AGREEMENT
        expect(countTrials(pace(3), 100, 50, 100)).toBe(3);
    });

    it('waits between trials, but not before the first one and not when the wait is zero', async () => {
        const waited: number[] = [];
        const sleep = async (ms: number) => {
            waited.push(ms);
        };
        const coolDown = makeCoolDown({ trials: 1, coolSeconds: 90 }, sleep);
        await coolDown();
        await coolDown();
        await coolDown();
        expect(waited).toStrictEqual([90000, 90000]);
        const none = makeCoolDown({ trials: 1, coolSeconds: 0 }, sleep);
        await none();
        await none();
        expect(waited).toHaveLength(2);
    });
});

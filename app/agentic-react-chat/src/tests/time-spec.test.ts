import { describe, expect, it } from 'vitest';

import { resolveTimeSpec } from '../time-spec.js';

// Friday, December 18, 2026, 15:00 local time
const FRIDAY_3PM = new Date(2026, 11, 18, 15, 0);

describe('resolveTimeSpec', () => {
    it('adds lengths of time', () => {
        expectResolved('1 hour', new Date(2026, 11, 18, 16, 0));
        expectResolved('3 hours', new Date(2026, 11, 18, 18, 0));
        expectResolved('90 min', new Date(2026, 11, 18, 16, 30));
        expectResolved('1 day', new Date(2026, 11, 19, 15, 0));
        expectResolved('2 weeks', new Date(2027, 0, 1, 15, 0));
        expectResolved('1.5 hours', new Date(2026, 11, 18, 16, 30));
        expectResolved('0.5 day', new Date(2026, 11, 19, 3, 0));
    });

    it('finds the next time of day, today or tomorrow', () => {
        expectResolved('5pm', new Date(2026, 11, 18, 17, 0));
        expectResolved('17:30', new Date(2026, 11, 18, 17, 30));
        expectResolved('9am', new Date(2026, 11, 19, 9, 0));
        expectResolved('12am', new Date(2026, 11, 19, 0, 0));
        expectResolved('3pm', new Date(2026, 11, 19, 15, 0));
    });

    it('finds the next weekday at a time of day', () => {
        expectResolved('Sat 9am', new Date(2026, 11, 19, 9, 0));
        expectResolved('Mon 9am', new Date(2026, 11, 21, 9, 0));
        expectResolved('Fri 17:00', new Date(2026, 11, 18, 17, 0));
        expectResolved('friday 2pm', new Date(2026, 11, 25, 14, 0));
    });

    it('rejects what it does not understand', () => {
        for (const spec of ['', 'soon', '9', '25:00', '13pm', 'Sat', 'Satx 9am', '1 fortnight']) {
            expect(resolveTimeSpec(spec, FRIDAY_3PM), spec).toBeUndefined();
        }
    });

    function expectResolved(spec: string, expected: Date) {
        expect(resolveTimeSpec(spec, FRIDAY_3PM)?.toString(), spec).toBe(expected.toString());
    }
});

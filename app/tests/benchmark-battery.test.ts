import { describe, expect, it } from 'vitest';

import { type EngineSetting, type MemoryReport } from '../src/base/engine-types.ts';
import {
    checkTests, getChangeValues, getStandardTests, getStartValues, parseTestList, routeSettings,
} from '../scripts/benchmark/battery.ts';

/** A made-up list of an engine's settings, with live and start-only ones of each kind the checks treat apart. */
const ENGINE: EngineSetting[] = ([
    ['lookahead', 'int', true], ['draft-rule', 'text', true], ['concurrent', 'int', true],
    ['lookup-chain-min', 'int', false], ['wmma-gemm', 'switch', false],
] as const).map(([name, kind, live]) => ({ name, kind, status: 'default', live, doc: '' }));

describe('a battery', () => {
    it('reads the same from the short form and from a file', () => {
        const short = checkTests(parseTestList('1+0, 2 + 6@temperature=0@lookahead=3@draft-rule=exact'), ENGINE,
            false);
        const file = checkTests(JSON.parse('[{ "concurrency": 1, "rows": 1 }, { "concurrency": 2, "rows": 8, '
            + '"set": { "temperature": "0", "lookahead": 3, "draft-rule": "exact" } }]'), ENGINE, false);
        expect(short).toStrictEqual(file);
        expect(short).toStrictEqual([{ concurrency: 1, rows: 1 },
            { concurrency: 2, rows: 8, set: { temperature: 0, lookahead: 3, 'draft-rule': 'exact' } }]);
    });

    it('says what is wrong with a faulty test', () => {
        const check = (battery: unknown) => () => checkTests(battery, ENGINE, false);
        expect(() => parseTestList('1+0,2-6')).toThrow('"2-6" is not a test');
        expect(() => parseTestList('2+6@lookahead')).toThrow('without a name and value: "@lookahead"');
        expect(check([])).toThrow('one or more tests');
        expect(check({ concurrency: 1, rows: 1 })).toThrow('one or more tests');
        expect(check([{ concurrency: 1, rows: 1 }, { concurrency: 2, rows: 1 }])).toThrow(/^Test 2 .*"rows"/);
        expect(check([{ concurrency: 0, rows: 1 }])).toThrow('"concurrency"');
        expect(check([{ concurrency: 1, rows: 1, temperature: 0 }])).toThrow('unknown fields: temperature');
        expect(check(parseTestList('1+0@lookahed=3'))).toThrow('unknown setting "lookahed"');
        expect(check(parseTestList('1+0@concurrent=2'))).toThrow('by its conversations and rows');
        expect(check(parseTestList('1+2@lookahead=x'))).toThrow('lookahead takes a whole number, not "x"');
        expect(check(parseTestList('1+0@temperature='))).toThrow('temperature takes a number');
        expect(check(parseTestList('1+2,1+2'))).toThrow('the battery has 1 + 2 twice');
    });

    it('refuses settings that need an engine start of their own without --restart-between-tests', () => {
        const battery = parseTestList('1+0@lookup-chain-min=4@temperature=0.5@lookahead=0');
        expect(() => checkTests(battery, ENGINE, false)).toThrow('--restart-between-tests');
        const [test] = checkTests(battery, ENGINE, true);
        expect(routeSettings(test.set, ENGINE)).toStrictEqual({ request: { temperature: 0.5 },
            live: { lookahead: 0 }, restart: { 'lookup-chain-min': 4 } });
        expect(() => checkTests(parseTestList('1+0@wmma-gemm=2'), ENGINE, true)).toThrow('1 (on) or 0 (off)');
    });

    it('is by default the standard one with the profile\'s own test', () => {
        const report = (settings: MemoryReport['settings']) => ({ memories: [], settings, details: {},
            conversations: [] });
        const standard = getStandardTests(report({ concurrent: 2, rows: 8, drafter: 2 }), 0.7);
        expect(standard).toHaveLength(10);
        expect(standard.slice(0, 4).map(t => [t.concurrency, t.rows])).toStrictEqual([[1, 1], [2, 2], [3, 3], [4, 4]]);
        expect(standard.filter(t => t.set)).toStrictEqual([{ concurrency: 2, rows: 8, set: { temperature: 0 } }]);
        expect(getStandardTests(report({ concurrent: 6, rows: 8, drafter: 2 }), 0).slice(-2))
            .toStrictEqual([{ concurrency: 4, rows: 8 }, { concurrency: 6, rows: 8 }]);
        expect(getStandardTests(report({ concurrent: 6, rows: 8, drafter: 0 }), 0)[4])
            .toStrictEqual({ concurrency: 6, rows: 6 });
    });

    it('keeps an explicit battery in the caller\'s order', () => {
        expect(checkTests(parseTestList('2+6,1+0,2+0'), ENGINE, false).map(t => [t.concurrency, t.rows]))
            .toStrictEqual([[2, 8], [1, 1], [2, 2]]);
    });

    it('restores word choices and translates canonical names to the live protocol', () => {
        const start: MemoryReport = { memories: [], conversations: [],
            settings: { copy_back: 2, drafter: 1, context: 8192, 'memory_mib.gpu0': 4096 },
            details: { draft_rule: 'typical' } };
        expect(getStartValues(start, ['copy-back', 'drafter', 'conversation-tokens', 'gpu-mib', 'draft-rule']))
            .toStrictEqual({ copy_back: 'auto', drafter: 'on', context: 8192,
                'memory_mib.gpu0': 4096, draft_rule: 'typical' });
        expect(getChangeValues({ 'conversation-tokens': 4096, 'ram-mib': 1024, 'draft-rule': 'exact' }))
            .toStrictEqual({ context: 4096, 'memory_mib.ram': 1024, draft_rule: 'exact' });
        expect(() => getStartValues(start, ['lookahead'])).toThrow('--restart-between-tests');
    });
});

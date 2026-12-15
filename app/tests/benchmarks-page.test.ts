import { SortDirection } from 'datatable-tree';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';

import { findFile } from '../src/server/http.ts';
import { BENCHMARK_FORMAT, BENCHMARK_VERSION, getHighlightKey, type BenchmarkEntry } from '../src/base/benchmarks.ts';
import {
    COLUMNS, DEFAULT_VIEW, formatFigure, formatView, getBarPercent, getColumnMaxima, getGroupRowKeys, getSortValue,
    getShownRows, getTestRows, groupRows, loadBenchmarks, parseNewRuns, parseView, type BenchRow, type View,
} from '../src/ui/benchmarks/benchmark-table.ts';

/** Makes an obviously fake entry with one test, 2 + 2: a "Test GPU" and made-up figures, for checking the page's
 *  formatting only. */
function makeEntry(over: { quant?: string; gpu?: string; date?: string; gen?: number; temperature?: number;
    ram?: number } = {}): BenchmarkEntry {
    const date = over.date ?? '2026-12-05T10:00:00Z';
    return {
        model: 'Test-Model', quant: over.quant ?? 'Q-TEST',
        modelSpec: '20000 MiB (2000 MiB dense), 8 experts per token, 128 experts per layer', commit: 'abcd1234',
        hardware: { os: 'Windows', arch: 'x64', cpu: 'Test CPU', ramTotalGiB: 64, ramAlloc: 21.4,
            gpus: [{ name: over.gpu ?? 'Test GPU', vramGiB: 16, alloc: 14.4 }] },
        settings: { standard: true, sampling: { temperature: over.temperature ?? 0.7 }, prompts: 'sp',
            longPromptTokens: 14336, args: ['--kv', 'int8'] },
        engineReported: { drafter: 'auto', draftRule: 'typical' },
        loads: [{ date, engine: 'test-engine', transfer: { ssd: 0.5, pcie: 12.1, ram: over.ram ?? 48, vram: [730] },
            prompt: [{ tokens: 7000, seconds: 10, drafter: true }, { tokens: 7000, seconds: 7, drafter: false }] }],
        tests: [{ concurrency: 2, rows: 4, runs: [{ date, vramPct: 15, experts: [12.3],
            trials: [{ tokens: (over.gen ?? 100) * 10, seconds: 10, drafted: 100, kept: 81 }] }] }],
    };
}

/** Gets the row of an entry's first test. */
function getRow(entry: BenchmarkEntry, key = 'k'): BenchRow {
    return getTestRows(entry, key)[0];
}

describe('benchmarks page rows', () => {
    it('formats the cells of an entry', () => {
        const c = getRow(makeEntry(), 'k').cells;
        expect(c.model).toEqual({ above: 'Test-Model', text: 'Q-TEST', value: 20000,
            tip: '20000 MiB (2000 MiB dense), 8 experts per token, 128 experts per layer' });
        expect(getRow({ ...makeEntry(), bitsPerWeight: 4.8476 }).cells.model.tip).toBe('4.85 bits per weight\n'
            + '20000 MiB (2000 MiB dense), 8 experts per token, 128 experts per layer');
        expect(c.memory.text).toBe('21.4+14.4');
        expect(c.memory.tip).toBe('Total: 64+16 GiB\n'
            + 'Experts in VRAM when generation measurement started: 12.3 GiB');
        expect(c.memory.value).toBeCloseTo(35.8);
        expect(c.transfer.text).toBe('0.5*, 12.1, 48, 730');
        expect(c.pivr.text).toBe('15%*');
        expect(c.gen.text).toMatch(/^100 \(\d+(\.\d)?\)$/);
        expect(c.pp.text).toMatch(/^700 \(\d+(\.\d)?\)$/);
        expect(c.concurrency.text).toBe('2 + 2 (sp, 81%)');
        expect(c.os).toEqual({ text: 'Win x64', sub: 'Test CPU', tip: 'Test CPU' });
        expect(c.gpu.text).toBe('Test GPU');
        expect(c.date).toEqual({ text: '2026-12-05: abcd1234', tip: '1 run, 1 trial' });
        expect(c.concurrency.value).toBe(4);
        expect(c.settings.text).toBe('T=.7-t, standard, no expert profile, --kv int8');
        expect(getRow(makeEntry({ temperature: 0 }), 'k').cells.settings.text).toMatch(/^T=0, /);
    });

    it('shows the memory of the test\'s latest run when it differs from the entry\'s', () => {
        const entry = makeEntry();
        entry.tests[0].runs.push({ ...entry.tests[0].runs[0], ramAlloc: 21.4, gpuAlloc: [14.9] });
        expect(getRow(entry).cells.memory.text).toBe('21.4+14.9');
    });

    it('marks and hides a hobbled run, and shows the warnings of its engine starts', () => {
        const entry = makeEntry();
        entry.tests[0].runs.push({ ...entry.tests[0].runs[0], ramAlloc: 21.4, gpuAlloc: [4] });
        entry.loads[0].warnings = ['4 + 4: got 3 conversations'];
        const row = getRow(entry);
        expect(row.hobbles).toEqual(['Test GPU got 4.0 of 16.0 GiB']);
        expect(row.cells.memory.text).toBe('⚠ 21.4+4.0');
        expect(row.cells.memory.tip).toMatch(/^Hobbled: Test GPU got 4.0 of 16.0 GiB\nTotal: /);
        expect(row.cells.settings.text).toMatch(/, ⚠ 4 \+ 4: got 3 conversations$/);
        const fine = getRow(makeEntry(), 'fine');
        expect(getShownRows([row, fine], false)).toEqual([fine]);
        expect(getShownRows([row, fine], true)).toEqual([row, fine]);
    });

    it('shortens the usual CPU and GPU names', () => {
        const entry = makeEntry();
        entry.hardware.cpu = 'AMD RYZEN AI MAX+ 395 w/ Radeon 8060S';
        entry.hardware.gpus = ['AMD Radeon(TM) 8060S Graphics', 'NVIDIA GeForce RTX 3080', 'AMD Radeon Graphics']
            .map(name => ({ name, vramGiB: 24, alloc: 1 }));
        const c = getRow(entry, 'k').cells;
        expect(c.os.sub).toBe('Ryzen AI MAX+ 395');
        expect(c.gpu.text).toBe('Radeon 8060S + RTX 3080 + Radeon Graphics');
        entry.hardware.cpu = 'AMD Ryzen 9 7950X 16-Core Processor';
        expect(getRow(entry, 'k').cells.os.sub).toBe('Ryzen 9 7950X');
        entry.hardware.cpu = 'AMD Ryzen 5 5600G with Radeon Graphics';
        expect(getRow(entry, 'k').cells.os.sub).toBe('Ryzen 5 5600G');
    });

    it('makes a row of each test, with its temperature and its drafter state\'s prompt speed', () => {
        const entry = makeEntry();
        entry.hardware.gpus[0].sharedGiB = 43.64727783203125;
        entry.tests.push({ concurrency: 1, rows: 1, set: { temperature: 0 },
            runs: [{ date: entry.loads[0].date, vramPct: 20, trials: [{ tokens: 500, seconds: 10 }] }] });
        const [drafting, plain] = getTestRows(entry, 'k');
        expect(plain.key).toBe('k/1');
        expect(plain.groups?.test).toBe('1 + 0, temperature=0');
        expect(plain.cells.concurrency.text).toBe('1 + 0 (sp)');
        expect(plain.cells.pp.text).toMatch(/^1000 /);
        expect(drafting.cells.pp.text).toMatch(/^700 /);
        expect(plain.cells.settings.text).toMatch(/^T=0, standard, /);
        entry.tests[0].set = { 'draft-rule': 'exact', lookahead: 3 };
        expect(getTestRows(entry, 'k')[0].cells.settings.text).toMatch(/^T=.7-e, draft-rule=exact, lookahead=3, /);
        expect(plain.cells.memory.tip).toBe('Total: 64+16 (+43.6 shared) GiB');
    });

    it('leaves the usual engine arguments out of the settings', () => {
        const entry = makeEntry();
        entry.settings.args = ['--expert-profile expert-profile.bin', '--vram-reserve-mib 300', '--resident-experts',
            '--draft-rule typical', '--drafter auto', '--expert-skip-hack 0', '--prefill 16384'];
        expect(getRow(entry, 'k').cells.settings.text)
            .toBe('T=.7-t, standard, --vram-reserve-mib 300 --prefill 16384');
        entry.model = 'DeepSeek V4.1';
        entry.settings.args = ['--expert-profile mine.bin'];
        expect(getRow(entry, 'k').cells.settings.text)
            .toBe('T=.7-t, standard, --expert-profile mine.bin');
    });

    it('marks unknown speeds and figures', () => {
        const entry = makeEntry();
        entry.loads[0].transfer = { pcie: 3 };
        const c = getRow(entry, 'k').cells;
        expect(c.transfer.text).toBe('?, 3*, ?, ?');
        expect(c.transfer.value).toBeUndefined();
        expect(c.gen.text).toBe('100');
        expect(formatFigure(undefined)).toBe('?');
        expect(formatFigure(0.123)).toBe('0.12');
        expect(formatFigure(12.06)).toBe('12.1');
        expect(formatFigure(729.6)).toBe('730');
    });

    it('groups rows into a tree with aggregates', () => {
        const rows = [
            makeEntry({ quant: 'A', date: '2026-11-02T00:00:00Z', gen: 50, ram: 40 }),
            makeEntry({ quant: 'B', date: '2026-11-03T00:00:00Z', gen: 80, ram: 60 }),
            makeEntry({ quant: 'A', date: '2026-12-01T00:00:00Z', gen: 120, ram: 30 }),
        ].map((e, i) => getRow(e, `f#${i}`));
        const tree = groupRows(rows, ['month', 'quant']);
        expect(tree.map(g => g.cells.model.text)).toEqual(['2026-11', '2026-12']);
        const november = tree[0];
        expect(november.cells.model.sub).toBe('2 results');
        expect(november.cells.gen.value).toBe(80);
        expect(november.cells.transfer.value).toBe(50);
        expect(november.cells.gpu.text).toBe('Test GPU');
        expect(november.cells.date.text).toBe('');
        expect(november.children!.map(g => g.cells.model.text)).toEqual(['A', 'B']);
        expect(november.children![0].children).toEqual([rows[0]]);
        expect(getGroupRowKeys(tree)).toEqual(['/month=2026-11', '/month=2026-11/quant=A', '/month=2026-11/quant=B',
            '/month=2026-12', '/month=2026-12/quant=A']);
        expect(groupRows(rows, [])).toBe(rows);
    });

    it('sizes bars and sorts by the figures', () => {
        const rows = [makeEntry({ gen: 50 }), makeEntry({ gen: 200 })].map((e, i) => getRow(e, `f#${i}`));
        const maxima = getColumnMaxima(rows);
        expect(maxima.gen).toBe(200);
        expect(getBarPercent(rows[0].cells.gen, maxima.gen)).toBe(25);
        expect(getBarPercent(rows[0].cells.gpu, maxima.gpu)).toBeUndefined();
        const gen = COLUMNS.find(c => c.name === 'gen')!, gpu = COLUMNS.find(c => c.name === 'gpu')!;
        expect(getSortValue(rows[1], gen)).toBe(200);
        expect(getSortValue(rows[1], gpu)).toBe('Test GPU');
        expect(getSortValue({ ...rows[1], cells: { ...rows[1].cells, gen: { text: '?' } } }, gen)).toBe(-Infinity);
        // The model column sorts by the model's size, without a bar; groups keep their order
        const model = COLUMNS[0];
        expect(getSortValue(rows[1], model)).toBe(20000);
        expect(getBarPercent(rows[1].cells.model, maxima.model)).toBeUndefined();
        expect(getSortValue(groupRows(rows, ['gpu'])[0], model)).toBe(-Infinity);
    });
});

describe('benchmarks page loading and views', () => {
    it('skips files it cannot use, with a note', async () => {
        const files: Record<string, unknown> = {
            'index.json': { files: ['2026-12/good.json', '2026-12/old.json', '2026-12/missing.json'] },
            '2026-12/good.json': { format: BENCHMARK_FORMAT, version: BENCHMARK_VERSION, entries: [makeEntry()] },
            '2026-12/old.json': { format: BENCHMARK_FORMAT, version: BENCHMARK_VERSION - 1, entries: [] },
        };
        const loaded = await loadBenchmarks(async path => {
            if (!(path in files))
                throw new Error('not found');
            return files[path];
        });
        expect(loaded.rows.map(r => r.key)).toEqual(['2026-12/good.json#0/0']);
        expect(loaded.notes).toHaveLength(2);
        expect(loaded.notes[1]).toContain('missing.json');
        await expect(loadBenchmarks(async () => ({}))).rejects.toThrow();
    });

    it('round-trips views through the URL text', () => {
        const view: View = { groupBy: ['month', 'quant'], sort: ['pp', SortDirection.Ascending] };
        expect(formatView(view)).toBe('group=month,quant&sort=pp-asc');
        expect(parseView('#group=month,quant&sort=pp-asc')).toEqual(view);
        expect(parseView('group=gpu,bogus,gpu&sort=nope-desc')).toEqual({ groupBy: ['gpu'], sort: DEFAULT_VIEW.sort });
        expect(parseView('')).toBeUndefined();
    });
});

describe('serving the results', () => {
    it('finds files only inside the results folder', () => {
        const parent = mkdtempSync(path.join(os.tmpdir(), 'bench-serve-'));
        try {
            const folder = path.join(parent, 'benchmarks');
            mkdirSync(folder);
            writeFileSync(path.join(folder, 'index.json'), '{}');
            writeFileSync(path.join(parent, 'secret.txt'), 'x');
            expect(findFile(folder, 'index.json')).toBe(path.join(folder, 'index.json'));
            expect(findFile(folder, '/index.json')).toBe(path.join(folder, 'index.json'));
            expect(findFile(folder, '../secret.txt')).toBeUndefined();
            expect(findFile(folder, '%2E%2E%2Fsecret.txt')).toBeUndefined();
            expect(findFile(folder, '')).toBeUndefined();
            expect(findFile(folder, 'missing.json')).toBeUndefined();
        } finally {
            rmSync(parent, { recursive: true, force: true });
        }
    });
});

describe('parseNewRuns', () => {
    it('reads the highlight keys of the runs the benchmark script just added', () => {
        const key = getHighlightKey('2026-12-06T04:40:52.917Z');
        expect(key).toBe('20261206044052917');
        expect(parseNewRuns(`#new=${key},1&group=month`)).toEqual(new Set([key, '1']));
        expect(parseNewRuns('#group=month').size).toBe(0);
    });
});

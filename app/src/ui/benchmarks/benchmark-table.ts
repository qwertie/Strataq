/**
 *  The benchmarks page's table without its React parts: loading the results, the columns with the text and figure
 *  of each cell, grouping rows into a tree, and the reader's choice of grouping and sorting.
 */

import { SortDirection } from 'datatable-tree';

import {
    BENCHMARK_FORMAT, BENCHMARK_VERSION, findHobbles, formatSet, formatTest, getHighlightKey, getRunAllocs,
    getTemperature,
    HACKS_OFF, isSlow, median, parseModelSpec, summarize, type BenchmarkEntry, type BenchmarkFile, type BenchmarkIndex,
    type BenchmarkSummary, type BenchmarkTest, type SLOW_LIMITS,
} from '../../base/benchmarks.ts';
import { NEW_MODEL_CONFIG, splitArgs } from '../../base/model-configs.ts';

/** What a row of one test is made of: its entry, the test, the test's figures and what hobbled its latest run
 *  (findHobbles). */
export interface TestFacts {
    entry: BenchmarkEntry;
    test: BenchmarkTest;
    summary: BenchmarkSummary;
    hobbles: string[];
}

/** Describes a column of the table. `aggregate` is set on columns of numbers, which sort by their cells' `value`
 *  and draw it as a bar: it tells whether a group row shows the best (largest) figure of its tests or their median.
 *  Other columns sort by their cells' text, unless `sortByValue` is set. */
export interface ColumnInfo<Name extends string = string> {
    name: Name;
    heading: string;
    /** Starting width in pixels; the reader can drag it. */
    width: number;
    /** Explains the heading in a tooltip. */
    tip?: string;
    aggregate?: 'best' | 'median';
    /** Sorts by the cells' `value`, without a bar. Group rows have none, so they keep their order. */
    sortByValue?: boolean;
    /** Makes the column's cell in the row of a test. */
    getCell(facts: TestFacts): Cell;
}

const COLUMN_LIST = [
    { name: 'model', heading: 'Model, Quant', width: 200, sortByValue: true,
        tip: 'Sorting uses the size of the model\'s weights.',
        getCell: ({ entry: e }) => ({ above: e.model, text: e.quant, value: parseModelSpec(e.modelSpec)?.totalMiB,
            tip: [e.bitsPerWeight && `${e.bitsPerWeight.toFixed(2)} bits per weight`, e.modelSpec].filter(Boolean)
                .join('\n') }) },
    { name: 'memory', heading: 'RAM+VRAM', width: 100, aggregate: 'median',
        tip: 'Memory given to Strataq in GiB: RAM + each GPU. Bars and sorting use the total. Hover over a figure to '
            + 'see the total memory and the experts in each GPU.',
        getCell: getMemoryCell },
    { name: 'transfer', heading: 'Transfer speeds (GB/s)', width: 160, aggregate: 'median',
        tip: 'SSD, PCIe, RAM, VRAM. Bars and sorting use the RAM speed.',
        getCell: ({ summary: { transfer: t } }) => ({
            text: [formatSpeed('ssd', t.ssd), formatSpeed('pcie', t.pcie), formatSpeed('ram', t.ram),
                t.vram?.length ? t.vram.map(v => formatSpeed('vram', v)).join('/') : '?'].join(', '),
            value: getFinite(t.ram),
        }) },
    { name: 'pivr', heading: 'PIVR', width: 60, aggregate: 'median',
        getCell: ({ summary: s }) => ({ text: `${formatPercent(s.vramPct)}${isSlow('vramPct', s.vramPct) ? '*' : ''}`,
            value: getFinite(s.vramPct) }) },
    { name: 'gen', heading: 'Gen tok/s', width: 100, aggregate: 'best',
        getCell: ({ summary: s }) => ({ text: formatWithBound(s.genTps, s.genBound), value: getFinite(s.genTps) }) },
    { name: 'pp', heading: 'PP tok/s', width: 100, aggregate: 'best',
        getCell: ({ summary: s }) => ({ text: formatWithBound(s.ppTps, s.ppBound), value: getFinite(s.ppTps) }) },
    { name: 'concurrency', heading: 'Concurrency+MTP', width: 140, aggregate: 'median',
        tip: 'Bars and sorting use the rows: conversations and draft tokens together.',
        getCell: ({ entry, test, summary: s }) => ({
            text: `${test.concurrency} + ${test.rows - test.concurrency} (${[entry.settings.prompts,
                ...s.acceptance === undefined ? [] : [`${Math.round(100 * s.acceptance)}%`]].join(', ')})`,
            value: test.rows,
        }) },
    { name: 'os', heading: 'OS, CPU', width: 150,
        getCell: ({ entry: { hardware: hw } }) => ({ text: getOsName(hw), sub: shortenHardwareName(hw.cpu),
            tip: hw.cpu }) },
    { name: 'gpu', heading: 'GPU', width: 140,
        getCell: ({ entry: { hardware: hw } }) => ({ text: getGpuNames(hw), tip: hw.gpus.map(g => g.name)
            .join(' + ') }) },
    { name: 'date', heading: 'Date and git hash', width: 150,
        getCell: ({ entry, test, summary: s }) => ({ text: `${s.date.slice(0, 10)}: ${entry.commit}`,
            tip: `${countOf(test.runs.length, 'run')}, ${countOf(s.trials, 'trial')}` }) },
    { name: 'answers', heading: 'Answers', width: 170,
        tip: 'The first 4 hex digits of a hash of the greedy answer to each standard prompt. Rows with the same digits '
            + 'answered the same, so a change of code or settings that changes them changed the output. Hover over the '
            + 'digits to see the start of each answer.',
        getCell: ({ summary: { answers } }) => ({ text: answers?.map(a => a.hash.slice(0, 4)).join(' ') ?? '',
            tip: answers?.map((a, i) => `${i + 1}. ${a.hash}: ${a.start}`).join('\n') }) },
    { name: 'settings', heading: 'Settings & Notes', width: 420,
        getCell: facts => {
            const text = getSettingsText(facts.entry, facts.test);
            return { text, tip: text };
        } },
] as const satisfies readonly ColumnInfo[];

/** Names a column of the table. */
export type ColumnName = typeof COLUMN_LIST[number]['name'];

/** The table's columns, in order. The first one holds the tree of groups. */
export const COLUMNS: readonly ColumnInfo<ColumnName>[] = COLUMN_LIST;

/** The properties the reader can group rows by, with their labels. */
export const GROUP_KEYS = {
    model: 'Model', month: 'Month', quant: 'Quant', gpu: 'GPU', os: 'OS', test: 'Test',
} as const;
export type GroupKey = keyof typeof GROUP_KEYS;

/** What one cell shows. `value` is the number behind a figure, which sizes the bar behind it and sorts the
 *  column; it is absent in columns of text and when the figure is unknown. */
export interface Cell {
    /** A smaller line above the text. */
    above?: string;
    text: string;
    /** A second, smaller line under the text. */
    sub?: string;
    tip?: string;
    value?: number;
}

/** One row of the table: a test of a benchmark entry, or a group of such rows with its summary. */
export interface BenchRow {
    /** Identifies the row among all rows, also across regroupings that keep it. */
    key: string;
    cells: Record<ColumnName, Cell>;
    /** A test's values of the properties rows can be grouped by (absent on group rows). */
    groups?: Record<GroupKey, string>;
    /** The rows of a group (absent on test rows). */
    children?: BenchRow[];
    /** The highlight keys of a test's runs (getHighlightKey; absent on group rows). */
    runKeys?: string[];
    /** What hobbled a test's latest run (findHobbles; absent on group rows). */
    hobbles?: string[];
}

/** The rows the page shows, and what went wrong with files it skipped. */
export interface LoadedBenchmarks {
    rows: BenchRow[];
    notes: string[];
}

/** How the reader arranges the table; kept in the URL's fragment and in localStorage. */
export interface View {
    /** The grouping properties, outermost first; empty for no groups. */
    groupBy: GroupKey[];
    sort: [ColumnName, SortDirection];
}

export const DEFAULT_VIEW: View = { groupBy: [], sort: ['gen', SortDirection.Descending] };

/**
 *  Reads `index.json` and each results file it lists through `getJson`, which takes a path relative to the
 *  `benchmarks` folder, and makes a row of each test of each entry. A file that cannot be read, or has another
 *  format or version, is skipped with a note. Throws if the index cannot be read.
 */
export async function loadBenchmarks(getJson: (path: string) => Promise<unknown>): Promise<LoadedBenchmarks> {
    const index = await getJson('index.json') as Partial<BenchmarkIndex> | null;
    if (!Array.isArray(index?.files))
        throw new Error('index.json does not list any results files.');
    const notes: string[] = [];
    const files = await Promise.all(index.files.map(path => readRows(path, getJson).catch((e: Error) => {
        notes.push(`${path} was skipped: ${e.message}`);
        return [];
    })));
    return { rows: files.flat(), notes };
}

/** Converts each test of a benchmark entry into a row; `key` must be unique among the page's entries. */
export function getTestRows(entry: BenchmarkEntry, key: string): BenchRow[] {
    return entry.tests.map((test, i) => {
        const hw = entry.hardware;
        const facts = { entry, test, summary: summarize(entry, test),
            hobbles: findHobbles(hw, test.runs.at(-1), parseModelSpec(entry.modelSpec)) };
        return {
            key: `${key}/${i}`,
            runKeys: test.runs.map(r => getHighlightKey(r.date)),
            hobbles: facts.hobbles,
            groups: { model: entry.model, month: facts.summary.date.slice(0, 7), quant: entry.quant,
                gpu: getGpuNames(hw), os: getOsName(hw), test: formatTest(test) },
            cells: Object.fromEntries(COLUMNS.map(c => [c.name, c.getCell(facts)])) as Record<ColumnName, Cell>,
        };
    });
}

/**
 *  Arranges test rows into a tree of groups by the properties `groupBy`, outermost first. A group row shows its
 *  label and count in the first column, an aggregate of its tests' figures in the columns of numbers (see
 *  `ColumnInfo.aggregate`), and in the other columns the text its tests share, if they all share one.
 */
export function groupRows(rows: BenchRow[], groupBy: readonly GroupKey[], parentKey = ''): BenchRow[] {
    const [by, ...rest] = groupBy;
    if (!by)
        return rows;
    const groups = new Map<string, BenchRow[]>();
    for (const row of rows) {
        const label = row.groups?.[by] ?? '';
        groups.set(label, [...groups.get(label) ?? [], row]);
    }
    return [...groups].map(([label, members]) => {
        const key = `${parentKey}/${by}=${label}`;
        return { key, cells: getGroupCells(label, members), children: groupRows(members, rest, key) };
    });
}

/** Gets the test rows that were not hobbled (BenchRow.hobbles), or all of them with `showHobbled`. */
export function getShownRows(rows: readonly BenchRow[], showHobbled: boolean): BenchRow[] {
    return rows.filter(r => showHobbled || !r.hobbles?.length);
}

/** Gets the keys of the group rows in a tree, e.g. to show every group expanded. */
export function getGroupRowKeys(rows: readonly BenchRow[]): string[] {
    return rows.flatMap(r => r.children ? [r.key, ...getGroupRowKeys(r.children)] : []);
}

/** Gets the largest figure of each column of numbers among test rows: the figure a full-width bar stands for.
 *  Group rows' figures never exceed it, as they are their tests' best figures or medians. */
export function getColumnMaxima(rows: readonly BenchRow[]): Partial<Record<ColumnName, number>> {
    return Object.fromEntries(COLUMNS.filter(c => c.aggregate).map(c =>
        [c.name, Math.max(0, ...rows.map(r => r.cells[c.name].value ?? 0))]));
}

/** Gets the length of the bar behind a cell, in percent of the cell's width; undefined for no bar. */
export function getBarPercent(cell: Cell, max: number | undefined): number | undefined {
    return cell.value !== undefined && max ? Math.min(100, Math.max(0, 100 * cell.value / max)) : undefined;
}

/** Gets what a row sorts by in a column: the figure in columns that sort by it (isSortedByValue; unknown ones sort
 *  as the smallest), else the text. */
export function getSortValue(row: BenchRow, column: ColumnInfo<ColumnName>): number | string {
    const cell = row.cells[column.name];
    return isSortedByValue(column) ? cell.value ?? -Infinity : cell.text;
}

/** Tells whether a column sorts by its cells' `value` rather than their text. */
export function isSortedByValue(column: ColumnInfo<ColumnName>): boolean {
    return column.aggregate !== undefined || column.sortByValue === true;
}

/** Converts a View into the text of the page's URL fragment, e.g. `group=month,quant&sort=gen-desc`. */
export function formatView(view: View): string {
    const [column, direction] = view.sort;
    return `group=${view.groupBy.join(',')}&sort=${column}-${direction === SortDirection.Ascending ? 'asc' : 'desc'}`;
}

/** Gets the highlight keys that the URL fragment's `new=<key>,<key>` lists: those of the runs the benchmark script
 *  has just added. */
export function parseNewRuns(text: string): Set<string> {
    return new Set((new URLSearchParams(text.replace(/^#/, '')).get('new') ?? '').split(',').filter(Boolean));
}

/** Converts the text formatView makes back into a View, ignoring unknown names; undefined if the text names
 *  neither a grouping nor a sort. */
export function parseView(text: string): View | undefined {
    const params = new URLSearchParams(text.replace(/^#/, ''));
    const group = params.get('group'), sort = params.get('sort')?.match(/^(\w+)-(asc|desc)$/);
    if (group === null && !sort)
        return undefined;
    const column = COLUMNS.find(c => c.name === sort?.[1])?.name;
    return {
        groupBy: [...new Set((group ?? '').split(',').filter(isGroupKey))],
        sort: column ? [column, sort?.[2] === 'asc' ? SortDirection.Ascending : SortDirection.Descending]
            : DEFAULT_VIEW.sort,
    };
}

/** Formats a figure with about three significant digits and no trailing zeros: 0.25, 1.1, 12.1, 48, 730; "?" if
 *  it is unknown. `decimals` overrides the number of decimals. */
export function formatFigure(value: number | undefined, decimals?: number): string {
    if (value === undefined || !Number.isFinite(value))
        return '?';
    return String(Number(value.toFixed(decimals ?? (value >= 100 ? 0 : value >= 1 ? 1 : 2))));
}

function formatPercent(value: number | undefined): string {
    return `${formatFigure(value, 0)}%`;
}

const OS_NAMES: Record<string, string> = { Windows: 'Win', Linux: 'Lin', macOS: 'Mac' };
const ARCH_NAMES: Record<string, string> = { arm64: 'ARM' };
/** The engine arguments the Settings column leaves out, written as the benchmark script records them
 *  (`--flag value`): the standard settings' own, the expert profile that comes with the pack, and --resident-experts,
 *  which strata-qwen4 accepts but ignores. */
const USUAL_ARGS: ReadonlySet<string> = new Set(splitArgs([...NEW_MODEL_CONFIG.args, ...HACKS_OFF, '--expert-profile',
    'expert-profile.bin', '--resident-experts']).map(([flag, values]) => [flag, ...values].join(' ')));

/** Reads one results file into rows, throwing if it is not a results file of the version this page reads. */
async function readRows(path: string, getJson: (path: string) => Promise<unknown>): Promise<BenchRow[]> {
    const file = await getJson(path) as Partial<BenchmarkFile> | null;
    if (file?.format !== BENCHMARK_FORMAT || file.version !== BENCHMARK_VERSION || !Array.isArray(file.entries))
        throw new Error(`it is not a version ${BENCHMARK_VERSION} results file.`);
    return file.entries.flatMap((entry, i) => getTestRows(entry, `${path}#${i}`));
}

function getGroupCells(label: string, rows: readonly BenchRow[]): Record<ColumnName, Cell> {
    const [tree, ...others] = COLUMNS;
    return Object.fromEntries([
        [tree.name, { text: label || '(unknown)', sub: countOf(rows.length, 'result') }],
        ...others.map(c => [c.name, c.aggregate ? getAggregateCell(c, rows) : getSharedCell(c.name, rows)]),
    ]) as Record<ColumnName, Cell>;
}

/** Summarizes the figures of a column of numbers (unknown ones left out) as `column.aggregate` says. */
function getAggregateCell(column: ColumnInfo<ColumnName>, rows: readonly BenchRow[]): Cell {
    const values = rows.map(r => r.cells[column.name].value).filter(v => v !== undefined);
    const value = !values.length ? undefined : column.aggregate === 'best' ? Math.max(...values) : median(values);
    return {
        text: column.name === 'pivr' ? formatPercent(value) : formatFigure(value),
        value,
        tip: `${column.aggregate === 'best' ? 'Best' : 'Median'} of the group's ${countOf(values.length, 'figure')}`,
    };
}

/** Gets the cell that all of `rows` have in a column of text, or an empty one if they differ. */
function getSharedCell(name: ColumnName, rows: readonly BenchRow[]): Cell {
    const first = rows[0].cells[name];
    return rows.every(r => r.cells[name].text === first.text && r.cells[name].sub === first.sub
        && r.cells[name].above === first.above) ? first
        : { text: '' };
}

/** Formats a speed in GB/s, with `*` after it if it is under its limit in SLOW_LIMITS. */
function formatSpeed(kind: keyof typeof SLOW_LIMITS, value: number | undefined): string {
    return `${formatFigure(value)}${isSlow(kind, value) ? '*' : ''}`;
}

/** Formats a measured speed with, in parentheses, the speed the memory speeds allow, when that is known. */
function formatWithBound(speed: number, bound: number | undefined): string {
    return bound === undefined ? formatFigure(speed) : `${formatFigure(speed)} (${formatFigure(bound)})`;
}

/** Gets the cell of the memory the engine was given and the experts in each GPU when the test's latest run started
 *  measuring, with the memories' sizes; marked with ⚠ when that run was hobbled. */
function getMemoryCell({ entry: { hardware: hw }, test, hobbles }: TestFacts): Cell {
    const run = test.runs.at(-1), memory = getRunAllocs(hw, run), experts = run?.experts;
    const formatSize = (size: number) => formatFigure(size, 1);
    const sizes = [formatSize(hw.ramTotalGiB), ...hw.gpus.map(g => g.sharedGiB
        ? `${formatSize(g.vramGiB)} (+${formatSize(g.sharedGiB)} shared)` : formatSize(g.vramGiB))];
    return {
        text: `${hobbles.length ? '⚠ ' : ''}${memory.map(size => size.toFixed(1)).join('+')}`,
        value: memory.reduce((a, b) => a + b, 0),
        tip: [...hobbles.length ? [`Hobbled: ${hobbles.join(', ')}`] : [], `Total: ${sizes.join('+')} GiB`,
            ...experts ? [`Experts in VRAM when generation measurement started: `
                + `${experts.map(size => size.toFixed(1)).join('+')} GiB`] : []].join('\n'),
    };
}

/** Gets the short name of an OS and processor architecture, e.g. `Win x64`. */
function getOsName(hw: BenchmarkEntry['hardware']): string {
    return `${OS_NAMES[hw.os] ?? hw.os} ${ARCH_NAMES[hw.arch] ?? hw.arch}`;
}

/** Gets the GPUs' short names (shortenHardwareName), e.g. `RTX 3080 + RTX 3060`. */
function getGpuNames(hw: BenchmarkEntry['hardware']): string {
    return hw.gpus.map(g => shortenHardwareName(g.name)).join(' + ') || '?';
}

/** Summarizes a test's settings compactly, leaving out USUAL_ARGS, and adds the warnings of the engine starts it
 *  ran in: `T=.7-t, lookahead=3, standard, drafter on, --kv int8, ⚠ 4 + 4: ...`, where `-t` is the draft rule's
 *  initial. */
function getSettingsText(entry: BenchmarkEntry, test: BenchmarkTest): string {
    const s = entry.settings, reported = entry.engineReported, t = getTemperature(entry, test);
    const temperature = String(t).replace(/^0\./, '.'), rule = String(test.set?.['draft-rule'] ?? reported.draftRule);
    const args = s.args.filter(arg => !USUAL_ARGS.has(arg));
    // Without --expert-profile, strata-ds41 reads the pack's expert-profile.bin but strata-qwen4 starts with none
    const noProfile = !/deepseek/i.test(entry.model) && !s.args.some(arg => arg.startsWith('--expert-profile '));
    return [
        t ? `T=${temperature}-${rule.charAt(0) || '?'}` : 'T=0',
        ...formatSet(test).filter(text => !text.startsWith('temperature=')),
        s.standard ? 'standard' : 'own settings',
        ...reported.drafter === 'auto' ? [] : [`drafter ${reported.drafter}`],
        ...noProfile ? ['no expert profile'] : [],
        ...args.length ? [args.join(' ')] : [],
        ...entry.loads.filter(l => test.runs.some(r => r.date === l.date)).flatMap(l => l.warnings ?? [])
            .map(warning => `⚠ ${warning}`),
    ].join(', ');
}

/** Shortens a CPU's or GPU's name as the operating system or driver gives it, e.g. `AMD RYZEN AI MAX+ 395 w/
 *  Radeon 8060S` to `Ryzen AI MAX+ 395`, `AMD Radeon(TM) 8060S Graphics` to `Radeon 8060S` and `NVIDIA GeForce
 *  RTX 3080` to `RTX 3080`. */
function shortenHardwareName(name: string): string {
    return name.replace(/\((?:R|TM|C)\)/gi, '')
        .replace(/\s+(?:w\/|with)\s.*$/i, '')   // a CPU's built-in GPU
        .replace(/\s+\d+-Core Processor$/i, '')
        .replace(/^(?:AMD|NVIDIA)\s+(?:GeForce\s+)?/i, '')
        .replace(/(\d\w*)\s+Graphics$/i, '$1')
        .replace(/\bRYZEN\b/g, 'Ryzen')
        .replace(/\s+/g, ' ').trim();
}

function getFinite(value: number | undefined): number | undefined {
    return value !== undefined && Number.isFinite(value) ? value : undefined;
}

/** Formats a count with its noun: "1 run", "3 runs". */
function countOf(count: number, noun: string): string {
    return `${count} ${noun}${count === 1 ? '' : 's'}`;
}

function isGroupKey(name: string): name is GroupKey {
    return Object.hasOwn(GROUP_KEYS, name);
}

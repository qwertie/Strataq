import { WatchableArray, WatchableSet, type DataTableColumn, type SortDirection } from 'datatable-tree';
import { useEffect, useMemo, useState } from 'react';

import { HOBBLE_LIMITS, LONG_PROMPT_TOKENS, SLOW_LIMITS, STANDARD_PROMPTS } from '../../base/benchmarks.ts';
import { Button } from '../common/fields.tsx';
import { FlexColumn, FlexRow } from '../common/layout.tsx';
import { Table } from '../common/Table.tsx';
import {
    COLUMNS, DEFAULT_VIEW, formatView, getBarPercent, getColumnMaxima, getGroupRowKeys, getShownRows, getSortValue,
    GROUP_KEYS, groupRows, isSortedByValue, loadBenchmarks, parseNewRuns, parseView, type BenchRow, type Cell,
    type ColumnName, type GroupKey, type LoadedBenchmarks, type View,
} from './benchmark-table.ts';

/** The localStorage key of the reader's last View. */
const VIEW_KEY = 'strataq.benchmarks.view';

/** The benchmarks page: the Run-benchmark script's results, read from the `benchmarks` folder next to the page,
 *  in a table the reader can group and sort. */
export function BenchmarksPage() {
    const [loaded, setLoaded] = useState<{ data?: LoadedBenchmarks; error?: string }>();
    useEffect(() => {
        loadBenchmarks(fetchJson).then(data => setLoaded({ data }),
            (e: Error) => setLoaded({ error: e.message }));
    }, []);

    return (
        <FlexColumn gap={14} className="bench-page">
            <h1>Strataq benchmarks</h1>
            <p>
                These results come from the Run-benchmark script, which you can run to add your own card's results.
                To run it, double-click <code>Run-benchmark.cmd</code> in the Strataq folder on Windows, or
                run <code>./Run-benchmark.sh</code> there on Linux.
            </p>
            {!loaded ? <p className="muted">Loading the results…</p>
                : loaded.data?.rows.length ? <ResultsTable data={loaded.data}/>
                : <p className="section">
                    There are no results yet. They appear here after the first run of the benchmark script.
                    {loaded.error && <span className="muted small"> ({loaded.error})</span>}
                </p>}
            {loaded?.data?.notes.map(note => <div key={note} className="issue issue-warning">{note}</div>)}
            <Glossary/>
        </FlexColumn>);
}

/** The results with the reader's grouping and sorting, which it remembers. Hobbled results are hidden unless the
 *  reader shows them, or the benchmark script has just added one. */
function ResultsTable(p: { data: LoadedBenchmarks }) {
    const [view, setView] = useState(loadView);
    const newRuns = useMemo(() => parseNewRuns(location.hash), []);
    const [showHobbled, setShowHobbled] = useState(() => p.data.rows.some(r => r.hobbles?.length
        && r.runKeys?.some(k => newRuns.has(k))));
    const rows = useMemo(() => getShownRows(p.data.rows, showHobbled), [p.data, showHobbled]);
    const hobbled = p.data.rows.filter(r => r.hobbles?.length).length;
    const [sortBy] = useState(() => {
        const array = new WatchableArray<[ColumnName, SortDirection]>();
        array.push(view.sort);
        return array;
    });
    const tree = useMemo(() => groupRows(rows, view.groupBy), [rows, view.groupBy]);
    const expanded = useMemo(() => {
        // Filled after construction: WatchableSet's constructor cannot take items, as its `add` needs its fields
        const set = new WatchableSet<string>();
        for (const key of getGroupRowKeys(tree))
            set.add(key);
        return set;
    }, [tree]);
    const columns = useMemo(() => getColumns(getColumnMaxima(rows), newRuns), [rows, newRuns]);
    useEffect(() => saveView(view, newRuns), [view, newRuns]);
    useEffect(() => document.querySelector('.bench-new')?.scrollIntoView({ block: 'center' }), []);

    return (
        <FlexColumn gap={10}>
            <GroupChooser groupBy={view.groupBy} onChange={groupBy => setView({ ...view, groupBy })}/>
            {hobbled > 0 && <label className="checkbox">
                <input type="checkbox" checked={showHobbled} onChange={e => setShowHobbled(e.target.checked)}/>
                Show hobbled runs ({hobbled}): ones that got too little memory, marked ⚠
            </label>}
            <Table<BenchRow, string> list={tree} getChildren={r => r.children} columns={columns}
                columnsToSortBy={sortBy} expandedParents={expanded} getKey={r => r.key} getSelKey={r => r.key}
                selMode="noSelect" maxHeight="80vh" theadProps={{ onClick: rememberSort }}/>
        </FlexColumn>);

    /** Copies the table's sort into the View. The table changes `sortBy` when a heading is clicked, without an
     *  event; the click then bubbles up to the heading row, which calls this. */
    function rememberSort() {
        const [column, direction] = sortBy[0] ?? view.sort;
        setView({ ...view, sort: [column, direction] });
    }
}

/** Buttons that choose the grouping. Each button pressed adds a level of groups inside the levels already
 *  chosen; its number shows its level. */
function GroupChooser(p: { groupBy: GroupKey[]; onChange(groupBy: GroupKey[]): void }) {
    return (
        <FlexRow wrap align="center" gap={6}>
            <span className="muted">Group by:</span>
            {(Object.keys(GROUP_KEYS) as GroupKey[]).map(key => {
                const level = p.groupBy.indexOf(key);
                return (
                    <Button key={key} variant={level >= 0 ? 'primary' : 'plain'} aria-pressed={level >= 0}
                        onClick={() => p.onChange(level >= 0 ? p.groupBy.filter(k => k !== key)
                            : [...p.groupBy, key])}>
                        {level >= 0 && `${level + 1}. `}{GROUP_KEYS[key]}
                    </Button>);
            })}
            {p.groupBy.length > 0 && <Button onClick={() => p.onChange([])}>No groups</Button>}
            <span className="muted small">Press several to nest groups, e.g. Month and then Quant.</span>
        </FlexRow>);
}

/** Explains the headings and marks of the table. */
function Glossary() {
    const limits = SLOW_LIMITS;
    return (
        <dl className="bench-glossary">
            <dt>RAM+VRAM</dt>
            <dd>Main memory + video RAM allocated to Strataq in GiB; more numbers if more GPUs (32+10+15 means 10 GiB on
                first GPU and 15 on second GPU). Hover to see the total memory and the GPUs' memory
                filled with experts when generation measurement started.</dd>
            <dt>Transfer speeds</dt>
            <dd>Measured speed of SSD, PCIe, main memory and GPU memory respectively, in GB/s. Main and GPU memory
                speeds are read speeds.</dd>
            <dt>PIVR</dt>
            <dd>Percent of model loaded in VRAM when generation measurement started (%).</dd>
            <dt>Gen and PP</dt>
            <dd>Generation and prompt processing (prefill) speed in tokens/sec after warmup. In case of multiple
                concurrent conversations this shows tokens accepted by all. PP reads a prompt of
                {' '}{LONG_PROMPT_TOKENS.toLocaleString('en-US')} tokens, stopping at the end of a chunk after 30
                seconds. In parentheses: calculated theoretical max speed without MTP based on memory bandwidth.
                For generation, every weight a step uses is read from GPU memory, wherever the experts are; for PP,
                every expert is copied to the GPU over PCIe once per chunk.</dd>
            <dt>Concurrency+MTP</dt>
            <dd>Number of concurrent conversations + max number of draft tokens = number of "rows" (in parentheses:
                sp = standard prompts. The draft acceptance rate is shown if MTP is on).</dd>
            <dt>sp</dt>
            <dd>Standard prompts: {STANDARD_PROMPTS.map(prompt => `"${truncate(prompt, 90)}"`).join(', ')}.</dd>
            <dt>T</dt>
            <dd>Temperature and MTP acceptance mode (t=typical, s=speculative, e=exact).</dd>
            <dt>⚠</dt>
            <dd>Hobbled: a GPU got under {HOBBLE_LIMITS.gpu * 100}% of its memory, or the RAM under
                {' '}{HOBBLE_LIMITS.ram * 100}% of its own, while the GPUs could not hold the dense weights and
                {' '}{HOBBLE_LIMITS.experts * 100}% of the experts.
                This usually means another program held the memory, so the speeds are lower than the PC can do.
                In the Settings &amp; Notes column, ⚠ marks other problems the benchmark script noticed.</dd>
            <dt>*</dt>
            <dd>Bad/slow: under {limits.vramPct}% of model weights fit, under {limits.ssd} GB/s SSD,
                under {limits.pcie} GB/s bus connection, under {limits.ram} GB/s RAM, under {limits.vram} GB/s
                VRAM.</dd>
        </dl>);
}

/** Converts COLUMNS into the table's columns; `maxima` gives the figure a full bar stands for in each column of
 *  numbers, and the entries with a run in `newRuns` (highlight keys) are highlighted. */
function getColumns(maxima: Partial<Record<ColumnName, number>>, newRuns: ReadonlySet<string>)
    : DataTableColumn<BenchRow>[] {
    return COLUMNS.map((c, i) => ({
        name: c.name, width: c.width, isTreeCol: i === 0,
        heading: c.tip ? <span title={c.tip}>{c.heading}</span> : c.heading,
        getSortableValue: node => getSortValue(node.item, c),
        compare: isSortedByValue(c) ? undefined : (a: string, b: string) => a.localeCompare(b),
        cellProps: node => ({
            className: node.item.children ? 'bench-group'
                : node.item.runKeys?.some(k => newRuns.has(k)) ? (i === 0 ? 'bench-new bench-name' : 'bench-new')
                : undefined,
            style: getBarStyle(node.item.cells[c.name], maxima[c.name]),
        }),
        renderCell: node => <CellView cell={node.item.cells[c.name]}/>,
    }));
}

function CellView(p: { cell: Cell }) {
    return (
        <div title={p.cell.tip}>
            {p.cell.above && <div className="muted small">{p.cell.above}</div>}
            <div className="bench-text">{p.cell.text}</div>
            {p.cell.sub && <div className="muted small">{p.cell.sub}</div>}
        </div>);
}

/** Gets the style that draws a cell's bar as a background image, which keeps the row's background color. */
function getBarStyle(cell: Cell, max: number | undefined) {
    const percent = getBarPercent(cell, max);
    return percent === undefined ? undefined
        : { backgroundImage: `linear-gradient(to right, var(--bench-bar) ${percent}%, transparent ${percent}%)` };
}

/** Reads a file of the `benchmarks` folder next to the page. */
async function fetchJson(path: string): Promise<unknown> {
    const response = await fetch(`benchmarks/${path}`, { cache: 'no-cache' });
    if (!response.ok)
        throw new Error(`benchmarks/${path} could not be read (${response.status} ${response.statusText}).`);
    return response.json();
}

/** Gets the View from the URL, else the one last used, else the default. */
function loadView(): View {
    let saved = '';
    try {
        saved = localStorage.getItem(VIEW_KEY) ?? '';
    } catch { /* not kept */ }
    return parseView(location.hash) ?? parseView(saved) ?? DEFAULT_VIEW;
}

/** Puts the View in the URL, so that a link shows it, keeping the runs to highlight, and remembers it for the next
 *  visit. */
function saveView(view: View, newRuns: ReadonlySet<string>) {
    const text = formatView(view);
    history.replaceState(null, '', `#${text}${newRuns.size ? `&new=${[...newRuns].join(',')}` : ''}`);
    try {
        localStorage.setItem(VIEW_KEY, text);
    } catch { /* not kept */ }
}

function truncate(text: string, length: number): string {
    return text.length > length ? `${text.slice(0, length)}...` : text;
}

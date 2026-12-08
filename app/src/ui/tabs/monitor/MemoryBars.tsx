import { Draggable } from 'datatable-tree';
import { useRef, useState } from 'react';

import { type MemoryInfo, type MemoryReport } from '../../../base/engine-types.ts';
import { formatBytes, formatInt } from '../../../base/format.ts';
import { askToConfirm } from '../../common/Dialog.tsx';
import { FlexColumn, FlexRow } from '../../common/layout.tsx';

/** Colors and descriptions of the engine's memory categories and of the segments the panel adds (`borrowed`,
 *  `others`); other categories get a neutral color. */
const CATEGORIES: Record<string, [color: string, help: string]> = {
    weights: ['#6b7fd7', 'The model\'s weights that every token uses.'],
    experts: ['#2c9c8c', 'Experts (parts of the model that only some tokens use) held here.'],
    redundant_experts: ['#1f6f64', 'Experts also held in another memory.'],
    conversations: ['#d08a2e', 'The conversations\' context (KV cache and state).'],
    paused: ['#b5651d', 'Conversations paused out of the GPU.'],
    drafter: ['#9b59b6', 'The drafter that guesses tokens ahead.'],
    scratch: ['#8892a0', 'Working buffers.'],
    pool_free: ['#9fd8cf', 'Room in the engine\'s pool that is not in use yet.'],
    borrowed: ['#c0607a', 'RAM the graphics chip borrows beyond its own memory.'],
    others: ['#c7ccd4', 'Memory used outside Strataq: other programs and the system.'],
};
const MIB = 2 ** 20;
/** Size (32 GiB) at which a memory's bar fills the width, so that a small card is drawn shorter than the RAM
 *  without becoming a sliver. */
const FULL_BAR = 32 * 2 ** 30;
/** The SSD's uses that its paused budget (`ssd-pause-mib`) limits. */
const SSD_BUDGET_USES = ['paused', 'paused_unusable'];

/** A part of a memory's bar: its category, its bytes and the bytes it is drawn as (see BarLayout's `scale`). */
interface Segment { category: string; bytes: number; drawn: number }
/** How a memory's bar is drawn. `span`: the bytes its width stands for; `scale`: drawn bytes per byte the engine
 *  named; `poolStart`: the drawn bytes before its pool; `free`: free bytes in what the bar spans. */
interface BarLayout { segments: Segment[]; span: number; scale: number; poolStart: number; free?: number }

/** Draws a bar per memory showing what the engine holds in it. A memory with a resizable pool has a divider
 *  at the pool's end, which can be dragged (or moved with the arrow keys) to resize the pool. */
export function MemoryBars(p: { report: MemoryReport; onChange: ChangeSettings }) {
    const ram = p.report.memories.find(m => m.id === 'ram');
    // The RAM's page-locked pool is in the APUs' borrowed bytes too, and is drawn as the engine's on the RAM's bar
    const gpuBorrowed = Math.max(0, sumBytes(p.report.memories.map(m => m.extra.borrowed ?? 0))
        - (ram?.extra.mapped ?? 0));
    return (
        <FlexColumn gap={14}>
            {p.report.memories.map(m => [m, layOutBar(m, gpuBorrowed)] as const).filter(([, bar]) => bar.span > 0)
                .map(([m, bar]) => <MemoryBar key={m.id} memory={m} bar={bar}
                    onChange={(mib, also) => p.onChange({ ...getPoolChange(p.report, m, mib), ...also })}/>)}
            {p.report.shortfall && <div className="issue-warning">{p.report.shortfall}</div>}
        </FlexColumn>);
}

/** Changes live settings and gets the engine's report afterwards. */
type ChangeSettings = (set: Record<string, number | string>) => Promise<MemoryReport>;

/** Gets the settings that make memory `m`'s pool (with a GPU's dense weights) `mib` MiB: `ssd-pause-mib`,
 *  `ram-mib`, or `gpu-mib` with every card's size as `report` has it but `m`'s, the cards being the GPU memories
 *  in the report's order. */
function getPoolChange(report: MemoryReport, m: MemoryInfo, mib: number): Record<string, number | string> {
    if (m.id === 'ssd')
        return { 'ssd-pause-mib': mib };
    if (m.id === 'ram')
        return { 'ram-mib': mib };
    const cards = String(report.settings['gpu-mib']).split(',');
    cards[report.memories.filter(x => x.id.startsWith('gpu')).findIndex(x => x.id === m.id)] = String(mib);
    return { 'gpu-mib': cards.join(',') };
}

/** Lays out memory `m`'s bar. An APU's bar is its dedicated memory alone, with the engine's uses scaled to what it
 *  holds there (`in_share`), since Windows does not say which allocation landed where; the legend keeps the engine's
 *  numbers. The SSD's bar is what the engine holds there plus the room left in its paused budget, not the disk.
 *  `gpuBorrowed`: the RAM that APUs borrow besides the engine's page-locked RAM, drawn on the RAM's bar. */
function layOutBar(m: MemoryInfo, gpuBorrowed: number): BarLayout {
    const ssd = m.id === 'ssd', inShare = m.extra.in_share, uses = { ...m.uses };
    // The driver also counts runtime allocations that the engine does not name.
    const named = sumBytes(Object.values(uses));
    if (inShare != null && inShare > named)
        uses.other = (uses.other ?? 0) + inShare - named;
    const used = sumBytes(Object.values(uses));
    const scale = inShare != null && used ? Math.min(1, inShare / used) : 1;
    const segments: Segment[] = Object.entries(uses).filter(([, b]) => b > 0)
        .map(([category, bytes]) => ({ category, bytes, drawn: bytes * scale }));
    if (ssd)   // the budget's uses last, so that the divider ends them
        segments.sort((a, b) => Number(SSD_BUDGET_USES.includes(a.category))
            - Number(SSD_BUDGET_USES.includes(b.category)));
    if (m.id === 'ram' && gpuBorrowed)
        segments.push({ category: 'borrowed', bytes: gpuBorrowed, drawn: gpuBorrowed });
    const drawn = sumBytes(segments.map(x => x.drawn));
    const budgeted = sumBytes(segments.filter(x => SSD_BUDGET_USES.includes(x.category)).map(x => x.drawn));
    const free = m.extra.share_free ?? (m.shared ? undefined : m.free);
    const span = ssd ? Math.max(drawn, drawn - budgeted + (m.pausedBudget ?? 0)) : m.total ?? 0;
    const others = !ssd && free != null ? Math.max(0, span - free - drawn) : 0;
    if (others)
        segments.push({ category: 'others', bytes: others, drawn: others });
    // The setting counts the card's dense weights, which the bar draws before the pool's start
    const poolStart = ssd ? drawn - budgeted : ((m.poolOffset ?? 0) - (m.settingWeights ?? 0)) * scale;
    return { segments, span, scale, poolStart, free };
}

/** Draws a memory's bar as `bar` lays it out; `onChange` resizes its pool to `mib` MiB, changing the fields of
 *  `also` with it. */
function MemoryBar(p: { memory: MemoryInfo; bar: BarLayout; onChange(mib: number, also?: Record<string, string>)
    : Promise<MemoryReport> }) {
    const m = p.memory, { segments, span, scale } = p.bar;
    const bar = useRef<HTMLDivElement>(null);
    // The pool size being dragged to (MiB); undefined when not dragging. Also kept in a ref, since Draggable
    // calls the handlers it was given when the drag started
    const [dragMiB, setDragMiBState] = useState<number>();
    const dragRef = useRef<number>(undefined);
    const setDragMiB = (mib: number | undefined) => setDragMiBState(dragRef.current = mib);
    // Draggable restores the start value after an Escape has ended the drag; that is ignored
    const dragging = useRef(false);
    const [error, setError] = useState('');
    const poolBytes = m.id === 'ssd' ? m.pausedBudget : m.setting;
    // The SSD's bar spans its use and budget, so its width is not a capacity limit.
    const clamp = (mib: number) => Math.round(Math.min(Math.max(mib, (m.smallest ?? 0) / MIB),
        (m.largest ?? (m.id === 'ssd' ? Infinity : span)) / MIB));
    const fromMiB = poolBytes != null ? poolBytes / MIB : undefined;
    const dividerMiB = dragMiB ?? fromMiB;
    const name = m.id === 'ram' ? 'RAM' : m.id === 'ssd' ? 'SSD' : m.name ?? m.id.toUpperCase();
    const facts = [m.total != null && formatBytes(m.total) + (m.shared ? ` + ${formatBytes(m.shared)} shared` : ''),
        p.bar.free != null && `${formatBytes(p.bar.free)} free`,
        dividerMiB != null && `${m.settingWeights ? 'pool and dense weights' : 'pool'} ${formatInt(dividerMiB)} MiB`];

    return (
        <FlexColumn gap={4}>
            <FlexRow align="baseline">
                <b>{name}</b>
                <span className="muted small">{facts.filter(Boolean).join(' · ')}</span>
            </FlexRow>
            <div className="memory-bar" ref={bar} style={{ width: `${100 * Math.min(1, span / FULL_BAR)}%` }}>
                <div className="memory-segments">
                    {segments.map(x =>
                        <div key={x.category} className="memory-segment" title={describeSegment(x)}
                            style={{ width: `${100 * x.drawn / span}%`, background: getColor(x.category) }}/>)}
                </div>
                {dragMiB != null && fromMiB != null &&
                    <div className="memory-change" style={{
                        left: `${100 * getPoolEnd(Math.min(fromMiB, dragMiB))}%`,
                        width: `${100 * Math.abs(getPoolEnd(dragMiB) - getPoolEnd(fromMiB))}%`,
                    }}/>}
                {dividerMiB != null &&
                    <Draggable className="memory-divider" tabIndex={0}
                        style={{ left: `${100 * getPoolEnd(dividerMiB)}%` }}
                        title="Drag to resize the engine's pool. Arrow keys move it too; Enter applies, Escape cancels."
                        xValue={{ get: () => dividerMiB, set: v => dragging.current && setDragMiB(clamp(v)) }}
                        onStartDrag={() => (dragging.current = true)}
                        // With no dedicated residency, use the unscaled size to keep resizing usable.
                        xPerPixel={() => span / (scale || 1) / MIB / (bar.current?.clientWidth || 1)}
                        onStopDrag={e => {
                            dragging.current = false;
                            if (e?.type === 'keydown')
                                setDragMiB(undefined);
                            else
                                void apply();
                        }}
                        onKeyDown={e => {
                            const step = (e.shiftKey ? 1024 : 256)
                                * (e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0);
                            if (step || e.key === 'Enter' || e.key === 'Escape')
                                e.preventDefault();
                            if (step)
                                setDragMiB(clamp((dragMiB ?? dividerMiB) + step));
                            else if (e.key === 'Enter')
                                void apply();
                            else if (e.key === 'Escape')
                                setDragMiB(undefined);
                        }}/>}
            </div>
            <FlexRow wrap gap={12} className="small muted">
                {segments.map(x =>
                    <span key={x.category} title={describeSegment(x)}>
                        <span className="legend-swatch" style={{ background: getColor(x.category) }}/>
                        {getLabel(x.category)} {formatBytes(x.bytes)}
                    </span>)}
            </FlexRow>
            {error && <div className="error-box">{error}</div>}
        </FlexColumn>);

    /** Gets where on the bar (0 to 1) a pool of `mib` MiB ends. */
    function getPoolEnd(mib: number) {
        return Math.max(0, Math.min(1, (p.bar.poolStart + mib * MIB * scale) / span));
    }

    async function apply() {
        const mib = dragRef.current;
        if (mib == null)
            return;
        try {
            const now = (await p.onChange(mib)).memories.find(x => x.id === m.id);
            if (now?.extra.dedicated_full && mib * MIB > (now.setting ?? 0)
                && await isSharedMemoryWanted(now, mib * MIB))
                await p.onChange(mib, { shared_memory: 'on' });
            setError('');
        } catch (e) {
            setError((e as Error).message);
        } finally {
            setDragMiB(undefined);
        }
    }
}

/** Asks whether GPU memory `m`, whose pool stopped growing where its dedicated memory ended, may take the rest of
 *  the `asked` bytes (its setting) from shared memory, which the engine allows for one change at a time. */
function isSharedMemoryWanted(m: MemoryInfo, asked: number) {
    const fixed = (m.poolOffset ?? 0) - (m.settingWeights ?? 0);
    return askToConfirm({ title: 'Use shared memory?', confirmLabel: 'Use shared memory',
        message: <>{formatBytes(fixed + (m.setting ?? 0) - (m.extra.pool_shared ?? 0))} of {formatBytes(fixed + asked)}
            {' '}is available as dedicated memory. If you wish, you can allocate the remainder as shared memory, which
            may be slower.</> });
}

/** Gets a segment's name in the bar's legend. */
function getLabel(category: string) {
    return category === 'borrowed' ? 'borrowed by the GPU' : category === 'others' ? 'used by others' : category;
}

function getColor(category: string) {
    return CATEGORIES[category]?.[0] ?? '#a0a8b5';
}

/** Gets a segment's tooltip: its name, its bytes and what it is. */
function describeSegment(x: Segment) {
    const help = CATEGORIES[x.category]?.[1];
    return `${getLabel(x.category)}: ${formatBytes(x.bytes)}${help ? ` (${help})` : ''}`;
}

function sumBytes(values: number[]) {
    return values.reduce((a, b) => a + b, 0);
}

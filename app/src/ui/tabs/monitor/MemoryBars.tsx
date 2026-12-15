import { Draggable } from 'datatable-tree';
import { useRef, useState } from 'react';

import { type MemoryInfo, type MemoryReport } from '../../../base/engine-types.ts';
import { formatBytes, formatInt, formatSeconds } from '../../../base/format.ts';
import { askToConfirm } from '../../common/Dialog.tsx';
import { FlexColumn, FlexRow } from '../../common/layout.tsx';
import { LiveTip } from '../../common/LiveTip.tsx';
import { t } from '../../i18n.ts';
import { ErrorBox } from '../../parts/ErrorBox.tsx';

/** The engine's memory categories and the parts the panel adds (`redundant_experts`, `borrowed`, `others`,
 *  `free`): their color, name and what they are. Other categories are drawn in grey under their own name. Free
 *  room is grey, as nothing holds it. */
const CATEGORIES: Record<string, { color: string; label: string; help: string }> = {
    weights: { color: '#6b7fd7', label: t('Weights'), help: t('The parts of the model that must always be loaded '
        + 'here (attention, the shared layers, the output head), unlike experts, which are loaded as they are needed.',
    'memory.weights') },
    experts: { color: '#2c9c8c', label: t('Experts'), help: t('Experts give the model most of its knowledge and '
        + 'skill. Fitting more in VRAM makes the model go faster. Conversation memory (KV cache) can take space away '
        + 'from experts.', 'memory.experts') },
    redundant_experts: { color: '#1f6f64', label: t('Experts also in VRAM'), help: t('RAM copies of experts also '
        + 'held in VRAM. These avoid reading the model files again or copying weights back from VRAM when an expert is '
        + 'evicted.', 'memory.redundant-experts') },
    conversations: { color: '#d08a2e', label: t('Conversations'), help: t('What the model remembers of the '
        + 'conversations it is working on (their context).') },
    pool_free: { color: 'var(--memory-pool-free)', label: t('Free in the pool'), help: t('Room the engine has set '
        + 'aside here that nothing uses yet; experts or conversations take it as needed.') },
    prompt_buffers: { color: '#5fa8d3', label: t('Prompt buffers'), help: t('Working space lent from the pool while '
        + 'a prompt is read; experts and conversations get it back when the prompt has been read.',
    'memory.prompt-buffers') },
    paused: { color: '#b5651d', label: t('Paused conversations'), help: t('Conversations put aside for now, kept here '
        + 'until they continue.') },
    paused_unusable: { color: '#7a4310', label: t('Unusable pause files'), help: t('Paused conversations this model '
        + 'cannot continue: saved by another model or with other settings, or damaged. They count toward the SSD '
        + 'allowance and are deleted first, the oldest first, when paused conversations need the room.',
    'memory.paused-unusable') },
    drafter_experts: { color: '#b98fd0', label: t('Drafter experts'), help: t('Expert weights used by the model that '
        + 'guesses words ahead.') },
    drafter: { color: '#9b59b6', label: t('Drafter'), help: t('The small model that guesses the next words ahead, so '
        + 'that answers come faster.') },
    scratch: { color: '#8892a0', label: t('Scratch'), help: t('Working space the engine needs while it computes.') },
    engram: { color: '#c9a227', label: t('Engram'), help: t('DeepSeek\'s table of word patterns, read as it '
        + 'answers.') },
    other: { color: '#a0a8b5', label: t('Other'), help: t('Strataq\'s allocations outside the expert and conversation '
        + 'pools.') },
    borrowed: { color: '#c0607a', label: t('Borrowed by the GPU'), help: t('Memory the graphics chip borrows from the '
        + 'system RAM beyond its own share.') },
    others: { color: '#6f7785', label: t('Used by others'), help: t('Memory used outside Strataq, including other '
        + 'programs and the system.') },
    free: { color: 'var(--memory-free)', label: t('Free'), help: t('Not in use by anything.') },
};
/** The most memory buckets a part's tooltip lists. */
const TIP_BLOCKS = 30;
const MIB = 2 ** 20;
/** Size (32 GiB) at which a memory's bar fills the width, so that a small card is drawn shorter than the RAM
 *  without becoming a sliver. */
const FULL_BAR = 32 * 2 ** 30;
/** The SSD's uses that its paused budget (`ssd-pause-mib`) limits. */
const SSD_BUDGET_USES = ['paused', 'paused_unusable'];
/** Pool categories used by older engines without an explicit pool interval. */
const POOL_USES = ['experts', 'redundant_experts', 'conversations', 'paused', 'paused_unusable',
    'prompt_buffers', 'pool_free'];

/** A part of a memory's bar: its category, its bytes and the bytes it is drawn as (see BarLayout's `scale`). */
interface Segment { category: string; bytes: number; drawn: number; pool?: boolean }
/** How a memory's bar is drawn. `span`: the bytes its width stands for; `scale`: drawn bytes per byte the engine
 *  named; `poolStart`: drawn offset added to the size setting to locate the pool's end; `free`: free bytes in
 *  what the bar spans. */
interface BarLayout { segments: Segment[]; span: number; scale: number; poolStart: number; free?: number }

/** Draws a bar per memory showing what the engine holds in it. A memory with a resizable pool has a divider
 *  at the pool's end, which can be dragged (or moved with the arrow keys) to resize the pool. */
export function MemoryBars(p: { report: MemoryReport; onChange: ChangeSettings }) {
    const memories = markRedundantExperts(p.report.memories);
    const ram = memories.find(m => m.id === 'ram');
    // The RAM's page-locked pool is in the APUs' borrowed bytes too, and is drawn as the engine's on the RAM's bar
    const gpuBorrowed = Math.max(0, sumBytes(memories.map(m => m.extra.borrowed ?? 0)) - (ram?.extra.mapped ?? 0));
    return (
        <FlexColumn gap={14}>
            {memories.map(m => [m, layOutBar(m, gpuBorrowed)] as const).filter(([, bar]) => bar.span > 0)
                .map(([m, bar]) => <MemoryBar key={m.id} memory={m} bar={bar} report={p.report}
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
    const segments = splitPoolSegments(m, uses, scale);
    // Fixed allocations first, then the contiguous pool with its unused pages nearest the divider.
    segments.sort((a, b) => getOrder(a) - getOrder(b));
    // GPU settings include dense weights as well as the pool, but those weights are drawn before the pool.
    const poolStart = sumBytes(segments.filter(x => !x.pool).map(x => x.drawn))
        - (ssd ? 0 : (m.settingWeights ?? 0) * scale);
    if (m.id === 'ram' && gpuBorrowed)
        segments.push({ category: 'borrowed', bytes: gpuBorrowed, drawn: gpuBorrowed });
    const drawn = sumBytes(segments.map(x => x.drawn));
    const budgeted = sumBytes(segments.filter(x => SSD_BUDGET_USES.includes(x.category)).map(x => x.drawn));
    const free = m.extra.share_free ?? (m.shared ? undefined : m.free);
    const span = ssd ? Math.max(drawn, drawn - budgeted + (m.pausedBudget ?? 0)) : m.total ?? 0;
    const others = !ssd && free != null ? Math.max(0, span - free - drawn) : 0;
    if (others)
        segments.push({ category: 'others', bytes: others, drawn: others });
    if (!ssd && free)
        segments.push({ category: 'free', bytes: free, drawn: Math.max(0, Math.min(free, span - drawn - others)) });
    return { segments, span, scale, poolStart, free };

    function getOrder(x: Segment) {
        return x.pool ? x.category === 'pool_free' ? 2 : 1 : 0;
    }
}

/** Draws a memory's bar as `bar` lays it out; `report` is the memory report it is part of. `onChange` resizes its
 *  pool to `mib` MiB, changing the fields of `also` with it. */
function MemoryBar(p: { memory: MemoryInfo; bar: BarLayout; report: MemoryReport;
    onChange(mib: number, also?: Record<string, string>): Promise<MemoryReport> }) {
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
    // (what the engine holds here outside the setting)
    const fixed = Math.max(0, sumBytes(Object.values(m.uses)) - (poolBytes ?? 0));
    const describe = (x: Segment) => describeSegment(x, m, p.report);
    const dividerMiB = dragMiB ?? fromMiB;
    const name = m.id === 'ram' ? 'RAM' : m.id === 'ssd' ? 'SSD' : m.name ?? m.id.toUpperCase();
    const facts = [m.total != null && formatBytes(m.total)
            + (m.shared ? ' + ' + t('{size} shared', { size: formatBytes(m.shared) }) : ''),
        p.bar.free != null && t('{size} free', { size: formatBytes(p.bar.free) }),
        dividerMiB != null && (m.settingWeights ? t('pool and dense weights {n} MiB', { n: formatInt(dividerMiB) })
            : t('pool {n} MiB', { n: formatInt(dividerMiB) }))];

    return (
        <FlexColumn gap={4}>
            <FlexRow align="baseline">
                <b>{name}</b>
                <span className="muted small">{facts.filter(Boolean).join(' · ')}</span>
            </FlexRow>
            <div className="memory-bar" ref={bar} style={{ width: `${100 * Math.min(1, span / FULL_BAR)}%` }}>
                <div className="memory-segments">
                    {segments.map((x, i) =>
                        <LiveTip key={`${x.category}-${i}`} className="memory-segment" tip={describe(x)}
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
                        title={t('Drag to resize the engine\'s pool. Arrow keys move it too; Enter applies, Escape '
                            + 'cancels.', 'memory.divider-help')}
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
            {dragMiB != null && fromMiB != null && <div className="small">{m.id === 'ssd'
                ? t('{from} → {to}; release to apply, Escape cancels', { from: formatBytes(fromMiB * MIB),
                    to: formatBytes(dragMiB * MIB) })
                : t('{from} → {to} for Strataq here ({fixed} fixed, the rest resizable); release to apply, Escape '
                    + 'cancels', { from: formatBytes(fixed + fromMiB * MIB), to: formatBytes(fixed + dragMiB * MIB),
                    fixed: formatBytes(fixed) }, 'memory.drag-preview')}</div>}
            <FlexRow wrap gap={12} className="small muted">
                {getLegendSegments(segments).map(x =>
                    <LiveTip key={x.category} tip={describe(x)}>
                        <span className="legend-swatch" style={{ background: getColor(x.category) }}/>
                        {getLabel(m, x.category)} {formatBytes(x.bytes)}
                    </LiveTip>)}
            </FlexRow>
            <ErrorBox error={error}/>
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

/** Moves the RAM's experts that a GPU holds too (the same member of the same group in a GPU's blocks) from
 *  `experts` to `redundant_experts`, in its blocks and uses. The engine reports both as allocated RAM. */
function markRedundantExperts(memories: MemoryInfo[]): MemoryInfo[] {
    const onGpus = new Map<string, Set<number>>();
    for (const b of memories.filter(m => m.id.startsWith('gpu')).flatMap(m => m.blocks)) {
        if (!b.group || !b.ids)
            continue;
        onGpus.set(b.group, new Set([...onGpus.get(b.group) ?? [], ...b.ids]));
    }
    return memories.map(m => m.id === 'ram' && onGpus.size ? splitRedundantExperts(m) : m);

    function splitRedundantExperts(m: MemoryInfo): MemoryInfo {
        let redundant = 0;
        const blocks = m.blocks.flatMap(b => {
            const onGpu = b.group ? onGpus.get(b.group) : undefined;
            if (b.category !== 'experts' || !b.ids?.length || !onGpu)
                return [b];
            const bytes = b.bytes * b.ids.filter(id => onGpu.has(id)).length / b.ids.length;
            redundant += bytes;
            return [{ ...b, bytes: b.bytes - bytes }, { ...b, category: 'redundant_experts', bytes }]
                .filter(x => x.bytes > 0);
        });
        // (next to the experts, so that the pool's interval still splits the uses where it did)
        const uses = Object.fromEntries(Object.entries(m.uses).flatMap(([category, bytes]) => category === 'experts'
            ? [[category, bytes - redundant], ['redundant_experts', redundant]] : [[category, bytes]]));
        return redundant ? { ...m, blocks, uses } : m;
    }
}

/** Preserves the engine's pool interval when categories are reordered, splitting categories at its boundaries.
 *  Older engines use category names instead; the SSD's adjustable interval is its pause budget. */
function splitPoolSegments(m: MemoryInfo, uses: Record<string, number>, scale: number): Segment[] {
    const start = m.poolOffset, end = (start ?? 0) + (m.setting ?? 0) - (m.settingWeights ?? 0);
    let at = 0;
    return Object.entries(uses).flatMap(([category, bytes]) => {
        const before = at;
        at += bytes;
        if (bytes <= 0)
            return [];
        const poolBytes = m.id === 'ssd' ? (SSD_BUDGET_USES.includes(category) ? bytes : 0)
            : start == null ? (POOL_USES.includes(category) ? bytes : 0)
            : Math.max(0, Math.min(at, end) - Math.max(before, start));
        return [{ category, bytes: bytes - poolBytes, drawn: (bytes - poolBytes) * scale, pool: false },
            { category, bytes: poolBytes, drawn: poolBytes * scale, pool: true }].filter(x => x.bytes > 0);
    });
}

/** Combines split categories so each still has one legend entry with its full byte count. */
function getLegendSegments(segments: Segment[]): Segment[] {
    const legend = new Map<string, Segment>();
    for (const x of segments) {
        const previous = legend.get(x.category);
        legend.set(x.category, { ...x, bytes: (previous?.bytes ?? 0) + x.bytes,
            drawn: (previous?.drawn ?? 0) + x.drawn });
    }
    return [...legend.values()];
}

/** Asks whether GPU memory `m`, whose pool stopped growing where its dedicated memory ended, may take the rest of
 *  the `asked` bytes (its setting) from shared memory, which the engine allows for one change at a time. */
function isSharedMemoryWanted(m: MemoryInfo, asked: number) {
    const fixed = (m.poolOffset ?? 0) - (m.settingWeights ?? 0);
    return askToConfirm({ title: t('Use shared memory?'), confirmLabel: t('Use shared memory'),
        message: t('{dedicated} of {asked} is available as dedicated memory. If you wish, you can allocate the '
            + 'remainder as shared memory, which may be slower.', {
            dedicated: formatBytes(fixed + (m.setting ?? 0) - (m.extra.pool_shared ?? 0)),
            asked: formatBytes(fixed + asked),
        }, 'memory.shared-question') });
}

/** Gets the name of category `category` on memory `m`'s bar. */
function getLabel(m: MemoryInfo, category: string) {
    return m.id === 'ssd' && category === 'experts' ? t('Experts not cached') : CATEGORIES[category]?.label ?? category;
}

function getColor(category: string) {
    return CATEGORIES[category]?.color ?? '#a0a8b5';
}

/** Gets the tooltip of a part `x` of memory `m`'s bar: its name, size and what it is, the memory buckets it is made
 *  of and, for paused conversations, where they are and when each last got tokens. `report`: the memory report. */
function describeSegment(x: Segment, m: MemoryInfo, report: MemoryReport) {
    const help = m.id === 'ssd' && x.category === 'experts'
        ? t('Experts held in neither VRAM nor RAM. The complete model files remain on disk.')
        : CATEGORIES[x.category]?.help;
    const blocks = m.blocks.filter(b => b.category === x.category)
        .map(b => `${b.pool && b.label ? `${b.pool} / ${b.label}` : b.pool || b.label}: ${formatBytes(b.bytes)}`);
    const paused = x.category !== 'paused' ? [] : [
        ...report.pauseDirectory && m.id === 'ssd'
            ? [t('SSD pause folder: {folder}', { folder: report.pauseDirectory })] : [],
        ...report.conversations.filter(c => c.state === 'parked' && c.place === (m.id === 'ssd' ? 'disk' : m.id))
            .map(c => c.lastTokensAt == null ? c.id : t('{id}: last tokens {age} ago', { id: c.id,
                age: formatSeconds(Math.max(0, Date.now() / 1000 - c.lastTokensAt)) }))];
    return [`${getLabel(m, x.category)}: ${formatBytes(x.bytes)}${help ? `. ${help}` : ''}`, ...paused,
        ...blocks.slice(0, TIP_BLOCKS),
        ...blocks.length > TIP_BLOCKS ? [t('… and {n} more', { n: blocks.length - TIP_BLOCKS })] : []].join('\n');
}

function sumBytes(values: number[]) {
    return values.reduce((a, b) => a + b, 0);
}

import { Draggable } from 'datatable-tree';
import { useRef, useState } from 'react';

import { type MemoryInfo, type MemoryReport } from '../../../base/engine-types.ts';
import { formatBytes, formatInt } from '../../../base/format.ts';
import { askToConfirm } from '../../common/Dialog.tsx';
import { FlexColumn, FlexRow } from '../../common/layout.tsx';

/** Colors and descriptions of the engine's memory categories; others get a neutral color. */
const CATEGORIES: Record<string, [color: string, help: string]> = {
    weights: ['#6b7fd7', 'The model\'s weights that every token uses.'],
    experts: ['#2c9c8c', 'Experts (parts of the model that only some tokens use) held here.'],
    redundant_experts: ['#1f6f64', 'Experts also held in another memory.'],
    conversations: ['#d08a2e', 'The conversations\' context (KV cache and state).'],
    paused: ['#b5651d', 'Conversations paused out of the GPU.'],
    drafter: ['#9b59b6', 'The drafter that guesses tokens ahead.'],
    scratch: ['#8892a0', 'Working buffers.'],
    pool_free: ['#9fd8cf', 'Room in the engine\'s pool that is not in use yet.'],
};
const MIB = 2 ** 20;

/** Draws a bar per memory showing what the engine holds in it. A memory with a resizable pool has a divider
 *  at the pool's end, which can be dragged (or moved with the arrow keys) to resize the pool. */
export function MemoryBars(p: { report: MemoryReport; onChange: ChangeSettings }) {
    return (
        <FlexColumn gap={14}>
            {p.report.memories.filter(m => m.total).map(m => <MemoryBar key={m.id} memory={m} onChange={p.onChange}/>)}
            {p.report.shortfall && <div className="issue-warning">{p.report.shortfall}</div>}
        </FlexColumn>);
}

/** Changes live settings and gets the engine's report afterwards. */
type ChangeSettings = (set: Record<string, number | string>) => Promise<MemoryReport>;

function MemoryBar(p: { memory: MemoryInfo; onChange: ChangeSettings }) {
    // An APU's bar spans its dedicated memory and the RAM it may borrow, both of which `free` counts
    const m = p.memory, total = m.total!, span = total + (m.shared ?? 0);
    const bar = useRef<HTMLDivElement>(null);
    // The pool size being dragged to (MiB); undefined when not dragging. Also kept in a ref, since Draggable
    // calls the handlers it was given when the drag started
    const [dragMiB, setDragMiBState] = useState<number>();
    const dragRef = useRef<number>(undefined);
    const setDragMiB = (mib: number | undefined) => setDragMiBState(dragRef.current = mib);
    // Draggable restores the start value after an Escape has ended the drag; that is ignored
    const dragging = useRef(false);
    const [error, setError] = useState('');
    const key = m.id === 'ssd' ? 'ssd_pause_mib' : `memory_mib.${m.id}`;
    const poolBytes = m.id === 'ssd' ? m.pausedBudget : m.setting;
    const used = Object.values(m.uses).reduce((a, b) => a + b, 0);
    const others = m.free != null ? Math.max(0, span - m.free - used) : 0;
    const segments: [string, number, string][] = [
        ...Object.entries(m.uses).filter(([, b]) => b > 0)
            .map(([cat, b]) => [cat, b, CATEGORIES[cat]?.[0] ?? '#a0a8b5'] as [string, number, string]),
        ...(others ? [['used by others', others, '#c7ccd4'] as [string, number, string]] : []),
    ];
    const clamp = (mib: number) => Math.round(Math.min(Math.max(mib, (m.smallest ?? 0) / MIB),
        (m.largest ?? span) / MIB));
    const dividerMiB = dragMiB ?? (poolBytes != null ? poolBytes / MIB : undefined);
    // The setting counts the card's dense weights, which the bar draws before the pool's start
    const dividerAt = dividerMiB == null ? undefined
        : ((m.poolOffset ?? 0) - (m.settingWeights ?? 0) + dividerMiB * MIB) / span;
    const size = formatBytes(total) + (m.shared ? ` + ${formatBytes(m.shared)} shared` : '');

    return (
        <FlexColumn gap={4}>
            <FlexRow align="baseline">
                <b>{m.name ?? m.id}</b>
                <span className="muted small">{size} · {formatBytes(m.free)} free
                    {dividerMiB != null
                        ? ` · ${m.settingWeights ? 'pool and dense weights' : 'pool'} ${formatInt(dividerMiB)} MiB`
                        : ''}</span>
            </FlexRow>
            <div className="memory-bar" ref={bar}>
                {segments.map(([cat, bytes, color]) =>
                    <div key={cat} className="memory-segment"
                        style={{ width: `${100 * bytes / span}%`, background: color }}
                        title={`${cat}: ${formatBytes(bytes)}${CATEGORIES[cat] ? ` (${CATEGORIES[cat][1]})` : ''}`}/>)}
                {dividerAt != null &&
                    <Draggable className="memory-divider" tabIndex={0}
                        style={{ left: `${100 * Math.min(1, dividerAt)}%` }}
                        title={`Drag to resize the engine's pool (${key})`}
                        xValue={{ get: () => dividerMiB!, set: v => dragging.current && setDragMiB(clamp(v)) }}
                        onStartDrag={() => (dragging.current = true)}
                        xPerPixel={() => span / MIB / (bar.current?.clientWidth || 1)}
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
                            if (step)
                                setDragMiB(clamp((dragMiB ?? dividerMiB!) + step));
                            else if (e.key === 'Enter')
                                void apply();
                            else if (e.key === 'Escape')
                                setDragMiB(undefined);
                        }}/>}
            </div>
            <FlexRow wrap gap={12} className="small muted">
                {segments.map(([cat, bytes, color]) =>
                    <span key={cat}>
                        <span className="legend-swatch" style={{ background: color }}/>{cat} {formatBytes(bytes)}
                    </span>)}
            </FlexRow>
            {error && <div className="error-box">{error}</div>}
        </FlexColumn>);

    async function apply() {
        const mib = dragRef.current;
        if (mib == null)
            return;
        try {
            const set = { [key]: mib };
            const now = (await p.onChange(set)).memories.find(x => x.id === m.id);
            if (now?.extra.dedicated_full && mib * MIB > (now.setting ?? 0)
                && await isSharedMemoryWanted(now, mib * MIB))
                await p.onChange({ ...set, shared_memory: 'on' });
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

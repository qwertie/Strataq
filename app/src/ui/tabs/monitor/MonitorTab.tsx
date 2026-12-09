import { observer } from '@legendapp/state/react';
import { useEffect, useState } from 'react';

import { type EngineStats, type MemoryReport } from '../../../base/engine-types.ts';
import { formatInt, formatRate, formatTime } from '../../../base/format.ts';
import { type RequestSummary } from '../../../base/monitor-types.ts';
import { Button } from '../../common/fields.tsx';
import { FlexColumn, Section } from '../../common/layout.tsx';
import { Sparkline } from '../../common/Sparkline.tsx';
import { Table } from '../../common/Table.tsx';
import { callApi, server$, usePolling } from '../../data/server.ts';
import { LiveSettings } from './LiveSettings.tsx';
import { MemoryBars } from './MemoryBars.tsx';

/** A speed shown on a card: its label, unit and how it is computed from two consecutive `STATS` lines. */
interface Metric {
    label: string;
    unit: string;
    help: string;
    compute(a: EngineStats, b: EngineStats, dt: number): number | undefined;
}

/** The speeds the Monitor tab charts. The engine's statistics are running totals, so each rate is the change
 *  between two lines over the time between them. */
const METRICS: Metric[] = [
    {
        label: 'Generation', unit: 'tok/s', help: 'Tokens the model wrote per second, in all conversations.',
        compute: (a, b, dt) => diff(a.decode, b.decode, d => d.conversations + (d.kept ?? 0)) / dt,
    },
    {
        label: 'Prompt reading', unit: 'tok/s', help: 'Prompt tokens read per second.',
        compute: (a, b, dt) => diff(a.prefill, b.prefill, p => p.tokens) / dt,
    },
    {
        label: 'Steps', unit: '/s', help: 'Passes through the model per second while generating.',
        compute: (a, b, dt) => diff(a.decode, b.decode, d => d.steps) / dt,
    },
    {
        label: 'Guesses kept', unit: '%', help: 'Share of the drafter\'s guessed tokens that the model kept.',
        compute: (a, b) => {
            const offered = diff(a.decode, b.decode, d => d.guesses ?? 0);
            return offered ? 100 * diff(a.decode, b.decode, d => d.kept ?? 0) / offered : undefined;
        },
    },
    {
        label: 'To the GPUs', unit: 'MB/s', help: 'Bytes copied from RAM to the GPUs (mostly experts) per second.',
        compute: (a, b, dt) => (sumGpus(b) - sumGpus(a)) / dt / 1e6,
    },
];

/** The Monitor tab: the loaded model's speeds, memory, live settings and current requests. */
export const MonitorTab = observer(function MonitorTab() {
    const status = server$.status.get();
    const [history, setHistory] = useState<EngineStats[]>([]);
    const [memory, setMemory] = useState<MemoryReport>();
    const [memoryError, setMemoryError] = useState('');
    // Pool sizes changed on the memory bars since they were last saved as the model configuration's defaults.
    // This reminder lasts only while the tab is mounted; switching tabs discards it.
    const [unsavedSizes, setUnsavedSizes] = useState<string[]>([]);
    const loaded = !!status?.model;
    useEffect(() => {
        setUnsavedSizes([]);
        setMemory(undefined);
        setMemoryError('');
        setHistory([]);
    }, [status?.model?.config, status?.loading]);
    usePolling(async () => loaded && setHistory(await callApi<EngineStats[]>('GET', '/api/stats')), 2000, [loaded]);
    usePolling(async () => {
        if (loaded)
            await refreshMemory();
    }, 3000, [loaded]);

    if (!status?.model)
        return <div className="muted" style={{ textAlign: 'center', marginTop: 40 }}>No model is loaded.</div>;
    const m = status.model;
    const series = METRICS.map(metric => history.slice(1).map((b, i) => {
        const a = history[i], dt = b.seconds - a.seconds;
        return dt > 0 ? metric.compute(a, b, dt) : undefined;
    }));

    return (
        <FlexColumn gap={14} style={{ maxWidth: 1200, margin: '0 auto' }}>
            <Section title={m.modelName} info={<>Engine facts reported at start:<pre>{Object.entries(m.info)
                .map(([k, v]) => `${k}=${v}`).join('\n')}</pre></>}>
                <div className="muted">
                    Model configuration {m.config} · {m.family} · context {formatInt(m.maxContext)} tokens
                    {m.info.engine ? ` · engine ${m.info.engine}` : ''}
                    {m.engineStatus ? ` · ${m.engineStatus}` : ''}
                </div>
            </Section>
            <div className="cards">
                {METRICS.map((metric, i) =>
                    <div className="card" key={metric.label} title={metric.help}>
                        <div className="muted small">{metric.label}</div>
                        <div className="card-value">{formatRate(series[i].at(-1))} <span className="unit">
                            {metric.unit}</span></div>
                        <Sparkline values={series[i].slice(-120)}/>
                    </div>)}
            </div>
            <Section title="Requests in progress">
                <Table<RequestSummary> list={status.active} columns={REQUEST_COLUMNS} selMode="noSelect"
                    empty={<>None.</>}/>
            </Section>
            <Section title="Memory" info={<>Each bar is a memory: the GPU(s), RAM and the SSD. Drag a bar's divider to
                resize the engine's pool in it while the model runs (Escape while dragging cancels).</>}
                actions={unsavedSizes.length > 0 && <Button onClick={saveSizes}
                    title="Write the pools' sizes into the model configuration, for the next time it loads">
                    Save sizes as default</Button>}>
                {memoryError && <div className="error-box">{memoryError}</div>}
                {memory && <MemoryBars report={memory} onChange={resizePools}/>}
            </Section>
            {memory && <LiveSettings report={memory} onApply={changeSettings}/>}
        </FlexColumn>);

    async function refreshMemory() {
        try {
            setMemory(await callApi<MemoryReport>('GET', '/api/memory'));
            setMemoryError('');
        } catch (e) {
            setMemoryError((e as Error).message);
        }
    }

    /** Changes live settings and gets the engine's report afterwards; with `save`, they also become the model
     *  configuration's defaults, including the current values of `saveAlso`. Throws the engine's refusal. */
    async function changeSettings(set: Record<string, number | string>, save = false, saveAlso: string[] = []) {
        const report = await callApi<MemoryReport>('POST', '/api/memory', { set, save, saveAlso });
        setMemory(report);
        return report;
    }

    /** Tracks the pool sizes changed through the memory bars for the model configuration's save button. */
    async function resizePools(set: Record<string, number | string>) {
        const report = await changeSettings(set);
        setUnsavedSizes(keys => [...new Set([...keys, ...Object.keys(set).filter(k => k !== 'shared_memory')])]);
        return report;
    }

    /** Writes the resized pools' current sizes into the loaded model configuration. */
    async function saveSizes() {
        try {
            await changeSettings({}, true, unsavedSizes);
            setUnsavedSizes([]);
            setMemoryError('');
        } catch (e) {
            setMemoryError((e as Error).message);
        }
    }
});

/** Columns of the table of requests in progress. */
const REQUEST_COLUMNS = [
    { name: 'startedAt', heading: 'Started', width: 100, getValue: (r: RequestSummary) => formatTime(r.startedAt) },
    { name: 'path', heading: 'API', width: 190 },
    { name: 'state', heading: 'State', width: 100 },
    {
        name: 'prompt', heading: 'Prompt', width: 150,
        getValue: (r: RequestSummary) => r.state === 'reading' ? `${formatInt(r.read)} / ${formatInt(r.promptTokens)}`
            : formatInt(r.promptTokens),
    },
];

function diff<T>(a: T | undefined, b: T | undefined, get: (x: T) => number): number {
    return a && b ? get(b) - get(a) : 0;
}

function sumGpus(s: EngineStats) {
    return (s.gpus ?? []).reduce((sum, g) => sum + g.to_gpu, 0);
}

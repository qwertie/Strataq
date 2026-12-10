import { observer } from '@legendapp/state/react';
import { useEffect, useState } from 'react';

import { type EngineStats, type MemoryReport } from '../../../base/engine-types.ts';
import { formatInt, formatTime } from '../../../base/format.ts';
import { type HardwareHistory } from '../../../base/hardware-types.ts';
import { type RequestSummary } from '../../../base/monitor-types.ts';
import { Button } from '../../common/fields.tsx';
import { FlexColumn, Section } from '../../common/layout.tsx';
import { Table } from '../../common/Table.tsx';
import { callApi, server$, usePolling } from '../../data/server.ts';
import { t } from '../../i18n.ts';
import { getStateName } from '../api-monitor/ApiMonitorTab.tsx';
import { LiveSettings } from './LiveSettings.tsx';
import { MemoryBars } from './MemoryBars.tsx';
import { MonitorCards } from './MonitorCards.tsx';

/** The Monitor tab: the loaded model's speeds, the hardware's readings, and the model's memory, live settings and
 *  current requests. */
export const MonitorTab = observer(function MonitorTab() {
    const status = server$.status.get();
    const [history, setHistory] = useState<EngineStats[]>([]);
    const [memory, setMemory] = useState<MemoryReport>();
    const [hardware, setHardware] = useState<HardwareHistory>();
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
    usePolling(async () => setHardware(await callApi<HardwareHistory>('GET', '/api/hardware')), 1000, []);
    usePolling(async () => {
        if (loaded)
            await refreshMemory();
    }, 3000, [loaded]);

    const cards = <MonitorCards history={history} active={status?.active ?? []} hardware={hardware}
        rowsSetting={typeof memory?.settings.rows === 'number' ? memory.settings.rows : undefined}/>;
    if (!status?.model)
        return (
            <FlexColumn gap={14} style={{ maxWidth: 1400, margin: '0 auto' }}>
                {cards}
                <div className="muted" style={{ textAlign: 'center', marginTop: 40 }}>{t('No model is loaded.')}</div>
            </FlexColumn>);
    const m = status.model;

    return (
        <FlexColumn gap={14} style={{ maxWidth: 1400, margin: '0 auto' }}>
            <Section title={m.modelName} info={<>{t('Engine facts reported at start:')}<pre>{Object.entries(m.info)
                .map(([k, v]) => `${k}=${v}`).join('\n')}</pre></>}>
                <div className="muted">
                    {t('Model configuration {name} · {family} · context {n} tokens', { name: m.config,
                        family: m.family, n: formatInt(m.maxContext) })}
                    {m.info.engine ? ` · ${t('engine {version}', { version: String(m.info.engine) })}` : ''}
                </div>
            </Section>
            {cards}
            <Section title={t('Requests in progress')}>
                <Table<RequestSummary> list={status.active} columns={REQUEST_COLUMNS} selMode="noSelect"
                    empty={<>{t('None.')}</>}/>
            </Section>
            <Section title={t('Memory')} info={t('Each bar is a memory: the GPU(s), RAM and the SSD. Drag a bar\'s '
                + 'divider to resize the engine\'s pool in it while the model runs (Escape while dragging cancels).',
            'monitor.memory-help')}
                actions={unsavedSizes.length > 0 && <Button onClick={saveSizes}
                    title={t('Write the pools\' sizes into the model configuration, for the next time it loads')}>
                    {t('Save sizes as default')}</Button>}>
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
    { name: 'startedAt', heading: t('Started'), width: 100, getValue: (r: RequestSummary) => formatTime(r.startedAt) },
    { name: 'path', heading: 'API', width: 190 },
    { name: 'state', heading: t('State'), width: 100, getValue: (r: RequestSummary) => getStateName(r.state) },
    {
        name: 'prompt', heading: t('Prompt'), width: 150,
        getValue: (r: RequestSummary) => r.state === 'reading' ? `${formatInt(r.read)} / ${formatInt(r.promptTokens)}`
            : formatInt(r.promptTokens),
    },
];

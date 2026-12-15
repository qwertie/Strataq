import { observer } from '@legendapp/state/react';
import { useState } from 'react';

import { formatInt, formatTime } from '../../../base/format.ts';
import { type HardwareHistory } from '../../../base/hardware-types.ts';
import { translateLoadStep } from '../../../base/load-steps.ts';
import { type RequestSummary } from '../../../base/monitor-types.ts';
import { Button } from '../../common/fields.tsx';
import { FlexColumn, Section } from '../../common/layout.tsx';
import { Table } from '../../common/Table.tsx';
import { useMemoryReport } from '../../data/memory-report.ts';
import { callApi, server$, usePolling } from '../../data/server.ts';
import { t } from '../../i18n.ts';
import { ErrorBox } from '../../parts/ErrorBox.tsx';
import { getStateName } from '../api-monitor/ApiMonitorTab.tsx';
import { MemoryBars } from './MemoryBars.tsx';
import { MonitorCards } from './MonitorCards.tsx';

/** The Monitor tab: the loaded model's speeds, the hardware's readings, and the model's memory and current
 *  requests. */
export const MonitorTab = observer(function MonitorTab() {
    const status = server$.status.get();
    const { memory, error: memoryError, setError: setMemoryError, unsaved, changeSettings } = useMemoryReport();
    const [hardware, setHardware] = useState<HardwareHistory>();
    // (a page opened from another computer gets no readings, and shows why)
    usePolling(async () => setHardware(await callApi<HardwareHistory>('GET', '/api/hardware')
        .catch((e: Error) => ({ readings: [], note: e.message }))), 1000, []);

    const cards = <MonitorCards history={server$.stats.get()} active={status?.active ?? []} hardware={hardware}
        rowsSetting={typeof memory?.settings.rows === 'number' ? memory.settings.rows : undefined}/>;
    if (!status?.model)
        return (
            <FlexColumn gap={14} style={{ maxWidth: 1400, margin: '0 auto' }}>
                {cards}
                <div className="muted" style={{ textAlign: 'center', marginTop: 40 }}>{t('No model is loaded.')}</div>
                <ErrorBox error={status?.modelError}/>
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
                    {m.engineStatus ? ` · ${translateLoadStep(m.engineStatus)}` : ''}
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
                actions={unsaved.length > 0 && <Button onClick={saveChanges}
                    title={t('Write the live settings changed since the last save, such as the pools\' sizes, into '
                        + 'the model configuration, for the next time it loads', 'monitor.save-changes-help')}>
                    {t('Save changes as default')}</Button>}>
                <ErrorBox error={memoryError}/>
                {memory && <MemoryBars report={memory} onChange={set => changeSettings(set)}/>}
            </Section>
        </FlexColumn>);


    /** Writes the live settings changed since the last save into the loaded model configuration. */
    async function saveChanges() {
        try {
            await changeSettings({}, true);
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

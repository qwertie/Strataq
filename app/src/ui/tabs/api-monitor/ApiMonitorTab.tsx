import { observable } from '@legendapp/state';
import { observer } from '@legendapp/state/react';
import { useWatched, WatchableSet, type DataTableColumn } from 'datatable-tree';
import { useState } from 'react';

import { formatInt, formatRate, formatSeconds, formatTime } from '../../../base/format.ts';
import { type RequestDetail, type RequestSummary } from '../../../base/monitor-types.ts';
import { FlexColumn, FlexRow, Section } from '../../common/layout.tsx';
import { Table } from '../../common/Table.tsx';
import { Tabs } from '../../common/Tabs.tsx';
import { callApi, usePolling } from '../../data/server.ts';
import { t } from '../../i18n.ts';
import { ContextViewer } from './ContextViewer.tsx';

/** Which part of a request the detail view shows; kept while the reader moves between requests. */
const pane$ = observable<'prompt' | 'input' | 'reasoning' | 'output' | 'probabilities'>('output');

/** The API Monitor tab: the latest requests to the APIs with what was asked and answered, and the raw contexts
 *  the engine holds. */
export const ApiMonitorTab = observer(function ApiMonitorTab() {
    const [requests, setRequests] = useState<RequestSummary[]>([]);
    const [selection] = useState(() => new WatchableSet<string>());
    useWatched(selection);
    const selectedId = [...selection][0];
    usePolling(async () => setRequests(await callApi<RequestSummary[]>('GET', '/api/requests')), 2000, []);

    return (
        <FlexColumn gap={14} style={{ maxWidth: 1300, margin: '0 auto' }}>
            <Section title={t('Requests')}
                info={t('The last 100 requests to the APIs since the server started, newest first.')}>
                <Table<RequestSummary, string> list={requests} columns={COLUMNS} selection={selection} selMode="single"
                    getSelKey={r => r.id} getKey={r => r.id} maxHeight="32vh"
                    empty={<>{t('No requests yet.')}</>}/>
            </Section>
            {selectedId && <RequestView id={selectedId}
                active={!requests.find(r => r.id === selectedId)?.finishedAt}/>}
            <ContextViewer/>
        </FlexColumn>);
});

/** Shows one request: its timing and its texts, refreshed while it runs. */
const RequestView = observer(function RequestView(p: { id: string; active: boolean }) {
    const [detail, setDetail] = useState<RequestDetail>();
    usePolling(async () => setDetail(await callApi<RequestDetail>('GET', `/api/requests/${p.id}`)),
        p.active ? 1000 : 60_000, [p.id, p.active]);
    if (!detail)
        return null;
    const d = detail;
    const panes = [['output', t('Output')], ['reasoning', t('Reasoning')],
        ['prompt', t('Prompt (as the model read it)')], ['input', t('Request')],
        ...(d.logprobs ? [['probabilities', t('Probabilities')] as const] : [])] as const;
    const pane = pane$.get();
    return (
        <Section title={`${d.path} · ${d.id}`}>
            <FlexColumn gap={10}>
                <FlexRow wrap gap={18} className="small">
                    <Fact label={t('State')}
                        value={getStateName(d.state) + (d.error ? `: ${d.error}` : '')}/>
                    <Fact label={t('Wall-clock')}
                        value={formatSeconds(((d.finishedAt ?? Date.now()) - d.startedAt) / 1000)}/>
                    <Fact label={t('First token')} value={formatSeconds(d.firstTokenS)}/>
                    <Fact label={t('Prompt')}
                        value={t('{n} tokens', { n: formatInt(d.promptTokens) })
                            + (d.reused ? ` (${t('{n} reused', { n: formatInt(d.reused) })})` : '')}/>
                    <Fact label={t('Output')} value={t('{n} tokens', { n: formatInt(d.outputTokens) })}/>
                    <Fact label={t('Decode')} value={`${formatRate(getDecodeRate(d))} tok/s`}/>
                    <Fact label={t('Finish')} value={d.finish ?? '–'}/>
                </FlexRow>
                <Tabs selected={pane$} tabs={panes}/>
                {pane === 'probabilities' && d.logprobs
                    ? <div className="token-view">{d.logprobs.map((lp, i) =>
                        <span key={i} className="token" style={{ background: getProbabilityColor(lp.logprob) }}
                            title={[`${(100 * Math.exp(lp.logprob)).toFixed(1)}%`, ...lp.top.map(alt =>
                                `${JSON.stringify(alt.token)} ${(100 * Math.exp(alt.logprob)).toFixed(1)}%`)]
                                .join('\n')}>
                            {lp.token}</span>)}</div>
                    : <pre className="token-view">{getPaneText(d, pane) || t('(empty)')}</pre>}
                {pane === 'output' && d.toolCalls.length > 0 &&
                    <pre>{d.toolCalls.map(c => `${c.name}(${JSON.stringify(c.arguments)})`).join('\n')}</pre>}
            </FlexColumn>
        </Section>);
});

function Fact(p: { label: string; value: string }) {
    return <span><span className="muted">{p.label}:</span> {p.value}</span>;
}

/** Columns of the requests table. */
const COLUMNS: DataTableColumn<RequestSummary>[] = [
    { name: 'startedAt', heading: t('Time'), width: 95, renderCell: (_, p) => formatTime(p.value as number) },
    { name: 'path', heading: 'API', width: 200 },
    {
        name: 'state', heading: t('State'), width: 90,
        getValue: r => getStateName(r.state) + (r.error ? ' ⚠' : ''),
    },
    { name: 'stream', heading: t('Stream'), width: 70, getValue: r => (r.stream ? t('yes') : t('no')) },
    { name: 'promptTokens', heading: t('Prompt'), width: 85, renderCell: (_, p) => formatInt(p.value as number) },
    { name: 'outputTokens', heading: t('Output'), width: 80, renderCell: (_, p) => formatInt(p.value as number) },
    {
        name: 'decode', heading: 'tok/s', width: 70, getValue: r => getDecodeRate(r),
        renderCell: (_, p) => formatRate(p.value as number),
    },
    {
        name: 'duration', heading: t('Duration'), width: 90,
        getValue: r => ((r.finishedAt ?? Date.now()) - r.startedAt) / 1000,
        renderCell: (_, p) => formatSeconds(p.value as number),
    },
];

/** Gets the name of a request's state in the page's language. */
export function getStateName(state: RequestSummary['state']) {
    return { waiting: t('waiting'), reading: t('reading'), generating: t('generating'), done: t('done'),
        error: t('error'), cancelled: t('cancelled') }[state];
}

function getDecodeRate(r: RequestSummary) {
    return r.decodeMs && r.outputTokens ? r.outputTokens / r.decodeMs * 1000 : undefined;
}

function getPaneText(d: RequestDetail, pane: string): string {
    return pane === 'prompt' ? d.prompt : pane === 'input' ? d.input : pane === 'reasoning' ? d.reasoning : d.output;
}

/** Gets a background for a token by its probability: clear when likely, red when unlikely. */
function getProbabilityColor(logprob: number) {
    const p = Math.exp(logprob);
    return `rgba(229, 62, 62, ${(0.55 * (1 - p)).toFixed(2)})`;
}

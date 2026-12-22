import { observer } from '@legendapp/state/react';
import { useState } from 'react';

import { formatInt, formatSeconds } from '../../../base/format.ts';
import { type HardwareHistory } from '../../../base/hardware-types.ts';
import { type RequestSummary } from '../../../base/monitor-types.ts';
import { Button } from '../../common/fields.tsx';
import { FlexColumn, FlexRow, PageColumn, Section } from '../../common/layout.tsx';
import { ProgressBar } from '../../common/ProgressBar.tsx';
import { describeReading } from '../../data/engine-activity.ts';
import { stopRequests } from '../../data/model-actions.ts';
import { callApi, server$, usePolling } from '../../data/server.ts';
import { t } from '../../i18n.ts';
import { ContextViewer } from './ContextViewer.tsx';
import { RequestHistory } from './RequestHistory.tsx';
import { SpeedCards } from './SpeedCards.tsx';

/** The Activity page: what the model works on now, its speeds and the hardware's readings, the latest requests with
 *  what was asked and answered, and the contexts the engine holds. */
export const ActivityPage = observer(function ActivityPage() {
    const active = server$.status.get()?.active ?? [];
    const [hardware, setHardware] = useState<HardwareHistory>();
    // (a page opened from another computer gets no readings, and shows why)
    usePolling(async () => setHardware(await callApi<HardwareHistory>('GET', '/api/hardware')
        .catch((e: Error) => ({ readings: [], note: e.message }))), 1000, []);
    return (
        <PageColumn title={t('Activity')} wide>
            {active.length > 0 && <Section title={t('Now')}>
                <FlexColumn gap={12}>{active.map(r => <ActiveRequest key={r.id} request={r}/>)}</FlexColumn>
            </Section>}
            <SpeedCards history={server$.history.get()} active={active} hardware={hardware}/>
            <RequestHistory/>
            <ContextViewer/>
        </PageColumn>);
});

/** An unfinished request: how far it is and a button that stops it. */
function ActiveRequest(p: { request: RequestSummary }) {
    const r = p.request, isReading = r.state === 'reading' && r.promptTokens;
    const reading = isReading ? describeReading(r) : undefined;
    const state = reading?.text ?? (r.state === 'generating' ? t('Writing') : t('Waiting for its turn'));
    return (
        <FlexRow align="center" gap={14}>
            <div className="active-request">
                <FlexRow wrap><b>{state}</b>
                    <span className="muted">{[r.path, formatSeconds((Date.now() - r.startedAt) / 1000), reading?.detail
                        ?? (r.outputTokens ? t('{n} tokens', { n: formatInt(r.outputTokens) }) : undefined)]
                        .filter(Boolean).join(' · ')}</span></FlexRow>
                <ProgressBar fraction={reading?.fraction}/>
            </div>
            <Button onClick={() => void stopRequests([r.id])}>{t('Stop')}</Button>
        </FlexRow>);
}

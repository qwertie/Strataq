import { observer } from '@legendapp/state/react';

import { Button } from '../../common/fields.tsx';
import { EmptyState, PageColumn, Section } from '../../common/layout.tsx';
import { useMemoryReport } from '../../data/memory-report.ts';
import { page$ } from '../../data/navigation.ts';
import { server$ } from '../../data/server.ts';
import { t } from '../../i18n.ts';
import { ErrorBox } from '../../parts/ErrorBox.tsx';
import { LiveSettings } from './LiveSettings.tsx';
import { MemoryBars } from './MemoryBars.tsx';

/** The Tuning page: what the loaded model holds in each memory, and its settings that change while it runs. */
export const TuningPage = observer(function TuningPage() {
    const isLoaded = !!server$.status.get()?.model;
    const { memory, error, unsaved, changeSettings } = useMemoryReport();
    return (
        <PageColumn title={t('Tuning')} wide>
            <ErrorBox error={error}/>
            {memory ? <>
                <Section title={t('Memory')} info={t('Each bar is a memory: the GPU(s), RAM and the SSD. Drag a bar\'s '
                    + 'divider to resize the engine\'s pool in it while the model runs (Escape while dragging '
                    + 'cancels).',
                'monitor.memory-help')}>
                    <MemoryBars report={memory} onChange={set => changeSettings(set)}/>
                </Section>
                <LiveSettings report={memory} unsaved={unsaved} onApply={changeSettings}/>
            </> : isLoaded ? <EmptyState>{t('Asking the engine for its settings…')}</EmptyState>
                : <EmptyState action={<Button variant="primary" onClick={() => page$.set('models')}>
                    {t('Choose a model')}</Button>}>
                    {t('Load a model to see what it holds in memory and to change its settings while it runs.',
                        'tuning.no-model')}
                </EmptyState>}
        </PageColumn>);
});

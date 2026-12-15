import { observer } from '@legendapp/state/react';

import { FlexColumn, Section } from '../../common/layout.tsx';
import { useMemoryReport } from '../../data/memory-report.ts';
import { server$ } from '../../data/server.ts';
import { t } from '../../i18n.ts';
import { LiveSettings } from './LiveSettings.tsx';

/** The Settings tab: the loaded engine's live settings, and where the other settings are. */
export const SettingsTab = observer(function SettingsTab() {
    const isLoaded = !!server$.status.get()?.model;
    const { memory, error, unsaved, changeSettings } = useMemoryReport();
    return (
        <FlexColumn gap={14} style={{ maxWidth: 1400, margin: '0 auto' }}>
            {error && <div className="error-box">{error}</div>}
            {memory ? <LiveSettings report={memory} unsaved={unsaved} onApply={changeSettings}/>
                : <Section title={t('Live settings')}>
                    <span className="muted">{isLoaded ? t('Asking the engine for its settings…')
                        : t('No model is loaded. The settings that can change while a model runs are shown here then.',
                            'settings.no-model')}
                    </span>
                </Section>}
            <Section title={t('Other settings')}>
                <span>{t('To change other settings: on the Models tab, click Unload model, then Edit, then More '
                    + 'settings.', 'settings.other')}</span>
            </Section>

        </FlexColumn>);
});

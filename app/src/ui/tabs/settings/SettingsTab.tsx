import { observer } from '@legendapp/state/react';

import { FlexColumn, Section } from '../../common/layout.tsx';
import { useMemoryReport } from '../../data/memory-report.ts';
import { server$ } from '../../data/server.ts';
import { LiveSettings } from './LiveSettings.tsx';

/** The Settings tab: the loaded engine's live settings, and where the other settings are. */
export const SettingsTab = observer(function SettingsTab() {
    const isLoaded = !!server$.status.get()?.model;
    const { memory, error, changeSettings } = useMemoryReport();
    return (
        <FlexColumn gap={14} style={{ maxWidth: 1400, margin: '0 auto' }}>
            {error && <div className="error-box">{error}</div>}
            {memory ? <LiveSettings report={memory} onApply={changeSettings}/>
                : <Section title="Live settings">
                    <span className="muted">{isLoaded ? 'Asking the engine for its settings…'
                        : 'No model is loaded. The settings that can change while a model runs are shown here then.'}
                    </span>
                </Section>}
            <Section title="Other settings">
                <span>To change other settings: on the Models tab, click <b>Unload model</b>, then <b>Edit</b>,
                    then <b>More settings</b>.</span>
            </Section>
        </FlexColumn>);
});

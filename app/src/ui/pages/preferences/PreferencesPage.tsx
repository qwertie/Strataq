import { observer } from '@legendapp/state/react';
import { useState } from 'react';

import { LANGUAGES, type Language } from '../../../base/translation.ts';
import { Button, Select, TextField } from '../../common/fields.tsx';
import { FlexColumn, FlexRow, PageColumn, Section } from '../../common/layout.tsx';
import { getApiKey, server$, setApiKey } from '../../data/server.ts';
import { language, setLanguage, t } from '../../i18n.ts';
import { getTheme, setTheme } from '../../theme.ts';

/** The Preferences page: how this browser shows Strataq, its API key, and what Strataq is. */
export const PreferencesPage = observer(function PreferencesPage() {
    const status = server$.status.get();
    const [key, setKey] = useState(getApiKey());
    const [theme, setShownTheme] = useState(getTheme());
    return (
        <PageColumn title={t('Preferences')}>
            <Section title={t('Appearance')}>
                <div className="form-grid">
                    {/* The globe and each language's own name find it for a reader who cannot read the page */}
                    <Select label={`🌐 ${t('Language')}`} choices={LANGUAGES}
                        value={{ get: () => language, set: v => v && setLanguage(v as Language) }}/>
                    <Select label={t('Theme')} emptyLabel={t('The same as the system')}
                        choices={[['light', t('Light')], ['dark', t('Dark')]]}
                        value={{ get: () => theme, set: v => { setTheme(v); setShownTheme(v); } }}/>
                </div>
            </Section>
            <Section title={t('API key')} info={t('Only needed when this page is opened from another computer: the '
                + 'page asks for it then. It is kept in this browser. The computer that runs Strataq shows it on the '
                + 'Connect page.', 'about.api-key-help')}>
                <TextField monospace placeholder={t('(none)')} value={{ get: () => key, set: v => setKey(v ?? '') }}
                    after={<Button disabled={key === getApiKey()}
                        onClick={() => { setApiKey(key); setKey(key.trim()); }}>{t('Save')}</Button>}/>
            </Section>
            <Section title={t('About Strataq')}>
                <FlexColumn gap={6}>
                    <div>{t('Strataq runs large mixture-of-experts models on one PC with an NVIDIA or AMD GPU, '
                        + 'keeping the experts a token needs in the GPU and the rest in RAM or on the SSD.',
                    'about.intro')}{' '}{t('It is a fork of')}{' '}
                        <a href="https://github.com/Niko1221/Strata" target="_blank" rel="noreferrer">Strata</a>.</div>
                    <About label={t('User data folder:')} value={server$.userDataFolder.get()}/>
                    <About label="API:" value={status?.apiBase}/>
                    {status?.model && <About label={t('Engine:')} value={Object.entries(status.model.info)
                        .map(([k, v]) => `${k}=${v}`).join(' ')}/>}
                </FlexColumn>
            </Section>
        </PageColumn>);
});

function About(p: { label: string; value?: string }) {
    return <FlexRow className="muted"><span>{p.label}</span><code>{p.value || '–'}</code></FlexRow>;
}

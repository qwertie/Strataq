import { observable } from '@legendapp/state';
import { observer } from '@legendapp/state/react';
import { useEffect, useState } from 'react';

import { formatNumber } from '../base/format.ts';
import { LANGUAGES, type Language } from '../base/translation.ts';
import { DialogHost } from './common/Dialog.tsx';
import { Button } from './common/fields.tsx';
import { Tabs } from './common/Tabs.tsx';
import { refreshModelConfigs, server$, useStatsPolling, useStatusPolling } from './data/server.ts';
import { language, setLanguage, t } from './i18n.ts';
import { ApiKeyDialog } from './parts/ApiKeyDialog.tsx';
import { offerEngineDownloads } from './parts/offer-engine-downloads.tsx';
import { AboutTab } from './tabs/about/AboutTab.tsx';
import { ApiMonitorTab } from './tabs/api-monitor/ApiMonitorTab.tsx';
import { ChatTab } from './tabs/chat/ChatTab.tsx';
import { DownloadTab } from './tabs/download/DownloadTab.tsx';
import { ModelsTab } from './tabs/models/ModelsTab.tsx';
import { MonitorTab } from './tabs/monitor/MonitorTab.tsx';
import { getGenerationSpeed, getPrefillSpeed, getShownSpeed, sumSpeeds } from './tabs/monitor/speed-figures.ts';
import { SettingsTab } from './tabs/settings/SettingsTab.tsx';

/** The tabs of the page, by key (the URL's hash) and label. */
const TABS = [['download', t('Download')], ['models', t('Models')], ['chat', t('Chat')],
    ['monitor', t('Monitor')], ['settings', t('Settings')], ['api', t('API Monitor')], ['about', t('About')]] as const;
type TabKey = typeof TABS[number][0];

/** The tab the reader chose, kept in the URL's hash so that a reload stays on it; undefined until they choose one. */
const tab$ = observable<TabKey | undefined>(getTabFromHash());
window.addEventListener('hashchange', () => tab$.set(getTabFromHash()));
tab$.onChange(({ value }) => {
    if (value)
        history.replaceState(null, '', `#${value}`);
});

/** The whole page: a header with the tabs and the model's state, and the selected tab. */
export const App = observer(function App() {
    useStatusPolling();
    useStatsPolling();
    useEffect(() => void offerEngineDownloads(() => tab$.set('download')), []);
    const [defaultTab, setDefaultTab] = useState<TabKey>();
    useEffect(() => void findDefaultTab().then(setDefaultTab), []);
    const tab = tab$.get() ?? defaultTab;
    const [hasOpenedChat, setHasOpenedChat] = useState(false);
    useEffect(() => {
        if (tab === 'chat')
            setHasOpenedChat(true);
    }, [tab]);
    return (
        <div className="app">
            <header className="app-header">
                <h1>Strataq</h1>
                <Tabs selected={{ get: () => tab, set: key => tab$.set(key) }} tabs={TABS}/>
                <div style={{ flex: 1 }}/>
                <StatusPill/>
                <LanguagePicker/>
                <Button className="icon-button" title={t('Light or dark theme')} onClick={toggleTheme}>◐</Button>
            </header>
            <main className="app-body" style={tab === 'chat' ? { overflow: 'hidden', padding: 0 } : undefined}>
                {tab === 'models' && <ModelsTab/>}
                {tab === 'download' && <DownloadTab/>}
                {/* Leaving Chat must not dispose its controller and cancel an answer or tool call. */}
                {(tab === 'chat' || hasOpenedChat) &&
                    <div hidden={tab !== 'chat'} style={{ height: '100%' }}><ChatTab/></div>}
                {tab === 'monitor' && <MonitorTab/>}
                {tab === 'settings' && <SettingsTab/>}
                {tab === 'api' && <ApiMonitorTab/>}
                {tab === 'about' && <AboutTab/>}
            </main>
            <DialogHost/>
            <ApiKeyDialog/>
        </div>);
});

/** Shows what the server is doing: unreachable, loading, idle, or busy with the model's speed as the Monitor tab
 *  shows it: the Generation speed, or the Prompt reading speed (in italics) while a prompt is read. The speed's
 *  tooltip says what the model is doing, which the pill shows instead until there is a speed. */
const StatusPill = observer(function StatusPill() {
    const s = server$.status.get();
    if (!server$.connected.get())
        return <span className="pill pill-error">{t('Server not reachable')}</span>;
    if (!s)
        return <span className="pill">{t('Connecting…')}</span>;
    if (s.loading)
        return <span className="pill pill-busy">{t('Loading {name}…', { name: s.loading })}</span>;
    if (!s.model)
        return <span className="pill">{t('No model loaded')}</span>;
    const reading = s.active.find(r => r.state === 'reading');
    const generating = s.active.filter(r => r.state === 'generating');
    const label = reading
        ? t('Reading prompt · {n}%', { n: Math.round(100 * (reading.read ?? 0) / (reading.promptTokens || 1)) })
        : generating.length ? t('Generating') + (generating.length > 1 ? ` ×${generating.length}` : '')
        : t('Idle');
    const sums = sumSpeeds(server$.stats.get());
    const speed = reading ? getShownSpeed(slow => getPrefillSpeed(sums, slow), true)
        : generating.length ? getShownSpeed(slow => getGenerationSpeed(sums, slow), true) : undefined;
    return (
        <span className={`pill ${reading || generating.length ? 'pill-busy' : 'pill-ok'}`}>
            {s.model.modelName} · {speed == null ? label
                : <span title={label} style={reading ? { fontStyle: 'italic' } : undefined}>
                    {formatNumber(speed, reading ? 0 : 1)} t/s</span>}
        </span>);
});

/** Finds the tab to show until the reader chooses one: Download while there is no model configuration and no
 *  downloaded model, else Models (also when the list cannot be read). */
async function findDefaultTab(): Promise<TabKey> {
    try {
        await refreshModelConfigs();
    } catch {
        return 'models';
    }
    return server$.configs.get().length || server$.unconfiguredModels.get().length ? 'models' : 'download';
}

/** Chooses the page's language. A globe and each language's own name, so that a reader who cannot read the page's
 *  language still finds it. */
function LanguagePicker() {
    return (
        <label className="language-picker" title={t('Language')}>
            <span aria-hidden>🌐</span>
            <select value={language} aria-label={t('Language')} onChange={e => setLanguage(e.target.value as Language)}>
                {LANGUAGES.map(([code, name]) => <option key={code} value={code}>{name}</option>)}
            </select>
        </label>);
}

function getTabFromHash(): TabKey | undefined {
    const key = window.location.hash.slice(1);
    return TABS.find(([k]) => k === key)?.[0];
}

/** Switches between light and dark, remembering the choice. */
function toggleTheme() {
    const root = document.documentElement;
    const dark = root.dataset.theme
        ? root.dataset.theme === 'dark'
        : matchMedia('(prefers-color-scheme: dark)').matches;
    root.dataset.theme = dark ? 'light' : 'dark';
    try {
        localStorage.setItem('strataq.theme', root.dataset.theme);
    } catch { /* not kept */ }
}

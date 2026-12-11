import { observable } from '@legendapp/state';
import { observer } from '@legendapp/state/react';

import { LANGUAGES, type Language } from '../base/translation.ts';
import { DialogHost } from './common/Dialog.tsx';
import { Button } from './common/fields.tsx';
import { Tabs } from './common/Tabs.tsx';
import { server$, useStatusPolling } from './data/server.ts';
import { language, setLanguage, t } from './i18n.ts';
import { AboutTab } from './tabs/about/AboutTab.tsx';
import { ApiMonitorTab } from './tabs/api-monitor/ApiMonitorTab.tsx';
import { ChatTab } from './tabs/chat/ChatTab.tsx';
import { ModelsTab } from './tabs/models/ModelsTab.tsx';
import { MonitorTab } from './tabs/monitor/MonitorTab.tsx';

/** The tabs of the page, by key (the URL's hash) and label. */
const TABS = [['models', t('Models')], ['chat', t('Chat')], ['monitor', t('Monitor')], ['api', t('API Monitor')],
    ['about', t('About')]] as const;
type TabKey = typeof TABS[number][0];

/** The selected tab, kept in the URL's hash so that a reload stays on it. */
const tab$ = observable<TabKey>(getTabFromHash());
window.addEventListener('hashchange', () => tab$.set(getTabFromHash()));
tab$.onChange(({ value }) => history.replaceState(null, '', `#${value}`));

/** The whole page: a header with the tabs and the model's state, and the selected tab. */
export const App = observer(function App() {
    useStatusPolling();
    const tab = tab$.get();
    return (
        <div className="app">
            <header className="app-header">
                <h1>Strataq</h1>
                <Tabs selected={tab$} tabs={TABS}/>
                <div style={{ flex: 1 }}/>
                <StatusPill/>
                <LanguagePicker/>
                <Button className="icon-button" title={t('Light or dark theme')} onClick={toggleTheme}>◐</Button>
            </header>
            <main className="app-body" style={tab === 'chat' ? { overflow: 'hidden', padding: 0 } : undefined}>
                {tab === 'models' && <ModelsTab/>}
                {tab === 'chat' && <ChatTab/>}
                {tab === 'monitor' && <MonitorTab/>}
                {tab === 'api' && <ApiMonitorTab/>}
                {tab === 'about' && <AboutTab/>}
            </main>
            <DialogHost/>
        </div>);
});

/** Shows what the server is doing: unreachable, loading, idle, reading a prompt or generating. */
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
    return (
        <span className={`pill ${reading || generating.length ? 'pill-busy' : 'pill-ok'}`}>
            {s.model.modelName} · {label}
        </span>);
});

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

function getTabFromHash(): TabKey {
    const key = window.location.hash.slice(1);
    return TABS.some(([k]) => k === key) ? key as TabKey : 'models';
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

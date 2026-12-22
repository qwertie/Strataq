import { observer } from '@legendapp/state/react';
import { useEffect, useState, type ComponentType } from 'react';

import { DialogHost } from './common/Dialog.tsx';
import { Icon, type IconName } from './common/Icon.tsx';
import { defaultPage$, getShownPage, page$, type PageKey } from './data/navigation.ts';
import { refreshModelConfigs, server$, useStatusFeed } from './data/server.ts';
import { t } from './i18n.ts';
import { ActivityPage } from './pages/activity/ActivityPage.tsx';
import { ChatPage } from './pages/chat/ChatPage.tsx';
import { ConnectPage } from './pages/connect/ConnectPage.tsx';
import { ModelsPage } from './pages/models/ModelsPage.tsx';
import { PreferencesPage } from './pages/preferences/PreferencesPage.tsx';
import { TuningPage } from './pages/tuning/TuningPage.tsx';
import { ApiKeyDialog } from './parts/ApiKeyDialog.tsx';
import { EngineBar } from './parts/EngineBar.tsx';
import { offerEngineDownloads } from './parts/offer-engine-downloads.tsx';

/** The entries of the navigation rail; `pages` are the pages an entry stands for, the first of which it opens. */
const NAVIGATION: { icon: IconName; label: string; pages: PageKey[] }[] = [
    { icon: 'chat', label: t('Chat'), pages: ['chat'] },
    { icon: 'models', label: t('Models'), pages: ['models', 'get-models'] },
    { icon: 'activity', label: t('Activity'), pages: ['activity'] },
    { icon: 'tuning', label: t('Tuning'), pages: ['tuning'] },
    { icon: 'connect', label: t('Connect'), pages: ['connect'] },
    { icon: 'preferences', label: t('Preferences'), pages: ['preferences'] },
];

/** What each page shows, but the chat, which stays while other pages are shown. */
const PAGE_CONTENTS: Record<Exclude<PageKey, 'chat'>, ComponentType> = { 'models': ModelsPage, 'get-models': ModelsPage,
    'activity': ActivityPage, 'tuning': TuningPage, 'connect': ConnectPage, 'preferences': PreferencesPage };

/** The whole window: the navigation rail, the engine bar, which always tells what the model does, and a page. */
export const App = observer(function App() {
    useStatusFeed();
    useEffect(() => void offerEngineDownloads(() => page$.set('get-models')), []);
    useEffect(() => void findDefaultPage().then(page => defaultPage$.set(page)), []);
    const page = getShownPage();
    const [hasOpenedChat, setHasOpenedChat] = useState(false);
    useEffect(() => {
        if (page === 'chat')
            setHasOpenedChat(true);
    }, [page]);
    const Contents = page && page !== 'chat' ? PAGE_CONTENTS[page] : undefined;
    return (
        <div className="app">
            <nav className="rail" aria-label={t('Pages')}>
                <h1 className="brand" title="Strataq">S<span>q</span></h1>
                {NAVIGATION.map(({ icon, label, pages }) =>
                    <a key={icon} className="rail-link" href={`#${pages[0]}`}
                        aria-current={page && pages.includes(page) ? 'page' : undefined}>
                        <Icon name={icon} size={22}/>{label}
                    </a>)}
            </nav>
            <EngineBar/>
            <main className="page" hidden={!Contents}>{Contents && <Contents/>}</main>
            {/* Leaving the chat must not dispose its controller and cancel an answer or tool call. */}
            {(page === 'chat' || hasOpenedChat) &&
                <main className="page-chat" hidden={page !== 'chat'}><ChatPage/></main>}
            <DialogHost/>
            <ApiKeyDialog/>
        </div>);
});

/** Finds the page to show until the reader chooses one: the one to get models on while there is none, else the models
 *  (also when the list cannot be read). */
async function findDefaultPage(): Promise<PageKey> {
    try {
        await refreshModelConfigs();
    } catch {
        return 'models';
    }
    return server$.configs.get().length || server$.unconfiguredModels.get().length ? 'models' : 'get-models';
}

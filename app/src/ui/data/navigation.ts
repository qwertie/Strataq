import { observable } from '@legendapp/state';

/** The pages, by their key, which is also the URL's hash. */
export const PAGES = ['chat', 'models', 'get-models', 'activity', 'tuning', 'connect', 'preferences'] as const;
export type PageKey = typeof PAGES[number];

/** Hashes of the tabs before the pages, which bookmarks may still have. */
const OLD_HASHES: Record<string, PageKey> = { download: 'get-models', monitor: 'activity', api: 'activity',
    settings: 'tuning', about: 'preferences' };

/** The page the reader chose, kept in the URL's hash so that a reload stays on it; undefined until they choose one. */
export const page$ = observable<PageKey | undefined>(readHash());
window.addEventListener('hashchange', () => page$.set(readHash()));
page$.onChange(({ value }) => {
    if (value && value !== window.location.hash.slice(1))
        history.replaceState(null, '', `#${value}`);
});

/** The page to show until the reader chooses one; undefined until App has found it. */
export const defaultPage$ = observable<PageKey | undefined>();

/** Gets the page to show. */
export const getShownPage = () => page$.get() ?? defaultPage$.get();

function readHash(): PageKey | undefined {
    const hash = window.location.hash.slice(1);
    return PAGES.find(p => p === hash) ?? OLD_HASHES[hash];
}

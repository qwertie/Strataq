import { chooseLanguage, LANGUAGES, mergeCatalogs, setTranslations, type Catalog,
    type Language } from '../base/translation.ts';

export { t } from '../base/translation.ts';

/** Where the reader's choice of language is kept. */
const STORAGE_KEY = 'strataq.language';

/** The page's language: the reader's choice, else the first of the browser's languages that the page has. */
export const language: Language = readChoice() ?? chooseLanguage(navigator.languages ?? [navigator.language]);

// Every translation file of ui/locales, merged. main.tsx imports this file first, so that texts translated as the
// other modules load (setting labels, say) find the translations
setTranslations(mergeCatalogs(Object.values(import.meta.glob<Catalog>('./locales/*.json', { eager: true,
    import: 'default' }))), language);

/** Switches the page to `choice` and remembers it. The page reloads, so that every text changes at once. */
export function setLanguage(choice: Language) {
    try {
        localStorage.setItem(STORAGE_KEY, choice);
    } catch { /* not remembered */ }
    location.reload();
}

function readChoice(): Language | undefined {
    try {
        const stored = localStorage.getItem(STORAGE_KEY);
        return LANGUAGES.find(([code]) => code === stored)?.[0];
    } catch {
        return undefined;
    }
}

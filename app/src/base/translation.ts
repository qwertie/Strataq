/** The page's languages: code and name in the language itself, English first (the language of the code). */
export const LANGUAGES = [['en', 'English'], ['de', 'Deutsch'], ['es', 'Español'], ['fr', 'Français'],
    ['ja', '日本語'], ['ko', '한국어'], ['pt', 'Português'], ['ru', 'Русский'], ['zh', '中文']] as const;
export type Language = typeof LANGUAGES[number][0];

/** The page's translations: by key, or by the English text itself when there is no key, the text in each language.
 *  An entry found by key also has `en`, the English it was translated from, so that a change to the English in the
 *  code shows up as a stale translation. */
export type Catalog = Record<string, Partial<Record<Language, string>>>;

/** Values put into a text in place of `{name}`. */
export type TextValues = Record<string, string | number>;

/** The translations `t` uses and the language it gives: the page sets them as it starts (ui/i18n.ts); elsewhere
 *  (the server, tests) `t` gives the English. */
let active: { catalog: Catalog; language: Language } = { catalog: {}, language: 'en' };

/** Sets the translations and language `t` uses. */
export function setTranslations(catalog: Catalog, language: Language) {
    active = { catalog, language };
}

/** Gets an English text of the page in the page's language. `key` names the translation of a long text, which
 *  is otherwise found by its English; `values` go in place of `{name}`. The English must be written out in the
 *  call (strings joined with `+` too): `npm run i18n` finds the texts to translate in the calls. Examples:
 *
 *      t('Send')
 *      t('Ask {model} something.', { model: name })
 *      t('Each bar is a memory: ...', 'monitor.memory-help') */
export function t(english: string, key?: string): string;
export function t(english: string, values: TextValues, key?: string): string;
export function t(english: string, valuesOrKey?: TextValues | string, key?: string): string {
    return typeof valuesOrKey === 'string'
        ? translate(active.catalog, active.language, english, undefined, valuesOrKey)
        : translate(active.catalog, active.language, english, valuesOrKey, key);
}

/** Merges the translation files (`app/src/ui/locales/*.json`) into one catalog, entry by entry and language by
 *  language: an entry's languages may be spread over several files. */
export function mergeCatalogs(files: readonly Catalog[]): Catalog {
    const merged: Catalog = {};
    for (const file of files)
        for (const [id, texts] of Object.entries(file))
            merged[id] = { ...merged[id], ...texts };
    return merged;
}

/** Gets the first of the reader's `preferred` languages (BCP 47 tags such as `de-AT`, best first) that the page
 *  has, or English. */
export function chooseLanguage(preferred: readonly string[]): Language {
    for (const tag of preferred) {
        const code = tag.toLowerCase().split('-')[0];
        const found = LANGUAGES.find(([c]) => c === code);
        if (found)
            return found[0];
    }
    return 'en';
}

/** Gets `english` in `language` from `catalog`: the translation under `key` if there is one, else the one under the
 *  English text, else the English; then puts `values` in place of each `{name}`. English always comes from the code. */
export function translate(catalog: Catalog, language: Language, english: string, values?: TextValues,
    key?: string): string {
    const text = language === 'en' ? english
        : (key ? catalog[key]?.[language] : undefined) ?? catalog[english]?.[language] ?? english;
    return values ? text.replace(/\{(\w+)\}/g, (all, name: string) => String(values[name] ?? all)) : text;
}

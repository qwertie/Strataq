/** Supported built-in language codes (English first, matching Strataq's translation design). */
export const LANGUAGES = [
    ['en', 'English'], ['de', 'Deutsch'], ['es', 'Español'], ['fr', 'Français'],
    ['ja', '日本語'], ['ko', '한국어'], ['pt', 'Português'], ['ru', 'Русский'], ['zh', '中文'],
] as const;

export type Language = typeof LANGUAGES[number][0] | (string & {});

/** Translation catalog keyed by message key or English source string. */
export type Catalog = Record<string, Partial<Record<string, string>>>;

/** Interpolation values substituted for `{name}` placeholders. */
export type TextValues = Record<string, string | number>;

/** Pluggable translator function signature matching Strataq's `t()`. */
export type TranslatorFn = (english: string, values?: TextValues, key?: string) => string;

let activeCatalog: Catalog = {};
let activeLanguage: Language = 'en';
let customTranslator: TranslatorFn | undefined;

/** Sets the built-in catalog and language used by `t()`. */
export function setTranslations(catalog: Catalog, language: Language) {
    activeCatalog = catalog;
    activeLanguage = language;
}

/** Plugs a host app's translation function (e.g. Strataq's `t`) into every library component. */
export function setTranslator(fn: TranslatorFn | undefined) {
    customTranslator = fn;
}

/** Gets the active translator function, if a custom one is installed. */
export function getTranslator(): TranslatorFn | undefined {
    return customTranslator;
}

/** Gets `english` in the active language, substituting `{name}` placeholders from `values`. */
export function t(english: string, key?: string): string;
export function t(english: string, values: TextValues, key?: string): string;
export function t(english: string, valuesOrKey?: TextValues | string, key?: string): string {
    const values = typeof valuesOrKey === 'string' ? undefined : valuesOrKey;
    const resolvedKey = typeof valuesOrKey === 'string' ? valuesOrKey : key;
    if (customTranslator) {
        return customTranslator(english, values, resolvedKey);
    }
    return translate(activeCatalog, activeLanguage, english, values, resolvedKey);
}

/** Merges multiple translation catalogs entry by entry and language by language. */
export function mergeCatalogs(files: readonly Catalog[]): Catalog {
    const merged: Catalog = {};
    for (const file of files) {
        for (const [id, texts] of Object.entries(file)) {
            merged[id] = { ...merged[id], ...texts };
        }
    }
    return merged;
}

/** Picks the first language in `preferred` (BCP 47 tags) present in `LANGUAGES`, else `'en'`. */
export function chooseLanguage(preferred: readonly string[]): Language {
    for (const tag of preferred) {
        const code = tag.toLowerCase().split('-')[0];
        const found = LANGUAGES.find(([c]) => c === code);
        if (found) {
            return found[0];
        }
    }
    return 'en';
}

/** Translates `english` using `catalog` and `language`, then substitutes `{name}` values. */
export function translate(catalog: Catalog, language: Language, english: string, values?: TextValues,
    key?: string): string {
    const text = language === 'en'
        ? english
        : (key ? catalog[key]?.[language] : undefined) ?? catalog[english]?.[language] ?? english;
    return values
        ? text.replace(/\{(\w+)\}/g, (all, name: string) => String(values[name] ?? all))
        : text;
}

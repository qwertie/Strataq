/** Checks the page's translations: the texts of the `t()` calls in app/src/ui and app/src/base (in the files that
 *  import `t`) against the translation files
 *  (app/src/ui/locales/*.json, merged; src/base/translation.ts says what they hold).
 *      npm run i18n                 per language, the texts with no translation; the keyed texts translated from
 *                                   other English; and the entries no text uses
 *      npm run i18n -- --todo de    the entries German lacks or has stale, as JSON to fill in and add to a file
 *  Exits with 1 when a t() call cannot be translated: its English is not written out, or its key has two texts. */
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { parseArgs } from 'node:util';

import { LANGUAGES, mergeCatalogs, type Catalog } from '../src/base/translation.ts';
import { checkCatalog, findKeyClashes, findTexts, type PageText } from './i18n/texts.ts';

const SOURCE_FOLDER = path.resolve(import.meta.dirname, '../src');
const LOCALES_FOLDER = path.join(SOURCE_FOLDER, 'ui/locales');

const { values } = parseArgs({ options: { todo: { type: 'string' } } });
const found = ['ui', 'base'].flatMap(folder => readdirSync(path.join(SOURCE_FOLDER, folder),
    { recursive: true, withFileTypes: true }))
    .filter(e => e.isFile() && /\.tsx?$/.test(e.name))
    .map(e => path.join(e.parentPath, e.name))
    .map(file => ({ file, source: readFileSync(file, 'utf8') }))
    .filter(f => /^import \{[^}]*\bt\b[^}]*\} from /m.test(f.source))
    .map(f => findTexts(f.source, path.relative(SOURCE_FOLDER, f.file).replaceAll('\\', '/')));
const texts = found.flatMap(f => f.texts);
const problems = [...found.flatMap(f => f.problems), ...findKeyClashes(texts)];
const catalog = mergeCatalogs(existsSync(LOCALES_FOLDER) ? readdirSync(LOCALES_FOLDER).filter(f => f.endsWith('.json'))
    .map(f => JSON.parse(readFileSync(path.join(LOCALES_FOLDER, f), 'utf8')) as Catalog) : []);
const check = checkCatalog(texts, catalog);

if (values.todo) {
    const language = LANGUAGES.find(([code]) => code === values.todo)?.[0];
    if (!language)
        throw new Error(`There is no language ${values.todo}; the languages are ${LANGUAGES.map(([c]) => c)}.`);
    const todo: Catalog = {};
    for (const text of [...check.missing[language] ?? [], ...check.stale])
        todo[text.key ?? text.english] = { ...catalog[text.key ?? text.english], ...text.key && { en: text.english } };
    console.log(JSON.stringify(todo, undefined, 4));
} else {
    console.log(`${new Set(texts.map(x => x.key ?? x.english)).size} texts in ${texts.length} t() calls`);
    for (const [language, name] of LANGUAGES.slice(1))
        console.log(`${name} (${language}): ${countTexts(check.missing[language] ?? [])} without a translation`);
    for (const text of check.stale)
        console.log(`stale: ${text.key} (${text.at}) was translated from other English`);
    for (const id of check.unused)
        console.log(`unused: ${id}`);
}
for (const problem of problems)
    console.error(problem);
process.exitCode = problems.length ? 1 : 0;

function countTexts(list: readonly PageText[]) {
    return new Set(list.map(x => x.key ?? x.english)).size;
}

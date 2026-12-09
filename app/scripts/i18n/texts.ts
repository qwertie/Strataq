import ts from 'typescript';

import { LANGUAGES, type Catalog, type Language } from '../../src/base/translation.ts';

/** A text of the page: the English the code gives `t()`, the key that names its translation if it has one, and where
 *  the call is ("file:line"). */
export interface PageText {
    english: string;
    key?: string;
    at: string;
}

/** What a catalog lacks for the page's texts: per language, the texts with no translation (`missing`); the keyed
 *  texts whose entry was translated from other English, or says not from which (`stale`); and the catalog's
 *  entries that no text uses (`unused`). */
export interface CatalogCheck {
    missing: Partial<Record<Language, PageText[]>>;
    stale: PageText[];
    unused: string[];
}

/** Finds the `t(...)` calls of a source file and their texts. A call whose English is not written out (a variable,
 *  a template with values) cannot be translated, and is listed in `problems`, as is a key given two English texts. */
export function findTexts(source: string, fileName: string): { texts: PageText[]; problems: string[] } {
    const file = ts.createSourceFile(fileName, source, ts.ScriptTarget.Latest, true,
        fileName.endsWith('x') ? ts.ScriptKind.TSX : ts.ScriptKind.TS);
    const texts: PageText[] = [], problems: string[] = [];
    visit(file);
    return { texts, problems };

    function visit(node: ts.Node) {
        if (ts.isCallExpression(node) && ts.isIdentifier(node.expression) && node.expression.text === 't'
            && node.arguments.length) {
            const at = `${fileName}:${file.getLineAndCharacterOfPosition(node.getStart()).line + 1}`;
            const english = readText(node.arguments[0]);
            const [second, third] = node.arguments.slice(1).map(readText);
            if (english == null)
                problems.push(`${at}: the English of t() must be written out as text`);
            else
                texts.push({ english, at, ...(second ?? third) != null && { key: second ?? third } });
        }
        ts.forEachChild(node, visit);
    }
}

/** Compares the page's `texts` with `catalog` (see CatalogCheck). */
export function checkCatalog(texts: readonly PageText[], catalog: Catalog): CatalogCheck {
    const check: CatalogCheck = { missing: {}, stale: [], unused: [] };
    for (const text of texts) {
        const entry = catalog[text.key ?? text.english];
        for (const [language] of LANGUAGES.slice(1))
            if (!entry?.[language] && !catalog[text.english]?.[language])
                (check.missing[language] ??= []).push(text);
        if (text.key && entry && entry.en !== text.english)
            check.stale.push(text);
    }
    const used = new Set(texts.map(x => x.key ?? x.english));
    check.unused = Object.keys(catalog).filter(id => !used.has(id));
    return check;
}

/** Finds the keys that `texts` give different English. */
export function findKeyClashes(texts: readonly PageText[]): string[] {
    const english = new Map<string, PageText>();
    return texts.filter(x => x.key).flatMap(x => {
        const first = english.get(x.key!);
        english.set(x.key!, first ?? x);
        return first && first.english !== x.english
            ? [`${x.at}: key ${x.key} has other English at ${first.at}`] : [];
    });
}

/** Gets the text a `t()` argument writes out: a string, or strings joined with `+`; undefined for anything else. */
function readText(node: ts.Expression): string | undefined {
    if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node))
        return node.text;
    if (ts.isParenthesizedExpression(node))
        return readText(node.expression);
    if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.PlusToken) {
        const left = readText(node.left), right = readText(node.right);
        return left != null && right != null ? left + right : undefined;
    }
    return undefined;
}

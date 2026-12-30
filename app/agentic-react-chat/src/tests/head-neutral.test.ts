// @vitest-environment node
import { readdirSync, readFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

import ts from 'typescript';
import { describe, expect, it } from 'vitest';

// ARC must render on every Hydral head, including React Native, which cannot render HTML
// elements such as <div>. So components render widgets from the registries (c.Div, m.Span,
// m.Button...), and HTML elements may appear only where they are rendered on HTML heads alone:
// inside <c.Html> (whose `fallback` other heads show), or inside a function or component whose
// name ends with `Html`, which by convention is rendered only inside <c.Html>.

/** Files that still render HTML elements outside <c.Html>, while ARC moves onto Hydral. Remove a
 *  file from this list once it is head-neutral; the list must end up empty. */
const NOT_YET_HEAD_NEUTRAL = new Set<string>([
]);

const srcFolder = fileURLToPath(new URL('..', import.meta.url));

describe('head neutrality', () => {
    const files = listTsxFiles(srcFolder);
    // testpack runs the tests against the packed library, without its sources
    it.skipIf(files.length > 0)('needs the library sources', () => {});
    it.each(files)('%s renders HTML elements only inside <c.Html>', file => {
        const offenses = findHtmlElementsOutsideHtmlBlocks(join(srcFolder, file));
        if (NOT_YET_HEAD_NEUTRAL.has(file)) {
            expect(offenses.length, `${file} is head-neutral now: remove it from NOT_YET_HEAD_NEUTRAL`)
                .toBeGreaterThan(0);
        } else {
            expect(offenses).toEqual([]);
        }
    });
});

function listTsxFiles(folder: string): string[] {
    return readdirSync(folder, { recursive: true, encoding: 'utf8' })
        .filter(file => file.endsWith('.tsx') && !file.startsWith('tests'))
        .map(file => relative(srcFolder, join(folder, file)).replaceAll('\\', '/'))
        .sort();
}

/** Lists `line: <tag>` for each intrinsic JSX element that is not inside <c.Html> or a function
 *  whose name ends with `Html`. */
function findHtmlElementsOutsideHtmlBlocks(path: string): string[] {
    const source = ts.createSourceFile(path, readFileSync(path, 'utf8'), ts.ScriptTarget.Latest, true,
        ts.ScriptKind.TSX);
    const offenses: string[] = [];
    visit(source, false);
    return offenses;

    function visit(node: ts.Node, allowed: boolean): void {
        let allowedHere = allowed || isHtmlOnlyFunction(node);
        if (ts.isJsxElement(node) && node.openingElement.tagName.getText(source) === 'c.Html') {
            allowedHere = true;
        }
        const tag = ts.isJsxElement(node) ? node.openingElement.tagName
            : ts.isJsxSelfClosingElement(node) ? node.tagName : undefined;
        if (tag && !allowedHere && ts.isIdentifier(tag) && /^[a-z]/.test(tag.text)) {
            const { line } = source.getLineAndCharacterOfPosition(tag.getStart(source));
            offenses.push(`${line + 1}: <${tag.text}>`);
        }
        ts.forEachChild(node, child => visit(child, allowedHere));
    }

    function isHtmlOnlyFunction(node: ts.Node): boolean {
        const name = ts.isFunctionDeclaration(node) || ts.isFunctionExpression(node) ? node.name?.text
            : ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) ? node.name.text
            : undefined;
        return !!name && name.endsWith('Html');
    }
}

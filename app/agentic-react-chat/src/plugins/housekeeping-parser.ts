import { Marked } from 'marked';

import type { HousekeepingKind, HousekeepingTriggers } from './housekeeping-triggers.js';

/** A housekeeping line: a bullet, a trigger and a colon, then quotes of earlier text, e.g.
 *  `- Outdated: "The cleanup fails...." (fixed in a1b2c3)`. */
export interface HousekeepingLine {
    kind: HousekeepingKind;
    /** The trigger as written, e.g. `Waiting on you`. */
    trigger: string;
    /** The range of the line, without its newline, in the text parsed. */
    start: number;
    end: number;
    quotes: HousekeepingQuote[];
}

/** A quote of earlier text in a `HousekeepingLine`. */
export interface HousekeepingQuote {
    /** What's quoted, without its quote marks and escapes, maybe with ellipses
     *  (`splitEllipses`). */
    text: string;
    /** The range of the quote, with its quote marks (and its replacement), in the text parsed. */
    start: number;
    end: number;
    /** What to show instead of the quoted text, written after it as `=> "new text"`. */
    replacement?: string;
}

/** How far an ellipsis in a quote reaches: `...` to the end of the sentence, `....` of the
 *  paragraph, and `.....` of the block (the list, table, code block or text). */
export type EllipsisScope = 'sentence' | 'paragraph' | 'block';

/** A quote split at its ellipses (`splitEllipses`). */
export interface EllipsisSplit {
    /** The quoted pieces of text, at least one. */
    fragments: string[];
    /** How far the gap between each fragment and the next may reach. */
    gaps: EllipsisScope[];
    /** How far the quoted text extends after the last fragment, if it ends with an ellipsis. */
    tail?: EllipsisScope;
}

/** The closing quote mark of each opening quote mark. */
const QUOTE_PAIRS: Readonly<Record<string, string>> = {
    '"': '"', "'": "'", '“': '”', '‘': '’', '„': '“', '«': '»', '「': '」', '『': '』',
};
const BULLET_LINE_RE = /^[ \t]*(?:[-*+•]|\d{1,3}[.)])[ \t]+(.*)$/gm;
const COLON_RE = /[:：]/;
const ARROW_RE = /^\s*=>\s*/;
const ELLIPSIS_RE = /(?:\.{3,}|…[.…]*)/g;
const WORD_CHAR_RE = /[\p{L}\p{N}]/u;
const codeLexer = new Marked();

/** Makes the lookup table of `parseHousekeepingLines`: the kind of each trigger, by its
 *  lowercase form, in all languages. */
export function makeTriggerKinds(
    triggers: Readonly<Record<string, HousekeepingTriggers>>,
): ReadonlyMap<string, HousekeepingKind> {
    const kinds = new Map<string, HousekeepingKind>();
    for (const language of Object.values(triggers)) {
        for (const [kind, words] of Object.entries(language) as [HousekeepingKind, readonly string[]][]) {
            for (const word of words) {
                kinds.set(normalizeTrigger(word), kind);
            }
        }
    }
    return kinds;
}

/** Finds the housekeeping lines of `text`: bulleted lines that start with a trigger of
 *  `triggerKinds` and a colon (bold or not), followed by quotes in any of these forms, separated
 *  by commas:
 *
 *      "quoted"                    a quote first
 *      prefix: "quoted" suffix     a quote after a colon
 *      prefix("quoted" suffix)     a quote in parentheses
 *      prefix^["quoted" suffix]    a quote in an inline footnote
 *
 *  Quotes start with `"`, `'` or a typographic quote mark; a doubled quote mark inside stands for
 *  one. A quote followed by `=> "new text"` is replaced by the new text. Lines without quotes are
 *  ignored. */
export function parseHousekeepingLines(
    text: string,
    triggerKinds: ReadonlyMap<string, HousekeepingKind>,
): HousekeepingLine[] {
    const lines: HousekeepingLine[] = [];
    const codeRanges = findCodeRanges(text);
    for (const match of text.matchAll(BULLET_LINE_RE)) {
        if (codeRanges.some(range => range.start <= match.index && match.index < range.end)) {
            continue;
        }
        const body = match[1];
        const bodyStart = match.index + match[0].length - body.length;
        const colon = COLON_RE.exec(body);
        const trigger = colon ? body.slice(0, colon.index).replace(/[*_]/g, '').trim() : '';
        const kind = trigger ? triggerKinds.get(normalizeTrigger(trigger)) : undefined;
        if (!colon || !kind) {
            continue;
        }
        const restStart = colon.index + 1;
        const quotes = findQuotes(body.slice(restStart).replace(/^[*_]{1,2}/, markers => ' '.repeat(markers.length)),
            bodyStart + restStart);
        if (quotes.length > 0) {
            lines.push({ kind, trigger, start: match.index, end: match.index + match[0].length, quotes });
        }
    }
    return lines;
}

/** Splits a quote at its ellipses (`...`, `....`, `.....`, or `…` counted as three dots); one at
 *  the start is ignored. */
export function splitEllipses(quote: string): EllipsisSplit {
    const fragments: string[] = [];
    const scopes: EllipsisScope[] = [];
    let last = 0;
    for (const match of quote.matchAll(ELLIPSIS_RE)) {
        const fragment = quote.slice(last, match.index).trim();
        if (fragment) {
            fragments.push(fragment);
            scopes.push(getEllipsisScope(match[0]));
        }
        last = match.index + match[0].length;
    }
    const rest = quote.slice(last).trim();
    if (rest) {
        fragments.push(rest);
        return { fragments, gaps: scopes, tail: undefined };
    }
    return fragments.length > 0
        ? { fragments, gaps: scopes.slice(0, -1), tail: scopes.at(-1) }
        : { fragments: [quote], gaps: [], tail: undefined };
}

/** Finds the quotes in `rest`, the text after a trigger's colon, which starts at `base`. */
function findQuotes(rest: string, base: number): HousekeepingQuote[] {
    const quotes: HousekeepingQuote[] = [];
    let isItemStart = true;
    let depth = 0;
    let i = 0;
    while (i < rest.length) {
        const char = rest[i];
        const quote = QUOTE_PAIRS[char] !== undefined && (isItemStart || isQuotePlace(rest, i))
            ? readQuote(rest, i)
            : undefined;
        if (quote) {
            let end = quote.end;
            const arrow = ARROW_RE.exec(rest.slice(end));
            const replacement = arrow ? readQuote(rest, end + arrow[0].length) : undefined;
            if (replacement) {
                end = replacement.end;
            }
            if (quote.text.trim()) {
                quotes.push({ text: quote.text, start: base + i, end: base + end, replacement: replacement?.text });
            }
            isItemStart = false;
            i = end;
            continue;
        }
        if (char === '`') {
            const close = rest.indexOf('`', i + 1);
            i = close < 0 ? rest.length : close + 1;
            isItemStart = false;
            continue;
        }
        if (char === '[' || char === '(') {
            depth++;
        } else if (char === ']' || char === ')') {
            depth = Math.max(0, depth - 1);
        } else if (char === ',' && depth === 0) {
            isItemStart = true;
            i++;
            continue;
        }
        if (!/\s/.test(char)) {
            isItemStart = false;
        }
        i++;
    }
    return quotes;
}

/** Whether a quote can start at `i`: after `(`, `^[` or a colon. */
function isQuotePlace(text: string, i: number): boolean {
    let j = i - 1;
    while (j >= 0 && /\s/.test(text[j])) {
        j--;
    }
    return text[j] === '(' || (text[j] === '[' && text[j - 1] === '^') || COLON_RE.test(text[j] ?? '');
}

/** Reads the quote that starts at `start`, if it ends. A doubled closing mark inside stands for
 *  one, and a `'` between letters is an apostrophe. */
function readQuote(text: string, start: number): { text: string; end: number } | undefined {
    const close = QUOTE_PAIRS[text[start]];
    if (close === undefined) {
        return undefined;
    }
    let out = '';
    for (let j = start + 1; j < text.length; j++) {
        const char = text[j];
        if (char !== close) {
            out += char;
        } else if (text[j + 1] === close) {
            out += char;
            j++;
        } else if (close === "'" && WORD_CHAR_RE.test(text[j - 1] ?? '') && WORD_CHAR_RE.test(text[j + 1] ?? '')) {
            out += char;
        } else {
            return { text: out, end: j + 1 };
        }
    }
    return undefined;
}

function getEllipsisScope(ellipsis: string): EllipsisScope {
    const dots = ellipsis.replace(/…/g, '...').length;
    return dots >= 5 ? 'block' : dots === 4 ? 'paragraph' : 'sentence';
}

function normalizeTrigger(trigger: string): string {
    return trigger.toLowerCase().replace(/\s+/g, ' ').trim();
}

/** Finds the code blocks of `text`, whose examples of housekeeping lines aren't instructions. */
function findCodeRanges(text: string): { start: number; end: number }[] {
    // The lexer turns `\r\n` into `\n`, so offsets in its tokens skip each `\r`
    const crs = Array.from(text.matchAll(/\r\n/g), (match, i) => match.index - i);
    const ranges: { start: number; end: number }[] = [];
    let offset = 0;
    for (const token of codeLexer.lexer(text)) {
        if (token.type === 'code') {
            ranges.push({ start: toTextOffset(offset), end: toTextOffset(offset + token.raw.length) });
        }
        offset += token.raw.length;
    }
    return ranges;

    function toTextOffset(lexed: number): number {
        return lexed + crs.filter(cr => cr < lexed).length;
    }
}

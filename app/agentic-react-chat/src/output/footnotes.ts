import type { Token, TokenizerExtension, TokenizerThis } from 'marked';

/** A footnote definition, `[^label]: note`, whose later lines are indented. */
export type FootnoteDefToken = { type: 'footnoteDef'; raw: string; label: string; tokens: Token[] };
/** A reference to a footnote definition, `[^label]`. */
export type FootnoteRefToken = { type: 'footnoteRef'; raw: string; label: string };
/** A footnote written where it is referenced, `^[note]`. */
export type InlineFootnoteToken = { type: 'inlineFootnote'; raw: string; tokens: Token[] };

/** A token made by `FOOTNOTE_EXTENSIONS`. */
export type FootnoteToken = FootnoteDefToken | FootnoteRefToken | InlineFootnoteToken;

/** The `type`s of `FootnoteToken`s. */
export const FOOTNOTE_TOKEN_TYPES: readonly FootnoteToken['type'][] = ['footnoteDef', 'footnoteRef', 'inlineFootnote'];

const DEF_START_RE = /^ {0,3}\[\^[^\]\s]+\]:/m;
/** A definition's first line, then its indented lines, which may follow blank lines. */
const DEF_RE = /^ {0,3}\[\^([^\]\s]+)\]:[ \t]*([^\n]*(?:\n|$)(?:(?:[ \t]*\n)*(?: {2,}|\t)[^\n]*(?:\n|$))*)/;
const REF_RE = /^\[\^([^\]\s]+)\]/;

/** `marked` extensions for Markdown-extension footnotes (as in GFM and Pandoc): definitions,
 *  references and inline notes. */
export const FOOTNOTE_EXTENSIONS: TokenizerExtension[] = [
    {
        name: 'footnoteDef',
        level: 'block',
        start: src => DEF_START_RE.exec(src)?.index,
        tokenizer(this: TokenizerThis, src: string) {
            const match = DEF_RE.exec(src);
            if (match) {
                const body = match[2].replace(/^(?: {1,4}|\t)/gm, '');
                const token: FootnoteDefToken = {
                    type: 'footnoteDef', raw: match[0], label: match[1], tokens: this.lexer.blockTokens(body, []),
                };
                return token;
            }
            return undefined;
        },
    },
    {
        name: 'footnoteRef',
        level: 'inline',
        start: src => src.indexOf('[^'),
        tokenizer(src: string) {
            const match = REF_RE.exec(src);
            if (match) {
                const token: FootnoteRefToken = { type: 'footnoteRef', raw: match[0], label: match[1] };
                return token;
            }
            return undefined;
        },
    },
    {
        name: 'inlineFootnote',
        level: 'inline',
        start: src => src.indexOf('^['),
        tokenizer(this: TokenizerThis, src: string) {
            const end = src.startsWith('^[') ? findClosingBracket(src, 1) : -1;
            if (end >= 0) {
                const token: InlineFootnoteToken = {
                    type: 'inlineFootnote',
                    raw: src.slice(0, end + 1),
                    tokens: this.lexer.inlineTokens(src.slice(2, end)),
                };
                return token;
            }
            return undefined;
        },
    },
];

/** Finds the `]` that closes the `[` at `open`, skipping nested brackets, escapes and code spans;
 *  -1 if none. */
function findClosingBracket(src: string, open: number): number {
    let depth = 0;
    for (let i = open; i < src.length; i++) {
        if (src[i] === '\\') {
            i++;
        } else if (src[i] === '`') {
            i = findCodeSpanEnd(src, i);
        } else if (src[i] === '[') {
            depth++;
        } else if (src[i] === ']' && --depth === 0) {
            return i;
        }
    }
    return -1;
}

/** Returns the index of the last backtick of the code span starting at `start`, or of the opening
 *  backticks if they're never closed. */
function findCodeSpanEnd(src: string, start: number): number {
    const fence = /^`+/.exec(src.slice(start))![0];
    const close = new RegExp(`(?<!\`)${fence}(?!\`)`, 'g');
    close.lastIndex = start + fence.length;
    const match = close.exec(src);
    return (match ? match.index : start) + fence.length - 1;
}

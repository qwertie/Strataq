/** A word of a text, normalized for comparing (lowercase, inner punctuation removed), and where
 *  it is in the text. */
export interface IndexedWord {
    norm: string;
    start: number;
    end: number;
}

const WORD_RE = /[\p{L}\p{N}]+(?:['’_-][\p{L}\p{N}]+)*/gu;
const NON_WORD_RE = /[^\p{L}\p{N}]+/gu;

/** Splits `text` into words of letters and digits (keeping inner apostrophes, hyphens and
 *  underscores, as in "don't"), so that texts can be compared regardless of punctuation and
 *  Markdown syntax. */
export function extractWords(text: string): IndexedWord[] {
    const out: IndexedWord[] = [];
    for (const match of text.matchAll(WORD_RE)) {
        const norm = match[0].toLowerCase().replace(NON_WORD_RE, '');
        if (norm.length > 0) {
            out.push({ norm, start: match.index, end: match.index + match[0].length });
        }
    }
    return out;
}

/** Text normalized for loose matching, and the offset in the original text of each character. */
export interface LooseText {
    text: string;
    offsets: number[];
}

/** Characters that loose matching skips: Markdown markers and escapes. */
const SKIPPED_CHARS = '`*_~\\';
const QUOTE_CHARS: Readonly<Record<string, string>> = { '‘': "'", '’': "'", '‚': "'", '“': '"', '”': '"', '„': '"' };

/** Normalizes `text` for loose matching: lowercase, spacing collapsed to single spaces, quotes
 *  straightened, and Markdown markers removed. */
export function makeLooseText(text: string): LooseText {
    let out = '';
    const offsets: number[] = [];
    for (let i = 0; i < text.length; i++) {
        const char = text[i];
        if (SKIPPED_CHARS.includes(char)) {
            continue;
        }
        if (/\s/.test(char)) {
            if (out.length > 0 && !out.endsWith(' ')) {
                out += ' ';
                offsets.push(i);
            }
            continue;
        }
        const lower = (QUOTE_CHARS[char] ?? char).toLowerCase();
        out += lower;
        for (let k = 0; k < lower.length; k++) {
            offsets.push(i);
        }
    }
    return { text: out, offsets };
}

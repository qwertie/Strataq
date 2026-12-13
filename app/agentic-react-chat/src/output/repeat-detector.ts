import { t } from '../i18n.js';
import type { PostProcessSpan, TextPostProcessor } from '../types.js';

/** Configuration options for `makeRepeatDetector`. */
export interface RepeatDetectorOptions {
    /** Minimum consecutive matching words required to flag a repeat (default: 7). */
    minWords?: number;
    /** Minimum character length of the matched span in original text (default: 35). */
    minChars?: number;
    /** CSS class applied to matched repeat spans (default: `'arc-repeat'`). */
    className?: string;
}

interface IndexedWord {
    norm: string;
    start: number;
    end: number;
}

type PriorTurns = readonly { id: string; index: number; content: string }[];

const WORD_RE = /[\p{L}\p{N}]+(?:['’_-][\p{L}\p{N}]+)*/gu;
const NON_WORD_RE = /[^\p{L}\p{N}]+/gu;

/** Creates a fast O(words) k-word shingle post-processor that marks text repeated from earlier
 *  assistant turns in the same thread. */
export function makeRepeatDetector(options: RepeatDetectorOptions = {}): TextPostProcessor {
    const minWords = Math.max(1, options.minWords ?? 7);
    const minChars = Math.max(1, options.minChars ?? 35);
    const className = options.className ?? 'arc-repeat';
    const indexCache = new WeakMap<PriorTurns, Map<string, number>>();

    return {
        id: 'repeat-detector',
        process(ctx): PostProcessSpan[] {
            if (ctx.priorAssistantTurns.length === 0 || ctx.text.length < minChars) {
                return [];
            }
            const words = extractWords(ctx.text);
            if (words.length < minWords) {
                return [];
            }
            const shingles = getShingleIndex(ctx.priorAssistantTurns, minWords, indexCache);
            if (shingles.size === 0) {
                return [];
            }
            return findRepeatSpans(words, shingles, minWords, minChars, className);
        },
    };
}

function getShingleIndex(
    priorTurns: PriorTurns,
    k: number,
    cache: WeakMap<PriorTurns, Map<string, number>>,
): Map<string, number> {
    const cached = cache.get(priorTurns);
    if (cached) {
        return cached;
    }
    const index = new Map<string, number>();
    for (const turn of priorTurns) {
        const words = extractWords(turn.content);
        if (words.length < k) {
            continue;
        }
        for (let i = 0; i <= words.length - k; i++) {
            const key = buildShingleKey(words, i, k);
            const existing = index.get(key);
            if (existing === undefined || turn.index < existing) {
                index.set(key, turn.index);
            }
        }
    }
    cache.set(priorTurns, index);
    return index;
}

function findRepeatSpans(
    words: readonly IndexedWord[],
    shingles: ReadonlyMap<string, number>,
    k: number,
    minChars: number,
    className: string,
): PostProcessSpan[] {
    const spans: PostProcessSpan[] = [];
    const maxStart = words.length - k;
    let i = 0;

    while (i <= maxStart) {
        const firstTurn = shingles.get(buildShingleKey(words, i, k));
        if (firstTurn === undefined) {
            i++;
            continue;
        }
        let earliestTurn = firstTurn;
        let endWord = i + k - 1;
        let next = i + 1;
        while (next <= maxStart) {
            const nextTurn = shingles.get(buildShingleKey(words, next, k));
            if (nextTurn === undefined) {
                break;
            }
            if (nextTurn < earliestTurn) {
                earliestTurn = nextTurn;
            }
            endWord = next + k - 1;
            next++;
        }

        const start = words[i].start;
        const end = words[endWord].end;
        if (end - start >= minChars) {
            spans.push({
                start,
                end,
                className,
                title: t('Repeated from turn {n}', { n: earliestTurn + 1 }),
                kind: 'repeat',
            });
            i = endWord + 1;
        } else {
            i = next;
        }
    }
    return spans;
}

function extractWords(text: string): IndexedWord[] {
    const out: IndexedWord[] = [];
    WORD_RE.lastIndex = 0;
    let match = WORD_RE.exec(text);
    while (match !== null) {
        const norm = match[0].toLowerCase().replace(NON_WORD_RE, '');
        if (norm.length > 0) {
            out.push({ norm, start: match.index, end: match.index + match[0].length });
        }
        match = WORD_RE.exec(text);
    }
    return out;
}

function buildShingleKey(words: readonly IndexedWord[], start: number, count: number): string {
    let key = words[start].norm;
    for (let i = 1; i < count; i++) {
        key += ' ' + words[start + i].norm;
    }
    return key;
}

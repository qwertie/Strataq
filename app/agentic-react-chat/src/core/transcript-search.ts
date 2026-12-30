import { getTurnText } from '../turns.js';
import type { ChatTurn } from '../types.js';
import { extractWords, makeLooseText, type IndexedWord, type LooseText } from '../words.js';

/** A range of a turn's text (`getTurnText`) that a search found. */
export interface TranscriptMatch {
    turnId: string;
    /** The index of the turn among the turns searched. */
    turnIndex: number;
    start: number;
    end: number;
    /** Whether it matched exactly, rather than loosely (see `findInTranscript`). */
    isExact: boolean;
}

/** Where `findInTranscript` and `findClosestInTranscript` search. */
export interface TranscriptSearchOptions {
    /** Searches only the text before this offset of a turn's text (default: all of it). */
    before?: { turnIndex: number; offset: number };
    /** The roles of the turns to search (default: all). */
    roles?: readonly ChatTurn['role'][];
    /** Whether to skip a match, e.g. in a part of a turn that only quotes earlier text. */
    isExcluded?(turn: ChatTurn, start: number, end: number): boolean;
    /** How `findInTranscript` matches: exactly, loosely (which finds the exact matches too), or
     *  loosely only if nothing matches exactly (the default). */
    matching?: 'exact' | 'loose' | 'exact-first';
}

/** Punctuation that ends a sentence or a line, which a closest match doesn't extend across. */
const SENTENCE_BREAK_RE = /[.!?:;\n]/;

/** The loose text and the words of each turn, by its parts (which are replaced when they change). */
const looseTexts = new WeakMap<ChatTurn['parts'], LooseText>();
const turnWords = new WeakMap<ChatTurn['parts'], IndexedWord[]>();

/** Finds every occurrence of `needle` in the text of `turns` (not their reasoning or tool calls),
 *  in order. If there are no exact matches, it matches loosely (unless `options.matching` says
 *  otherwise): ignoring case, spacing, curly vs straight quotes and Markdown markers
 *  (`` ` * _ ~ \ ``). */
export function findInTranscript(
    turns: readonly ChatTurn[],
    needle: string,
    options: TranscriptSearchOptions = {},
): TranscriptMatch[] {
    const matching = options.matching ?? 'exact-first';
    const exact = matching === 'loose' ? [] : findMatches(true);
    return exact.length > 0 || matching === 'exact' ? exact : findMatches(false);

    function findMatches(isExact: boolean): TranscriptMatch[] {
        const matches: TranscriptMatch[] = [];
        for (const { turn, turnIndex, limit } of findSearchedTurns(turns, options)) {
            for (const range of findAll(turn, needle, limit, isExact)) {
                if (!options.isExcluded?.(turn, range.start, range.end)) {
                    matches.push({ turnId: turn.id, turnIndex, ...range, isExact });
                }
            }
        }
        return matches;
    }
}

/** Finds `needle` in `text` between offsets `from` and `to`, exactly if possible, or else
 *  loosely (see `findInTranscript`). */
export function findInText(
    text: string,
    needle: string,
    from: number,
    to: number,
): { start: number; end: number; isExact: boolean } | undefined {
    const exact = text.slice(0, to).indexOf(needle, from);
    if (exact >= 0 && needle) {
        return { start: exact, end: exact + needle.length, isExact: true };
    }
    const loose = makeLooseText(text);
    const looseNeedle = makeLooseText(needle).text.trim();
    let index = looseNeedle ? loose.text.indexOf(looseNeedle) : -1;
    while (index >= 0) {
        const start = loose.offsets[index];
        const end = loose.offsets[index + looseNeedle.length - 1] + 1;
        if (start >= from && end <= to) {
            return { start, end, isExact: false };
        }
        if (start >= to) {
            break;
        }
        index = loose.text.indexOf(looseNeedle, index + 1);
    }
    return undefined;
}

/** Finds the text most like `needle`, e.g. to suggest when `findInTranscript` finds nothing: the
 *  stretch of as many words that shares the most words with it (at least half), the latest if
 *  several do, trimmed to the shared words and then extended within its sentence by as many words
 *  as `needle` has around them. */
export function findClosestInTranscript(
    turns: readonly ChatTurn[],
    needle: string,
    options: TranscriptSearchOptions = {},
): TranscriptMatch | undefined {
    const wanted = extractWords(needle).map(word => word.norm);
    if (wanted.length < 2) {
        return undefined;
    }
    let best: { score: number; match: TranscriptMatch } | undefined;
    for (const { turn, turnIndex, limit } of findSearchedTurns(turns, options)) {
        const words = getWords(turn).filter(word => word.end <= limit);
        const counts = countWords(wanted);
        let score = 0;
        for (let i = 0; i < words.length; i++) {
            score += take(counts, words[i].norm);
            if (i >= wanted.length) {
                score -= give(counts, words[i - wanted.length].norm);
            }
            const first = Math.max(0, i - wanted.length + 1);
            if (score >= (best?.score ?? wanted.length / 2) && (i + 1 >= wanted.length || i === words.length - 1)) {
                const range = findClosestRange(getTurnText(turn), words, wanted, first);
                if (!options.isExcluded?.(turn, range.start, range.end)) {
                    best = { score, match: { turnId: turn.id, turnIndex, ...range, isExact: false } };
                }
            }
        }
    }
    return best?.match;
}

/** Trims a closest-match window to shared words, then restores the quote's surrounding words. */
function findClosestRange(
    text: string,
    words: readonly IndexedWord[],
    wanted: readonly string[],
    first: number,
): { start: number; end: number } {
    const window = words.slice(first, first + wanted.length);
    const firstShared = window.findIndex(word => wanted.includes(word.norm));
    const lastShared = window.findLastIndex(word => wanted.includes(word.norm));
    let start = first + firstShared;
    let end = first + lastShared;
    const before = wanted.indexOf(window[firstShared].norm);
    const after = wanted.length - 1 - wanted.lastIndexOf(window[lastShared].norm);
    for (let i = 0; i < before && start > 0 && !isSentenceBreak(words[start - 1], words[start]); i++) {
        start--;
    }
    for (let i = 0; i < after && end + 1 < words.length && !isSentenceBreak(words[end], words[end + 1]); i++) {
        end++;
    }
    return { start: words[start].start, end: words[end].end };

    function isSentenceBreak(left: IndexedWord, right: IndexedWord) {
        return SENTENCE_BREAK_RE.test(text.slice(left.end, right.start));
    }
}

/** Finds the turns to search, and the offset in each up to which to search it. */
function* findSearchedTurns(
    turns: readonly ChatTurn[],
    options: TranscriptSearchOptions,
): Generator<{ turn: ChatTurn; turnIndex: number; limit: number }> {
    const lastIndex = options.before ? Math.min(options.before.turnIndex, turns.length - 1) : turns.length - 1;
    for (let turnIndex = 0; turnIndex <= lastIndex; turnIndex++) {
        const turn = turns[turnIndex];
        if (!options.roles || options.roles.includes(turn.role)) {
            const limit = turnIndex === options.before?.turnIndex ? options.before.offset : getTurnText(turn).length;
            yield { turn, turnIndex, limit };
        }
    }
}

function findAll(turn: ChatTurn, needle: string, limit: number, isExact: boolean): { start: number; end: number }[] {
    const found: { start: number; end: number }[] = [];
    let from = 0;
    let match = findIn(turn, needle, from, limit, isExact);
    while (match) {
        found.push(match);
        from = match.start + 1;
        match = findIn(turn, needle, from, limit, isExact);
    }
    return found;
}

function findIn(
    turn: ChatTurn,
    needle: string,
    from: number,
    limit: number,
    isExact: boolean,
): { start: number; end: number } | undefined {
    if (isExact) {
        const index = needle ? getTurnText(turn).indexOf(needle, from) : -1;
        return index >= 0 && index + needle.length <= limit ? { start: index, end: index + needle.length } : undefined;
    }
    const loose = getLooseText(turn);
    const looseNeedle = makeLooseText(needle).text.trim();
    let index = looseNeedle ? loose.text.indexOf(looseNeedle) : -1;
    while (index >= 0 && loose.offsets[index] < from) {
        index = loose.text.indexOf(looseNeedle, index + 1);
    }
    if (index < 0) {
        return undefined;
    }
    const start = loose.offsets[index];
    const end = loose.offsets[index + looseNeedle.length - 1] + 1;
    return end <= limit ? { start, end } : undefined;
}

function getLooseText(turn: ChatTurn): LooseText {
    let loose = looseTexts.get(turn.parts);
    if (!loose) {
        loose = makeLooseText(getTurnText(turn));
        looseTexts.set(turn.parts, loose);
    }
    return loose;
}

function getWords(turn: ChatTurn): IndexedWord[] {
    let words = turnWords.get(turn.parts);
    if (!words) {
        words = extractWords(getTurnText(turn));
        turnWords.set(turn.parts, words);
    }
    return words;
}

function countWords(words: readonly string[]): Map<string, number> {
    const counts = new Map<string, number>();
    for (const word of words) {
        counts.set(word, (counts.get(word) ?? 0) + 1);
    }
    return counts;
}

/** Takes `word` from `counts` if it's left there, returning 1 if it was. */
function take(counts: Map<string, number>, word: string): number {
    const left = counts.get(word) ?? 0;
    counts.set(word, left - 1);
    return left > 0 ? 1 : 0;
}

/** Gives `word` back to `counts`, returning 1 if it had been counted by `take`. */
function give(counts: Map<string, number>, word: string): number {
    const left = (counts.get(word) ?? 0) + 1;
    counts.set(word, left);
    return left > 0 ? 1 : 0;
}

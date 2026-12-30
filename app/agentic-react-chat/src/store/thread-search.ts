import { getTurnText } from '../turns.js';
import type { ChatTurn, ThreadMeta, ThreadSearchHit } from '../types.js';

/** Searches `threads` for `query`, whose words must all appear in one paragraph, and returns hits
 *  in order of relevance: threads matched in a prompt (or the title) before those matched only
 *  in agent messages, then whole-word matches before partial-word ones, then the most recently
 *  updated first. */
export function searchThreadList(
    threads: readonly ThreadMeta[],
    getTurns: (threadId: string) => readonly ChatTurn[],
    query: string,
): ThreadSearchHit[] {
    const patterns = makeSearchPatterns(query);
    if (patterns.length === 0) {
        return [];
    }
    const ranked: { hit: ThreadSearchHit; rank: MatchRank; updatedAt: number }[] = [];
    for (const meta of threads) {
        const result = matchThreadSearch(meta, getTurns(meta.id), patterns);
        if (result) {
            ranked.push({ ...result, updatedAt: meta.updatedAt });
        }
    }
    ranked.sort((a, b) => compareRanks(a.rank, b.rank) || b.updatedAt - a.updatedAt);
    return ranked.map(({ hit }) => hit);
}

/** Finds the `[start, end)` ranges of `text` where any word of `query` appears, sorted and
 *  merged, case-insensitively, for showing matches in bold. */
export function findSearchMatches(text: string, query: string): [number, number][] {
    return findMatchRanges(text, makeSearchPatterns(query));
}

const MAX_SNIPPETS = 3;
const CONTEXT_BEFORE = 35;
const CONTEXT_AFTER = 65;

/** How well a paragraph matches; lower sorts first. */
interface MatchRank {
    isPrompt: boolean;
    isWholeWord: boolean;
}

/** A query word, as a regex that finds it anywhere and one that finds it as a whole word. */
interface SearchPattern {
    anywhere: RegExp;
    wholeWord: RegExp;
}

function matchThreadSearch(
    meta: ThreadMeta,
    turns: readonly ChatTurn[],
    patterns: readonly SearchPattern[],
): { hit: ThreadSearchHit; rank: MatchRank } | undefined {
    let best: MatchRank | undefined;
    let matchCount = 0;
    const snippetParagraphs: string[] = [];
    let lastParagraph: string | undefined;

    visit(meta.title, true, false);
    for (const turn of turns) {
        const isPrompt = turn.role === 'user' && turn.sender !== 'harness';
        for (const paragraph of getTurnText(turn).split(/\n\s*\n/)) {
            visit(paragraph, isPrompt, true);
        }
    }

    if (!best) {
        return undefined;
    }
    if (lastParagraph !== undefined && snippetParagraphs.length === MAX_SNIPPETS - 1) {
        snippetParagraphs.push(lastParagraph);
    }
    const snippets = snippetParagraphs.map(text => buildSnippet(text, findMatchRanges(text, patterns)));
    return { hit: { threadId: meta.id, matchCount, snippets }, rank: best };

    /** Records `text` if it contains every query word. The title isn't a snippet since the
     *  thread list shows it anyway. */
    function visit(text: string, isPrompt: boolean, isSnippet: boolean) {
        const paragraph = text.replace(/\s+/g, ' ').trim();
        if (!patterns.every(p => p.anywhere.test(paragraph))) {
            return;
        }
        matchCount += 1;
        const isWholeWord = patterns.every(p => p.wholeWord.test(paragraph));
        const rank = { isPrompt, isWholeWord };
        if (!best || compareRanks(rank, best) < 0) {
            best = rank;
        }
        if (isSnippet) {
            if (snippetParagraphs.length < MAX_SNIPPETS - 1) {
                snippetParagraphs.push(paragraph);
            } else {
                lastParagraph = paragraph;
            }
        }
    }
}

function compareRanks(a: MatchRank, b: MatchRank): number {
    return Number(b.isPrompt) - Number(a.isPrompt) || Number(b.isWholeWord) - Number(a.isWholeWord);
}

function makeSearchPatterns(query: string): SearchPattern[] {
    const words = query.trim().split(/\s+/).filter(word => word.length > 0);
    return words.map(word => {
        const escaped = word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        return {
            anywhere: new RegExp(escaped, 'iu'),
            wholeWord: new RegExp(`(?<![\\p{L}\\p{N}_])${escaped}(?![\\p{L}\\p{N}_])`, 'iu'),
        };
    });
}

function findMatchRanges(text: string, patterns: readonly SearchPattern[]): [number, number][] {
    const ranges: [number, number][] = [];
    for (const { anywhere } of patterns) {
        const global = new RegExp(anywhere.source, 'giu');
        for (const match of text.matchAll(global)) {
            ranges.push([match.index, match.index + match[0].length]);
        }
    }
    ranges.sort((a, b) => a[0] - b[0]);
    const merged: [number, number][] = [];
    for (const range of ranges) {
        const last = merged[merged.length - 1];
        if (last && range[0] <= last[1]) {
            last[1] = Math.max(last[1], range[1]);
        } else {
            merged.push(range);
        }
    }
    return merged;
}

/** Cuts `paragraph` down to the text around its first match. */
function buildSnippet(paragraph: string, ranges: readonly [number, number][]): string {
    const [matchStart, matchEnd] = ranges[0] ?? [0, 0];
    const start = Math.max(0, matchStart - CONTEXT_BEFORE);
    const end = Math.min(paragraph.length, matchEnd + CONTEXT_AFTER);
    const prefix = start > 0 ? '…' : '';
    const suffix = end < paragraph.length ? '…' : '';
    return `${prefix}${paragraph.slice(start, end).trim()}${suffix}`;
}

import { t } from '../translation.js';
import { getTurnText } from '../turns.js';
import type { ChatTurn, TextDecoration, TranscriptDecorationContext, TranscriptDecorator } from '../types.js';
import { extractWords, type IndexedWord } from '../words.js';

/** Configuration options for `makeRepeatDetector`. */
export interface RepeatDetectorOptions {
    /** Minimum consecutive matching words required to flag a repeat (default: 7). */
    minWords?: number;
    /** Minimum character length of the matched span in original text (default: 35). */
    minChars?: number;
    /** CSS class applied to matched repeat spans (default: `'arc-repeat'`). */
    className?: string;
}

/** What the detector found in a conversation's loaded turns. */
interface ThreadState {
    firstTurnIndex: number;
    /** The turns read so far: a prefix of the loaded turns. */
    readTurns: { id: string; text: string }[];
    /** The index in the conversation of the first assistant turn with each run of `minWords`
     *  words, by the run's hash. */
    firstTurnOfRun: Map<number, number>;
    /** Numbers standing for words, to hash runs of words quickly. */
    wordIds: Map<string, number>;
    marks: Map<string, readonly TextDecoration[]>;
}

/** How many conversations' indexes are kept, e.g. for a conversation and its subagents' tabs. */
const MAX_THREADS = 8;

/** Makes a decorator that marks text repeated from earlier assistant turns of the conversation.
 *
 *  It hashes every run of `minWords` consecutive words (ignoring case, punctuation and Markdown
 *  syntax) into one index per conversation, which records the first turn of each run. It reads
 *  each turn once, as it arrives: it marks the runs of the turn already in the index, then adds
 *  those of the turn. It starts over when an earlier turn changes, e.g. after a rewind or when
 *  earlier turns are loaded. It skips the turn being written. */
export function makeRepeatDetector(options: RepeatDetectorOptions = {}): TranscriptDecorator {
    const minWords = Math.max(1, options.minWords ?? 7);
    const minChars = Math.max(1, options.minChars ?? 35);
    const className = options.className ?? 'arc-repeat';
    const threads = new Map<string, ThreadState>();

    return {
        id: 'repeat-detector',
        decorateTranscript(ctx) {
            const state = getThreadState(ctx);
            const turns = ctx.turns;
            for (let i = state.readTurns.length; i < turns.length; i++) {
                const turn = turns[i];
                if (ctx.isStreaming && i === turns.length - 1) {
                    break;
                }
                if (turn.role === 'assistant') {
                    readTurn(state, turn, state.firstTurnIndex + i);
                }
                state.readTurns.push({ id: turn.id, text: getTurnText(turn) });
            }
            return state.marks;
        },
    };

    /** Gets the state of the conversation, starting over if the turns read before changed. */
    function getThreadState(ctx: TranscriptDecorationContext): ThreadState {
        let state = threads.get(ctx.threadId);
        threads.delete(ctx.threadId);
        if (!state || state.firstTurnIndex !== ctx.firstTurnIndex || !isPrefix(state.readTurns, ctx.turns)) {
            state = {
                firstTurnIndex: ctx.firstTurnIndex,
                readTurns: [],
                firstTurnOfRun: new Map(),
                wordIds: new Map(),
                marks: new Map(),
            };
        }
        threads.set(ctx.threadId, state);
        for (const id of threads.keys()) {
            if (threads.size <= MAX_THREADS) {
                break;
            }
            threads.delete(id);
        }
        return state;
    }

    function readTurn(state: ThreadState, turn: ChatTurn, turnIndex: number) {
        const words = extractWords(getTurnText(turn));
        const hashes = hashRuns(words, minWords, state.wordIds);
        const marks = findRepeats(words, hashes, state.firstTurnOfRun);
        if (marks.length > 0) {
            state.marks.set(turn.id, marks);
        }
        for (const hash of hashes) {
            if (!state.firstTurnOfRun.has(hash)) {
                state.firstTurnOfRun.set(hash, turnIndex);
            }
        }
    }

    /** Marks the longest stretches of runs found in `firstTurnOfRun`. */
    function findRepeats(
        words: readonly IndexedWord[],
        hashes: readonly number[],
        firstTurnOfRun: ReadonlyMap<number, number>,
    ): TextDecoration[] {
        const marks: TextDecoration[] = [];
        let i = 0;
        while (i < hashes.length) {
            const firstTurn = firstTurnOfRun.get(hashes[i]);
            if (firstTurn === undefined) {
                i++;
                continue;
            }
            let earliestTurn = firstTurn;
            let next = i + 1;
            while (next < hashes.length) {
                const nextTurn = firstTurnOfRun.get(hashes[next]);
                if (nextTurn === undefined) {
                    break;
                }
                earliestTurn = Math.min(earliestTurn, nextTurn);
                next++;
            }
            const start = words[i].start;
            const end = words[next - 1 + minWords - 1].end;
            if (end - start >= minChars) {
                marks.push({ start, end, className, title: t('Repeated from turn {n}', { n: earliestTurn + 1 }) });
                i = next + minWords - 1;
            } else {
                i = next;
            }
        }
        return marks;
    }
}

function isPrefix(read: readonly { id: string; text: string }[], turns: readonly ChatTurn[]): boolean {
    return read.length <= turns.length
        && read.every((turn, i) => turn.id === turns[i].id && turn.text === getTurnText(turns[i]));
}

/** Hashes each run of `k` consecutive words into a number of 53 bits, so that runs of different
 *  words are very unlikely to collide. */
function hashRuns(words: readonly IndexedWord[], k: number, wordIds: Map<string, number>): number[] {
    const ids = words.map(word => {
        let id = wordIds.get(word.norm);
        if (id === undefined) {
            id = wordIds.size + 1;
            wordIds.set(word.norm, id);
        }
        return id;
    });
    const hashes: number[] = [];
    for (let start = 0; start + k <= ids.length; start++) {
        let a = 0x811c9dc5;
        let b = 0x9747b28c;
        for (let i = start; i < start + k; i++) {
            a = Math.imul(a ^ ids[i], 0x01000193);
            b = Math.imul(b ^ ids[i], 0x5bd1e995);
            b ^= b >>> 15;
        }
        hashes.push((a >>> 0) * 0x200000 + ((b >>> 0) & 0x1fffff));
    }
    return hashes;
}

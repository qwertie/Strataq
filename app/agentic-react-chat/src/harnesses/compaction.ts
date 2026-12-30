import type { ProviderMessage } from '../types.js';
import { elideMiddle, estimateMessageTokens, getResponseReserve } from './tool-result-limit.js';

/** Share of the context window that compaction leaves free besides the room for a response, for the
 *  tool results of one more step (one may take as much) and for errors in token estimates. */
const HEADROOM_SHARE = 1 / 8;
/** Most tokens of a summary, including the reasoning that precedes it, also as a share of the
 *  context window. */
const MAX_SUMMARY_TOKENS = 16_384;
const MAX_SUMMARY_SHARE = 1 / 4;
/** Lengths to which messages are cut, one after the other, until a request for a summary fits. */
const CUT_LENGTHS = [20_000, 5_000, 1_000, 200];

/** Asks for a summary, as the last message after the conversation, so that the server can reuse
 *  what it has cached of that. */
export const SUMMARY_PROMPT = `Your context window is filling up, so everything above is about to be replaced by a \
summary that you write now. You will continue with only that summary and the latest message of the user, so \
include whatever you need to go on as if nothing had happened:

- What the user wants, in their own words where the wording matters, with all instructions and preferences that \
still apply.
- What has been done, found out and decided so far, and why. Also what was tried and didn't work.
- The exact names you need: files, functions, commands, URLs, ids, numbers, error messages.
- What you were doing just now, and what remains to be done.

Reply with just the summary. Don't call any tools, and don't continue the work yet.`;

/** Gets how many tokens may be in a context window of `maxContext` before it should be compacted,
 *  leaving room for a response of up to `responseTokens`. */
export function getCompactionThreshold(maxContext: number, responseTokens: number | undefined): number {
    return maxContext - getResponseReserve(maxContext, responseTokens) - maxContext * HEADROOM_SHARE;
}

/** Gets the most tokens that a summary may take in a context window of `maxContext`, if known. */
export function getMaxSummaryTokens(maxContext: number | undefined): number {
    return Math.floor(Math.min(MAX_SUMMARY_TOKENS, (maxContext ?? Infinity) * MAX_SUMMARY_SHARE));
}

/** Copies `messages` so that they take at most `maxTokens` (as estimated), by cutting the middle out
 *  of long messages, more and more, and then dropping the oldest messages. */
export function fitMessages(messages: readonly ProviderMessage[], maxTokens: number): ProviderMessage[] {
    let fitted = [...messages];
    for (const length of CUT_LENGTHS) {
        if (estimateMessageTokens(fitted) <= maxTokens) {
            return fitted;
        }
        // Pictures go first, as they matter least to a summary
        fitted = messages.map(({ pictures: _pictures, ...message }) => (message.role === 'system'
            ? message
            : {
                ...message,
                content: cut(message.content, length),
                ...message.reasoning && { reasoning: cut(message.reasoning, length) },
                toolCalls: message.toolCalls?.map(call => ({
                    ...call,
                    arguments: JSON.stringify(call.arguments).length > length
                        ? { shortened: cut(JSON.stringify(call.arguments), length) }
                        : call.arguments,
                })),
            }));
    }
    const start = fitted.findIndex(message => message.role !== 'system');
    // The first message (the user's, as APIs require) stays longest
    for (const index of [start + 1, start]) {
        while (fitted.length > index + 1 && estimateMessageTokens(fitted) > maxTokens) {
            fitted.splice(index, 1);
            // A tool result makes no sense without its call
            while (fitted[index]?.role === 'tool') {
                fitted.splice(index, 1);
            }
        }
    }
    return fitted;
}

/** Whether `error` from an inference API means that the request was too long for the context
 *  window. APIs only tell in words. */
export function isContextOverflow(error: unknown): boolean {
    const text = error instanceof Error ? error.message : String(error);
    return /context[_ ](length|window|size|limit)|prompt is too long|too many tokens|maximum context/i.test(text);
}

function cut(text: string, length: number): string {
    return elideMiddle(text, length, chars => (chars > 0 ? `[${chars} characters omitted]` : ''));
}

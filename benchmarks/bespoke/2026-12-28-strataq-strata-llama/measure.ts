/**
 *  Measures one answer of any server with an OpenAI-compatible `/v1/chat/completions`, on the client's clock, so that
 *  every program is timed the same way. The programs' own `timings` are kept beside it but not compared: Strataq's
 *  count reused prompt tokens as read, llama.cpp's and Strata's do not.
 */
import { getAnswerPrint } from '../../../app/scripts/common/engine-runs.ts';
import { median, type AnswerPrint } from '../../../app/src/base/benchmarks.ts';
import { readEventData } from '../../../app/src/base/server-events.ts';

/** One measured answer. Times are in ms from sending the request, speeds in tokens per second. */
export interface Answer extends AnswerPrint {
    promptTokens: number;
    /** Prompt tokens that the server took from an earlier request instead of reading them; 0 is expected. */
    reusedTokens: number;
    answerTokens: number;
    firstTokenMs: number;
    lastTokenMs: number;
    /** The prompt tokens read, by the time to the first token. */
    promptSpeed: number;
    /** The answer's tokens after the first, by the time from the first to the last. */
    answerSpeed: number;
    finish: string;
    /** The server's own figures, as it sent them. */
    timings?: Record<string, number | null>;
}

interface Chunk {
    choices?: { delta?: { content?: string | null; reasoning_content?: string | null };
        finish_reason?: string | null }[];
    usage?: { prompt_tokens: number; completion_tokens: number;
        prompt_tokens_details?: { cached_tokens?: number } } | null;
    timings?: Record<string, number | null>;
    error?: { message?: string };
}

/** Asks the server at `url` for an answer to `prompt` of up to `maxTokens` tokens, with the request keys `keys`, and
 *  measures it. Throws when the server refuses, or sends no text or no token counts, and when `signal` aborts. */
export async function measureAnswer(url: string, prompt: string, maxTokens: number, keys: object,
    signal?: AbortSignal): Promise<Answer> {
    const start = performance.now();
    const response = await fetch(`${url}/v1/chat/completions`, {
        method: 'POST', headers: { 'content-type': 'application/json' }, signal,
        body: JSON.stringify({
            // (some servers refuse a request without a model name; none of them checks it)
            model: 'benchmark', messages: [{ role: 'user', content: prompt }], max_tokens: maxTokens,
            // Strataq adds the model card's presence penalty (Qwen4: 1.5) even at temperature 0 unless a request has
            // its own; llama.cpp and Strata do not
            temperature: 0, presence_penalty: 0,
            stream: true, stream_options: { include_usage: true }, ...keys,
        }),
    });
    if (!response.ok || !response.body)
        throw new Error(`HTTP ${response.status}: ${(await response.text()).slice(0, 500)}`);

    let text = '', finish = '', firstTokenMs = 0, lastTokenMs = 0;
    let usage: Chunk['usage'], timings: Chunk['timings'];
    for await (const data of readEventData(response.body)) {
        if (data === '[DONE]')
            break;
        const chunk = JSON.parse(data) as Chunk;
        if (chunk.error)
            throw new Error(chunk.error.message ?? 'The server reported an error.');
        const choice = chunk.choices?.[0];
        const piece = (choice?.delta?.reasoning_content ?? '') + (choice?.delta?.content ?? '');
        if (piece) {
            lastTokenMs = performance.now() - start;
            firstTokenMs ||= lastTokenMs;
            text += piece;
        }
        finish = choice?.finish_reason ?? finish;
        usage = chunk.usage ?? usage;
        timings = chunk.timings ?? timings;
    }
    if (!text || !usage)
        throw new Error(text ? 'The server sent no token counts.' : 'The answer is empty.');

    const reusedTokens = usage.prompt_tokens_details?.cached_tokens ?? 0;
    return {
        promptTokens: usage.prompt_tokens, reusedTokens, answerTokens: usage.completion_tokens,
        firstTokenMs, lastTokenMs,
        promptSpeed: (usage.prompt_tokens - reusedTokens) / firstTokenMs * 1000,
        answerSpeed: (usage.completion_tokens - 1) / (lastTokenMs - firstTokenMs) * 1000,
        finish, ...getAnswerPrint(text), timings,
    };
}

/** A median with its range, as `12.3 (11.0-13.1)`. */
export function formatSpread(values: readonly number[]): string {
    const digits = median(values) < 100 ? 1 : 0;
    const [low, middle, high] = [Math.min(...values), median(values), Math.max(...values)].map(v => v.toFixed(digits));
    return values.length ? `${middle} (${low}-${high})` : '-';
}

/** Gets `items` in another order for each round, so that no arm always runs first or on the hottest GPU: rotated by
 *  one place a round. */
export function getRotated<T>(items: readonly T[], round: number): T[] {
    const by = items.length ? round % items.length : 0;
    return [...items.slice(by), ...items.slice(0, by)];
}

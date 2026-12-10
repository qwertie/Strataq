/**
 *  What the speed tools (../ab-engine.ts, ../benchmark.ts) share: prompts for a loaded model, its answers to them,
 *  short fingerprints of those answers by which engine starts can be compared, and the engine log's lines of its
 *  latest start.
 */
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';

import { getLongPrompt, type AnswerPrint } from '../../src/base/benchmarks.ts';
import { type DoneStats } from '../../src/base/engine-types.ts';
import { type ModelConfigEntry } from '../../src/base/model-configs.ts';
import { fromOpenAI } from '../../src/chat/messages.ts';
import { getEngineCommand } from '../../src/engine/launch.ts';
import { getSamplingKeys, type LoadedModel } from '../../src/server/model.ts';
import { getCheckoutEngineFolders } from '../../src/server/user-folders.ts';

/** The characters of an answer that its AnswerPrint keeps. */
const PRINT_CHARS = 120;
/** The text the app writes to the engine's log when it starts the engine (app/src/engine/engine.ts). */
const START_LINE = ' engine started: ';

/** Generates the model's answer to `prompt` (one message, without thinking) with the request keys `keys`, in up to
 *  `maxTokens` tokens or as many as fit in the context. Gets its text, the end token's included, and the engine's
 *  statistics of it. */
export async function generateAnswer(model: LoadedModel, prompt: string, maxTokens: number,
    keys: Record<string, string | number>): Promise<{ text: string; stats: DoneStats }> {
    const tokens = getPromptTokens(model, prompt), ids: number[] = [];
    for await (const e of model.engine.generate(tokens, { maxNew: getRoom(model, tokens, maxTokens), keys })) {
        if (e.type === 'token')
            ids.push(e.id);
        else if (e.type === 'done')
            return { text: model.tokenizer.decode(ids), stats: e.stats };
    }
    throw new Error('The generation ended without statistics.');
}

/** Gets the request keys of greedy answers (temperature 0) with the model's other defaults, without thinking. */
export function getGreedyKeys(model: LoadedModel): Record<string, string | number> {
    return getSamplingKeys({ ...model.getDefaultSampling(false), temperature: 0 });
}

/** Gets the prompt tokens of a one-message conversation, without thinking. */
export function getPromptTokens(model: LoadedModel, text: string): number[] {
    const conversation = fromOpenAI({ messages: [{ role: 'user', content: text }],
        chat_template_kwargs: { enable_thinking: false } }, model.family);
    return model.tokenizer.encode(model.renderPrompt(conversation), true);
}

/** Gets the most tokens an answer to `prompt` may have: as many as fit in the context, up to `most`. */
export function getRoom(model: LoadedModel, prompt: readonly number[], most: number): number {
    return Math.max(1, Math.min(most, model.engine.maxContext - prompt.length - 8));
}

/** Builds the shortest long prompt that reaches `tokens` when prefixed with `marker` and rendered as a chat.
 *  Returns the text without the marker; the caller must add it before sending the request. */
export function getLongPromptOfTokens(model: LoadedModel, tokens: number, marker: string): string {
    const count = (words: number) => getPromptTokens(model, marker + getLongPrompt(words)).length;
    let low = 1, high = 2 * tokens;   // (a word is at least one token)
    while (low < high) {
        const middle = Math.floor((low + high) / 2);
        if (count(middle) >= tokens)
            high = middle;
        else
            low = middle + 1;
    }
    return getLongPrompt(low);
}

/** Gets an answer's fingerprint: the hash of all of `text` and its first PRINT_CHARS characters. */
export function getAnswerPrint(text: string): AnswerPrint {
    return { start: text.slice(0, PRINT_CHARS), hash: createHash('sha256').update(text).digest('hex').slice(0, 12) };
}

/** Reads the lines that the engine of `entry`, started with the logs folder `logs`, wrote to its log in its latest
 *  start (findLatestStart). */
export async function readLatestStartLog(entry: ModelConfigEntry, logs: string): Promise<string> {
    return findLatestStart(await readFile(getEngineCommand(entry, logs, getCheckoutEngineFolders()).logFile!,
        'utf8'));
}

/** Gets the part of an engine's log from the line on which the app last started it; all of it if there is none. */
export function findLatestStart(log: string): string {
    const lastStart = log.lastIndexOf(START_LINE);
    return log.slice(lastStart >= 0 ? Math.max(0, log.lastIndexOf('\n', lastStart)) : 0);
}

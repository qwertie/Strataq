import { observable } from '@legendapp/state';

import { type OpenAIChatRequest, type RawPart } from '../../../base/dialects.ts';
import { getApiKey } from '../../data/server.ts';

/** One turn of the chat as the page shows it. */
export interface ChatTurn {
    role: 'user' | 'assistant';
    content: string;
    /** Pictures the reader sent with the message, as data: URLs. */
    pictures?: string[];
    reasoning?: string;
    /** Tool calls the model asked for (the chat runs no tools, so they are only shown). */
    toolCalls?: string[];
    /** "123 tokens · 45.6 tok/s", once the answer is complete. */
    stats?: string;
    error?: string;
}

/** Settings of the Chat tab, sent with each message. */
export interface ChatSettings {
    /** `none`, `low`, `medium` or `high`; empty for the model's default. */
    effort: string;
    temperature?: number;
    maxTokens?: number;
    systemPrompt?: string;
}

/** The conversation and settings of the Chat tab, kept in the browser between visits. */
export const chat$ = observable({
    turns: load<ChatTurn[]>('strataq.chat', []),
    settings: load<ChatSettings>('strataq.chatSettings', { effort: '' }),
    /** True while an answer streams in. */
    busy: false,
});
// Pictures may not fit in the browser's storage; the conversation's text is then kept without them
chat$.turns.onChange(({ value }) => save('strataq.chat', value)
    || save('strataq.chat', value.map(t => (t.pictures ? { ...t, pictures: undefined,
        content: `${t.content}
(pictures not kept)` } : t))));
chat$.settings.onChange(({ value }) => save('strataq.chatSettings', value));

/** The request of the answer streaming in, so that it can be stopped. */
let current: AbortController | undefined;

/** Sends the conversation with a new user message (its text and pictures, as data: URLs) and streams the model's
 *  answer into the last turn. */
export async function sendMessage(text: string, pictures: string[] = []) {
    chat$.turns.push({ role: 'user', content: text, ...(pictures.length ? { pictures } : {}) },
        { role: 'assistant', content: '' });
    chat$.busy.set(true);
    current = new AbortController();
    const answer$ = chat$.turns[chat$.turns.length - 1];
    const s = chat$.settings.peek();
    const history = chat$.turns.peek().slice(0, -1);
    const body: OpenAIChatRequest = {
        stream: true,
        messages: [
            ...(s.systemPrompt ? [{ role: 'system', content: s.systemPrompt }] : []),
            ...history.map(t => ({ role: t.role, content: getContent(t),
                ...(t.reasoning ? { reasoning_content: t.reasoning } : {}) })),
        ],
        ...(s.effort ? { reasoning_effort: s.effort } : {}),
        ...(s.temperature != null ? { temperature: s.temperature } : {}),
        ...(s.maxTokens ? { max_tokens: s.maxTokens } : {}),
    };
    try {
        const res = await fetch('/v1/chat/completions', {
            method: 'POST', signal: current.signal, body: JSON.stringify(body),
            headers: {
                'Content-Type': 'application/json',
                ...(getApiKey() ? { Authorization: `Bearer ${getApiKey()}` } : {}),
            },
        });
        if (!res.ok)
            throw new Error((await res.json().catch(() => ({})))?.error?.message ?? `${res.status} ${res.statusText}`);
        for await (const chunk of readEvents(res.body!)) {
            if (chunk.error)
                throw new Error(chunk.error.message);
            const delta = chunk.choices?.[0]?.delta ?? {};
            if (delta.content)
                answer$.content.set(c => c + delta.content);
            if (delta.reasoning_content)
                answer$.reasoning.set(r => (r ?? '') + delta.reasoning_content);
            for (const call of delta.tool_calls ?? [])
                answer$.toolCalls.set(calls => [...calls ?? [], `${call.function.name}(${call.function.arguments})`]);
            if (chunk.timings)
                answer$.stats.set(`${chunk.timings.predicted_n} tokens · `
                    + `${chunk.timings.predicted_per_second.toFixed(1)} tok/s`);
        }
    } catch (e) {
        if ((e as Error).name !== 'AbortError')
            answer$.error.set((e as Error).message);
    } finally {
        chat$.busy.set(false);
        current = undefined;
    }
}

export function stopAnswer() {
    current?.abort();
}

/** Gets a turn's content as an OpenAI message has it: its text, or its pictures followed by its text. */
function getContent(t: ChatTurn): string | RawPart[] {
    if (!t.pictures?.length)
        return t.content;
    return [...t.pictures.map(url => ({ type: 'image_url', image_url: { url } })),
        ...t.content ? [{ type: 'text', text: t.content }] : []];
}

/** A server-sent chunk of a streamed chat completion, as far as the Chat tab reads it. */
interface Chunk {
    error?: { message: string };
    choices?: { delta?: { content?: string; reasoning_content?: string;
        tool_calls?: { function: { name: string; arguments: string } }[] } }[];
    timings?: { predicted_n: number; predicted_per_second: number };
}

/** Reads the `data:` events of a server-sent-events body as JSON, up to `[DONE]`. */
async function* readEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<Chunk> {
    const decoder = new TextDecoder(), reader = body.getReader();
    let buffer = '';
    for (let chunk; !(chunk = await reader.read()).done;) {
        buffer += decoder.decode(chunk.value, { stream: true });
        let end;
        while ((end = buffer.indexOf('\n\n')) >= 0) {
            const event = buffer.slice(0, end);
            buffer = buffer.slice(end + 2);
            const data = event.split('\n').filter(l => l.startsWith('data: ')).map(l => l.slice(6)).join('\n');
            if (data === '[DONE]')
                return;
            if (data)
                yield JSON.parse(data);
        }
    }
}

function load<T>(key: string, fallback: T): T {
    try {
        const text = localStorage.getItem(key);
        return text ? JSON.parse(text) : fallback;
    } catch {
        return fallback;
    }
}

/** Keeps a value in the browser's storage; returns false if it was not kept (the storage is full or off). */
function save(key: string, value: unknown): boolean {
    try {
        localStorage.setItem(key, JSON.stringify(value));
        return true;
    } catch {
        return false;
    }
}

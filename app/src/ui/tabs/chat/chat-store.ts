import { observable } from '@legendapp/state';

import { type OpenAIMessage, type RawPart } from '../../../base/dialects.ts';
import { type ChatTabRequest, type ToolActivity, type ToolOutcome } from '../../../base/mcp-types.ts';
import { getProblem, ProblemError, type Problem } from '../../../base/problems.ts';
import { readEventData } from '../../../base/server-events.ts';
import { fetchFromServer } from '../../data/server.ts';
import { t } from '../../i18n.ts';

/** One turn of the chat as the page shows it. */
export interface ChatTurn {
    role: 'user' | 'assistant';
    content: string;
    /** Pictures the reader sent with the message, as data: URLs. */
    pictures?: string[];
    reasoning?: string;
    /** The tool calls the model made at the end of this turn; the server ran those with a result, and the model's
     *  answer goes on in the next turn. */
    tools?: ToolRun[];
    /** A note from the server about the answer, e.g. that the model reached the limit of tool rounds. */
    notice?: string;
    /** "123 tokens · 45.6 tok/s", once the answer is complete. */
    stats?: string;
    /** Why the answer stopped; text in chats kept from before errors had details. */
    error?: string | Problem;
}

/** A tool call the model made, with what came of it if the server ran it. */
export interface ToolRun {
    id: string;
    name: string;
    arguments: Record<string, unknown>;
    result?: ToolOutcome;
}

/** Settings of the Chat tab, sent with each message. */
export interface ChatSettings {
    /** `none`, `low`, `medium` or `high`; empty for the model's default. */
    effort: string;
    temperature?: number;
    maxTokens?: number;
    systemPrompt?: string;
    /** Names of the MCP servers whose tools the model may use. */
    mcpServers?: string[];
}

/** The conversation and settings of the Chat tab, kept in the browser between visits. */
export const chat$ = observable({
    turns: load<ChatTurn[]>('strataq.chat', []),
    settings: load<ChatSettings>('strataq.chatSettings', { effort: '' }),
    /** True while an answer streams in. */
    busy: false,
});
// Pictures may not fit in the browser's storage; the conversation's text is then kept without them
chat$.turns.onChange(({ value }) => save('strataq.chat', value) || save('strataq.chat', value.map(dropPictures)));
chat$.settings.onChange(({ value }) => save('strataq.chatSettings', value));

/** The request of the answer streaming in, so that it can be stopped. */
let current: AbortController | undefined;

/** Sends the conversation with a new user message (its text and pictures, as data: URLs) and streams the model's
 *  answer into the last turn, and into more turns if the model uses tools. */
export async function sendMessage(text: string, pictures: string[] = []) {
    chat$.turns.push({ role: 'user', content: text, ...(pictures.length ? { pictures } : {}) },
        { role: 'assistant', content: '' });
    chat$.busy.set(true);
    current = new AbortController();
    let answer$ = chat$.turns[chat$.turns.length - 1];
    const s = chat$.settings.peek();
    const history = chat$.turns.peek().slice(0, -1);
    const body: ChatTabRequest = {
        stream: true,
        messages: [
            ...(s.systemPrompt ? [{ role: 'system', content: s.systemPrompt }] : []),
            ...history.flatMap(getMessages),
        ],
        ...(s.effort ? { reasoning_effort: s.effort } : {}),
        ...(s.temperature != null ? { temperature: s.temperature } : {}),
        ...(s.maxTokens ? { max_tokens: s.maxTokens } : {}),
        ...(s.mcpServers?.length ? { mcp_servers: s.mcpServers } : {}),
    };
    try {
        const res = await fetchFromServer('/api/chat', {
            method: 'POST', signal: current.signal, body: JSON.stringify(body),
            headers: { 'Content-Type': 'application/json' },
        });
        if (!res.ok)
            throw new ProblemError(getProblem((await res.json().catch(() => ({})))?.error
                ?? `${res.status} ${res.statusText}`));
        for await (const data of readEventData(res.body!)) {
            if (data === '[DONE]')
                break;
            const chunk: Chunk = JSON.parse(data);
            if (chunk.error)
                throw new ProblemError(getProblem(chunk.error));
            const delta = chunk.choices?.[0]?.delta ?? {}, activity = chunk.strataq_tool;
            if ((delta.content || delta.reasoning_content || activity?.event === 'call')
                && answer$.tools.peek()?.some(t => t.result)) {
                chat$.turns.push({ role: 'assistant', content: '' });
                answer$ = chat$.turns[chat$.turns.length - 1];
            }
            if (delta.content)
                answer$.content.set(c => c + delta.content);
            if (delta.reasoning_content)
                answer$.reasoning.set(r => (r ?? '') + delta.reasoning_content);
            for (const call of delta.tool_calls ?? [])
                answer$.tools.set(runs => [...runs ?? [], { id: call.id, name: call.function.name,
                    arguments: JSON.parse(call.function.arguments) }]);
            if (activity?.event === 'call') {
                const { event, ...run } = activity;
                answer$.tools.set(runs => [...runs ?? [], run]);
            } else if (activity?.event === 'result') {
                const { event, id, ...result } = activity;
                answer$.tools.set(runs => runs?.map(r => (r.id === id ? { ...r, result } : r)));
            } else if (activity?.event === 'limit') {
                answer$.notice.set(t('The model used tools {n} times in a row, the most allowed, and answers now '
                    + 'without them.', { n: activity.maxRounds }, 'chat.tool-limit'));
            }
            if (chunk.timings)
                answer$.stats.set(t('{n} tokens', { n: chunk.timings.predicted_n })
                    + ` · ${chunk.timings.predicted_per_second.toFixed(1)} tok/s`);
        }
    } catch (e) {
        if ((e as Error).name !== 'AbortError')
            answer$.error.set(getProblem(e));
    } finally {
        chat$.busy.set(false);
        current = undefined;
    }
}

export function stopAnswer() {
    current?.abort();
}

/** Gets the OpenAI messages of a turn: its own, followed by the results of the tools the server ran for it. */
function getMessages(t: ChatTurn): OpenAIMessage[] {
    const ran = t.tools?.filter(r => r.result) ?? [];
    return [
        { role: t.role, content: getContent(t.content, t.pictures),
            ...(t.reasoning ? { reasoning_content: t.reasoning } : {}),
            ...(ran.length ? { tool_calls: ran.map(r => ({ id: r.id, type: 'function',
                function: { name: r.name, arguments: JSON.stringify(r.arguments) } })) } : {}) },
        ...ran.map(r => ({ role: 'tool', tool_call_id: r.id,
            content: getContent(r.result!.text, r.result!.pictures) })),
    ];
}

/** Gets content as an OpenAI message has it: the text, or the pictures (data: URLs) followed by the text. */
function getContent(text: string, pictures?: string[]): string | RawPart[] {
    if (!pictures?.length)
        return text;
    return [...pictures.map(url => ({ type: 'image_url', image_url: { url } })),
        ...text ? [{ type: 'text', text }] : []];
}

/** Gets a turn without its pictures, for a browser storage that is too small for them. */
function dropPictures(t: ChatTurn): ChatTurn {
    const note = '\n(pictures not kept)';
    return {
        ...t, ...(t.pictures ? { pictures: undefined, content: t.content + note } : {}),
        tools: t.tools?.map(r => (r.result?.pictures
            ? { ...r, result: { ...r.result, pictures: undefined, text: r.result.text + note } } : r)),
    };
}

/** A server-sent chunk of a streamed chat completion, as far as the Chat tab reads it. */
interface Chunk {
    error?: Problem;
    choices?: { delta?: { content?: string; reasoning_content?: string;
        tool_calls?: { id: string; function: { name: string; arguments: string } }[] } }[];
    timings?: { predicted_n: number; predicted_per_second: number };
    strataq_tool?: ToolActivity;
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

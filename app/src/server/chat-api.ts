import { type IncomingMessage, type ServerResponse } from 'node:http';

import { type SamplingRequest } from '../base/dialects.ts';
import { type Conversation } from '../chat/messages.ts';
import { ApiMonitor, recordChat } from './api-monitor.ts';
import { getDisconnectSignal } from './http.ts';
import { type ChatEvent, type ChatOptions, type LoadedModel } from './model.ts';

/** What the API dialects need from the server: the loaded model and the API monitor. */
export interface ChatHost {
    /** Gets the loaded model, or throws a 503 `HttpError` if none is. */
    requireModel(): LoadedModel;
    readonly monitor: ApiMonitor;
}

/** Starts a chat generation for an API request, recorded in the API monitor. The first event is read before
 *  returning, so that a prompt that does not fit throws (a 400) before any response is sent. The generation is
 *  cancelled if the client disconnects. */
export async function openChat(host: ChatHost, req: IncomingMessage, res: ServerResponse, body: object,
    conversation: Conversation, options: ChatOptions, stream: boolean) {
    const model = host.requireModel();
    const record = host.monitor.begin(new URL(req.url ?? '', 'http://x').pathname, body, stream, model.modelName);
    const events = recordChat(record, model.chat(conversation, { ...options, signal: getDisconnectSignal(res) }));
    const first = await events.next();
    async function* all(): AsyncGenerator<ChatEvent> {
        if (!first.done)
            yield first.value;
        yield* events;
    }
    return { model, record, events: all() };
}

/** Gets the sampling settings a request chose, leaving out those it did not set. */
export function getSamplingOptions(body: SamplingRequest): SamplingRequest {
    const keys = ['temperature', 'top_p', 'top_k', 'min_p', 'seed', 'presence_penalty', 'frequency_penalty',
        'repetition_penalty', 'stop'] as const;
    return Object.fromEntries(keys.filter(k => body[k] != null).map(k => [k, body[k]]));
}

/** Gets a response id with a prefix, e.g. `chatcmpl-1a2b3c...`. */
export function makeId(prefix: string) {
    return `${prefix}${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`;
}

import { type IncomingMessage, type ServerResponse } from 'node:http';

import { type ResponsesRequest } from '../base/dialects.ts';
import { encodeReasoning, fromResponses, type ResponsesToolName } from '../chat/messages.ts';
import { type ToolCall } from '../chat/output-parser.ts';
import { type ChatHost, getSamplingOptions, makeId, openChat } from './chat-api.ts';
import { EventStream, readJson, sendJson } from './http.ts';
import { type ChatEvent } from './model.ts';

/** Answers `POST /v1/responses` (OpenAI Responses, which Codex CLI speaks), streamed or not. Nothing is stored: the
 *  client sends the whole conversation each time (`store: false`), its earlier reasoning included, which is returned
 *  as `reasoning_text` and, when `include` asks, as `encrypted_content`. */
export async function handleResponses(host: ChatHost, req: IncomingMessage, res: ServerResponse) {
    const body = await readJson<ResponsesRequest>(req);
    validateRequest(body);
    const { conversation, toolNames } = fromResponses(body, host.requireModel().family);
    const maxTokens = body.max_output_tokens;
    const { model, events } = await openChat(host, req, res, body, conversation, {
        ...getSamplingOptions(body),
        // 0 and -1 mean no limit, as max_tokens does for Chat Completions clients
        maxTokens: maxTokens && maxTokens > 0 ? maxTokens : undefined,
    }, !!body.stream);
    const response = new ResponseBuilder(body, model.modelName, toolNames,
        !!body.include?.includes('reasoning.encrypted_content'));
    const sse = body.stream ? new EventStream(res) : undefined;
    const send = (list: ResponseEvent[]) => {
        for (const e of list)
            sse?.send(e, e.type);
    };
    send(response.start());
    try {
        for await (const e of events)
            send(response.add(e));
    } catch (e) {
        if (!sse)
            throw e;
        send([response.fail((e as Error).message)]);
    } finally {
        sse?.end();
    }
    if (!sse)
        sendJson(res, 200, response.snapshot());
}

/** A typed event of a streamed response. */
type ResponseEvent = { type: string; sequence_number: number; [field: string]: unknown };

/** An output item of a response. */
type OutputItem =
    | { type: 'reasoning'; id: string; status: string; summary: [];
        content: [{ type: 'reasoning_text'; text: string }];
        encrypted_content?: string }
    | { type: 'message'; id: string; status: string; role: 'assistant';
        content: [{ type: 'output_text'; text: string; annotations: []; logprobs: [] }] }
    | { type: 'function_call'; id: string; status: string; call_id: string; name: string; arguments: string;
        namespace?: string }
    | { type: 'custom_tool_call'; id: string; status: string; call_id: string; name: string; input: string;
        namespace?: string };

/** Builds one response from a chat generation's events: its output items, and the typed events that stream them.
 *  A response that is not streamed is the final snapshot, so both carry the same items. */
class ResponseBuilder {
    private readonly response: {
        status: string; output: OutputItem[]; usage: object | null; incomplete_details: object | null;
        error: object | null; completed_at?: number; [field: string]: unknown;
    };
    private readonly toolNames: Map<string, ResponsesToolName>;
    /** Whether reasoning items get `encrypted_content` for the client to send back. */
    private readonly encryptReasoning: boolean;
    /** The output item being written, which further text of its kind extends. */
    private open?: OutputItem;
    private sequence = 0;
    /** When the last `response.in_progress` was sent, which keeps clients waiting through a long prompt. */
    private lastProgressAt = Date.now();

    constructor(req: ResponsesRequest, model: string, toolNames: Map<string, ResponsesToolName>,
        encryptReasoning: boolean) {
        this.toolNames = toolNames;
        this.encryptReasoning = encryptReasoning;
        this.response = {
            id: makeId('resp_'), object: 'response', created_at: Math.floor(Date.now() / 1000),
            status: 'in_progress', background: false, error: null, incomplete_details: null,
            instructions: req.instructions ?? null, max_output_tokens: req.max_output_tokens ?? null, model,
            output: [], parallel_tool_calls: req.parallel_tool_calls ?? true, previous_response_id: null,
            reasoning: { effort: req.reasoning?.effort ?? null, summary: req.reasoning?.summary ?? null },
            store: false, temperature: req.temperature ?? null, text: req.text ?? { format: { type: 'text' } },
            tool_choice: req.tool_choice ?? 'auto', tools: req.tools ?? [], top_p: req.top_p ?? null,
            truncation: 'disabled', usage: null, user: null, metadata: req.metadata ?? {},
        };
    }

    /** Gets a copy of the response as it stands. */
    snapshot() {
        return structuredClone(this.response);
    }

    /** Gets the events that announce the response. */
    start(): ResponseEvent[] {
        return [this.event('response.created', { response: this.snapshot() }),
            this.event('response.in_progress', { response: this.snapshot() })];
    }

    /** Adds a generation event to the response; gets the events that stream it. */
    add(e: ChatEvent): ResponseEvent[] {
        if ((e.kind === 'reasoning' || e.kind === 'content') && e.text)
            return this.addText(e.kind, e.text);
        if (e.kind === 'tool_call')
            return this.addCall(e.call);
        // Codex counts only events, not SSE comments, as activity, so a long prompt gets a progress event now and then
        if (e.kind === 'progress' && Date.now() - this.lastProgressAt > PROGRESS_INTERVAL_MS) {
            this.lastProgressAt = Date.now();
            return [this.event('response.in_progress', { response: this.snapshot() })];
        }
        if (e.kind === 'done')
            return this.finish(e);
        return [];
    }

    /** Ends the response as failed, after its stream started; gets the event that says so. */
    fail(message: string): ResponseEvent {
        if (this.open)
            this.open.status = 'incomplete';
        this.open = undefined;
        Object.assign(this.response, { status: 'failed', error: { code: 'server_error', message } });
        return this.event('response.failed', { response: this.snapshot() });
    }

    /** Gets the events that extend the open reasoning or message item with `text`, opening one if needed. */
    private addText(kind: 'reasoning' | 'content', text: string): ResponseEvent[] {
        const out: ResponseEvent[] = [];
        const type = kind === 'reasoning' ? 'reasoning' : 'message';
        if (this.open?.type !== type) {
            out.push(...this.close());
            out.push(...this.openItem(type === 'reasoning'
                ? { type, id: makeId('rs_'), status: 'in_progress', summary: [],
                    content: [{ type: 'reasoning_text', text: '' }] }
                : { type, id: makeId('msg_'), status: 'in_progress', role: 'assistant',
                    content: [{ type: 'output_text', text: '', annotations: [], logprobs: [] }] }));
        }
        const item = this.open as Extract<OutputItem, { type: 'reasoning' | 'message' }>;
        item.content[0].text += text;
        const event = type === 'reasoning' ? 'response.reasoning_text.delta' : 'response.output_text.delta';
        return [...out, this.event(event,
            { item_id: item.id, output_index: this.index, content_index: 0, delta: text,
                ...type === 'message' && { logprobs: [] } })];
    }

    /** Gets the events of a whole tool call: its item, its arguments (or a custom tool's input) and its end. */
    private addCall(call: ToolCall): ResponseEvent[] {
        const { namespace, name, kind } = this.toolNames.get(call.name) ?? { name: call.name, kind: 'function' };
        const base = { id: makeId(kind === 'custom' ? 'ctc_' : 'fc_'), status: 'in_progress', call_id: call.id, name,
            ...namespace && { namespace } };
        const input = call.arguments.input;
        const value = kind === 'custom' && typeof input === 'string' ? input : JSON.stringify(call.arguments);
        const item: OutputItem = kind === 'custom'
            ? { ...base, type: 'custom_tool_call', input: '' }
            : { ...base, type: 'function_call', arguments: '' };
        const out = [...this.close(), ...this.openItem(item)];
        if (item.type === 'custom_tool_call')
            item.input = value;
        else
            item.arguments = value;
        out.push(this.event(item.type === 'custom_tool_call' ? 'response.custom_tool_call_input.delta'
            : 'response.function_call_arguments.delta', { item_id: item.id, output_index: this.index,
            delta: value }));
        return [...out, ...this.close()];
    }

    /** Gets the events that end the response: the open item's end, then `response.completed`, or
     *  `response.incomplete` when the output token limit ended it. */
    private finish(done: Extract<ChatEvent, { kind: 'done' }>): ResponseEvent[] {
        const out = this.close(done.finish === 'length' ? 'incomplete' : 'completed');
        const prompt = done.promptTokens, produced = done.stats.produced;
        this.response.usage = {
            input_tokens: prompt, input_tokens_details: { cached_tokens: Math.min(done.stats.reused ?? 0, prompt) },
            output_tokens: produced, output_tokens_details: { reasoning_tokens: 0 }, total_tokens: prompt + produced,
        };
        if (done.finish === 'length') {
            Object.assign(this.response, { status: 'incomplete',
                incomplete_details: { reason: 'max_output_tokens' } });
            return [...out, this.event('response.incomplete', { response: this.snapshot() })];
        }
        Object.assign(this.response, { status: 'completed', completed_at: Math.floor(Date.now() / 1000) });
        return [...out, this.event('response.completed', { response: this.snapshot() })];
    }

    /** Gets the events that add `item` to the output and open it. */
    private openItem(item: OutputItem): ResponseEvent[] {
        this.response.output.push(item);
        this.open = item;
        const added = item.type === 'message' ? { ...item, content: [] } : structuredClone(item);
        const out = [this.event('response.output_item.added', { output_index: this.index, item: added })];
        if (item.type === 'message')
            out.push(this.event('response.content_part.added', { item_id: item.id, output_index: this.index,
                content_index: 0, part: structuredClone(item.content[0]) }));
        return out;
    }

    /** Gets the events that end the open item, if any, with `status`. */
    private close(status = 'completed'): ResponseEvent[] {
        const item = this.open;
        if (!item)
            return [];
        this.open = undefined;
        item.status = status;
        const at = { item_id: item.id, output_index: this.index };
        const out: ResponseEvent[] = [];
        if (item.type === 'message') {
            const part = item.content[0];
            out.push(this.event('response.output_text.done',
                { ...at, content_index: 0, text: part.text, logprobs: [] }),
                this.event('response.content_part.done', { ...at, content_index: 0, part: structuredClone(part) }));
        } else if (item.type === 'reasoning') {
            out.push(this.event('response.reasoning_text.done',
                { ...at, content_index: 0, text: item.content[0].text }));
            if (this.encryptReasoning)
                item.encrypted_content = encodeReasoning(item.content[0].text);
        } else if (item.type === 'function_call') {
            out.push(this.event('response.function_call_arguments.done', { ...at, name: item.name,
                arguments: item.arguments }));
        } else {
            out.push(this.event('response.custom_tool_call_input.done', { ...at, input: item.input }));
        }
        out.push(this.event('response.output_item.done', { output_index: this.index, item: structuredClone(item) }));
        return out;
    }

    /** Gets the index of the last output item, which is the open one while one is. */
    private get index() {
        return this.response.output.length - 1;
    }

    /** Makes the next event of the stream. */
    private event(type: string, data: object): ResponseEvent {
        return { type, sequence_number: this.sequence++, ...data };
    }
}

/** Longest time a streamed response goes without an event while the model reads a long prompt. */
const PROGRESS_INTERVAL_MS = 10_000;

/** Refuses request options this endpoint cannot honor before starting a generation. */
function validateRequest(req: ResponsesRequest) {
    if (!req || typeof req !== 'object' || Array.isArray(req))
        throw new TypeError('The request body must be an object.');
    const limit = req.max_output_tokens;
    if (limit != null && (!Number.isInteger(limit) || limit < -1))
        throw new RangeError('max_output_tokens must be a whole number, -1 or 0 for no cap, or 1 or more.');
    if (req.reasoning != null && (typeof req.reasoning !== 'object' || Array.isArray(req.reasoning)))
        throw new TypeError('reasoning must be an object.');
    // The chat path has no structured-output validator, so claiming to honor a schema would mislead clients.
    const text = req.text;
    if (text != null) {
        if (typeof text !== 'object' || Array.isArray(text))
            throw new TypeError('text must be an object.');
        if ('format' in text && text.format != null) {
            const format = text.format;
            if (typeof format !== 'object' || Array.isArray(format))
                throw new TypeError('text.format must be an object.');
            if ('type' in format && format.type != null && format.type !== 'text')
                throw new RangeError('Only text.format.type text is supported.');
        }
    }
}

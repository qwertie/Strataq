import { type IncomingMessage, type ServerResponse } from 'node:http';

import { type AnthropicRequest } from '../base/dialects.ts';
import { getProblem } from '../base/problems.ts';
import { fromAnthropic } from '../chat/messages.ts';
import { type ChatHost, getSamplingOptions, makeId, openChat } from './chat-api.ts';
import { EventStream, readJson, sendJson } from './http.ts';

/** A content block of an Anthropic message being assembled. */
type Block =
    | { type: 'thinking'; thinking: string; signature: string }
    | { type: 'text'; text: string }
    | { type: 'tool_use'; id: string; name: string; input: Record<string, unknown> };

/** Answers `POST /v1/messages` (Anthropic Messages), streamed or not. */
export async function handleMessages(host: ChatHost, req: IncomingMessage, res: ServerResponse) {
    const body = await readJson<AnthropicRequest>(req);
    const conversation = fromAnthropic(body, host.requireModel().family);
    const { model, events } = await openChat(host, req, res, body,
        conversation, { ...getSamplingOptions(body), stop: body.stop_sequences, maxTokens: body.max_tokens },
        !!body.stream);
    const message = { id: makeId('msg_'), type: 'message', role: 'assistant', model: model.modelName };
    const blocks: Block[] = [];
    let usage = { input_tokens: 0, output_tokens: 0, cache_read_input_tokens: 0 };
    let stopReason = 'end_turn';
    const sse = body.stream ? new EventStream(res) : undefined;
    const send = (type: string, data: object) => sse?.send({ type, ...data }, type);
    send('message_start', { message: { ...message, content: [], stop_reason: null, stop_sequence: null, usage } });

    try {
        for await (const e of events) {
            if (e.kind === 'reasoning')
                appendText('thinking', e.text);
            else if (e.kind === 'content')
                appendText('text', e.text);
            else if (e.kind === 'tool_call') {
                const block: Block = { type: 'tool_use', id: `toolu_${e.call.id.slice(5)}`, name: e.call.name,
                    input: e.call.arguments };
                openBlock({ ...block, input: {} });
                blocks.push(block);
                send('content_block_delta', { index: blocks.length - 1,
                    delta: { type: 'input_json_delta', partial_json: JSON.stringify(e.call.arguments) } });
            } else if (e.kind === 'done') {
                stopReason = { tool_calls: 'tool_use', length: 'max_tokens' }[e.finish as string] ?? 'end_turn';
                usage = { input_tokens: e.promptTokens - (e.stats.reused ?? 0), output_tokens: e.stats.produced,
                    cache_read_input_tokens: e.stats.reused ?? 0 };
            }
        }
    } catch (e) {
        if (!sse)
            throw e;
        send('error', { error: { type: 'api_error', ...getProblem(e) } });
        sse.end();
        return;
    }
    if (!sse) {
        sendJson(res, 200, { ...message, content: blocks, stop_reason: stopReason, stop_sequence: null, usage });
        return;
    }
    closeBlock();
    send('message_delta', { delta: { stop_reason: stopReason, stop_sequence: null }, usage });
    send('message_stop', {});
    sse.end();

    /** Adds thinking or answer text to the last block, starting a new block if the last is of another kind. */
    function appendText(type: 'thinking' | 'text', text: string) {
        let last = blocks.at(-1);
        if (last?.type !== type) {
            last = type === 'thinking' ? { type, thinking: '', signature: '' } : { type, text: '' };
            openBlock(last);
            blocks.push(last);
        }
        if (last.type === 'thinking')
            last.thinking += text;
        else if (last.type === 'text')
            last.text += text;
        send('content_block_delta', { index: blocks.length - 1,
            delta: type === 'thinking' ? { type: 'thinking_delta', thinking: text } : { type: 'text_delta', text } });
    }

    function openBlock(block: Block) {
        closeBlock();
        send('content_block_start', { index: blocks.length, content_block: block });
    }

    function closeBlock() {
        if (blocks.length)
            send('content_block_stop', { index: blocks.length - 1 });
    }
}

/** Answers `POST /v1/messages/count_tokens` without running the model. */
export async function handleCountTokens(host: ChatHost, req: IncomingMessage, res: ServerResponse) {
    const model = host.requireModel();
    const body = await readJson<AnthropicRequest>(req);
    sendJson(res, 200, { input_tokens: model.countTokens(fromAnthropic(body, model.family)) });
}

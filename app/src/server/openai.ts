import { type IncomingMessage, type ServerResponse } from 'node:http';

import { type OpenAIChatRequest } from '../base/dialects.ts';
import { type ToolActivity } from '../base/mcp-types.ts';
import { getProblem } from '../base/problems.ts';
import { fromOpenAI } from '../chat/messages.ts';
import { type ToolCall } from '../chat/output-parser.ts';
import { type ChatGenerator, type ChatHost, getSamplingOptions, makeId, openChat } from './chat-api.ts';
import { EventStream, readJson, sendJson } from './http.ts';

/** Answers `POST /v1/chat/completions` (OpenAI Chat Completions), streamed or not. Reasoning is returned as
 *  `reasoning_content`, the field llama.cpp and vLLM use. `getGenerator` may choose how the answer is generated for
 *  a request (the Chat page's `POST /api/chat` runs tools with it); the steps of running tools are returned as
 *  `strataq_tool` in chunks with an empty delta, or as the message's `strataq_tools`. */
export async function handleChatCompletions<B extends OpenAIChatRequest>(host: ChatHost, req: IncomingMessage,
    res: ServerResponse, getGenerator?: (body: B) => ChatGenerator | undefined) {
    const body = await readJson<B>(req);
    const conversation = fromOpenAI(body, host.requireModel().family);
    const { model, events } = await openChat(host, req, res, body, conversation, {
        ...getSamplingOptions(body),
        maxTokens: body.max_completion_tokens ?? body.max_tokens,
        wantLogprobs: !!body.logprobs, topLogprobs: body.top_logprobs,
    }, !!body.stream, getGenerator?.(body));
    const base = { id: makeId('chatcmpl-'), created: Math.floor(Date.now() / 1000), model: model.modelName };

    if (body.stream) {
        const sse = new EventStream(res);
        const chunk = (delta: object, finish: string | null = null, extra: object = {}) =>
            sse.send({ ...base, object: 'chat.completion.chunk', choices: [{ index: 0, delta, finish_reason: finish }],
                ...extra });
        chunk({ role: 'assistant', content: '' });
        let calls = 0;
        try {
            for await (const e of events) {
                if (e.kind === 'content')
                    chunk({ content: e.text });
                else if (e.kind === 'reasoning')
                    chunk({ reasoning_content: e.text });
                else if (e.kind === 'tool_call')
                    chunk({ tool_calls: [{ index: calls++, ...formatCall(e.call) }] });
                else if (e.kind === 'tool')
                    chunk({}, null, { strataq_tool: e.activity });
                else if (e.kind === 'done')
                    chunk({}, e.finish === 'cancel' ? 'stop' : e.finish, {
                        usage: getUsage(e.promptTokens, e.stats.produced, e.stats.reused),
                        timings: getTimings(e.stats.promptMs, e.stats.decodeMs, e.promptTokens, e.stats.produced),
                    });
            }
            sse.send('[DONE]');
        } catch (e) {
            sse.send({ error: { ...getProblem(e), type: 'api_error' } });
        } finally {
            sse.end();
        }
        return;
    }

    let content = '', reasoning = '', finish = 'stop', usage = {};
    const toolCalls: ToolCall[] = [];
    const toolActivity: ToolActivity[] = [];
    const logprobs: object[] = [];
    for await (const e of events) {
        if (e.kind === 'content')
            content += e.text;
        else if (e.kind === 'reasoning')
            reasoning += e.text;
        else if (e.kind === 'tool_call')
            toolCalls.push(e.call);
        else if (e.kind === 'tool')
            toolActivity.push(e.activity);
        else if (e.kind === 'logprob')
            logprobs.push({ token: e.token, logprob: e.logprob, top_logprobs: e.top });
        else if (e.kind === 'done') {
            finish = e.finish === 'cancel' ? 'stop' : e.finish;
            usage = getUsage(e.promptTokens, e.stats.produced, e.stats.reused);
        }
    }
    sendJson(res, 200, {
        ...base, object: 'chat.completion',
        choices: [{
            index: 0, finish_reason: finish,
            message: {
                role: 'assistant', content: content || (toolCalls.length ? null : ''),
                ...(reasoning ? { reasoning_content: reasoning } : {}),
                ...(toolCalls.length ? { tool_calls: toolCalls.map(formatCall) } : {}),
                ...(toolActivity.length ? { strataq_tools: toolActivity } : {}),
            },
            logprobs: body.logprobs ? { content: logprobs } : null,
        }],
        usage,
    });
}

/** Answers `GET /v1/models`. */
export function handleModels(host: { modelNames(): string[] }, res: ServerResponse) {
    sendJson(res, 200, {
        object: 'list',
        data: host.modelNames().map(id => ({ id, object: 'model', created: 0, owned_by: 'strataq' })),
    });
}

function formatCall(call: ToolCall) {
    return { id: call.id, type: 'function', function: { name: call.name, arguments: JSON.stringify(call.arguments) } };
}

function getUsage(prompt: number, completion: number, reused?: number) {
    return {
        prompt_tokens: prompt, completion_tokens: completion, total_tokens: prompt + completion,
        prompt_tokens_details: { cached_tokens: reused ?? 0 },
    };
}

/** Gets llama.cpp's `timings` object, which some clients show. */
function getTimings(promptMs: number, decodeMs: number, prompt: number, produced: number) {
    return {
        prompt_n: prompt, prompt_ms: promptMs, prompt_per_second: promptMs ? prompt / promptMs * 1000 : 0,
        predicted_n: produced, predicted_ms: decodeMs, predicted_per_second: decodeMs ? produced / decodeMs * 1000 : 0,
    };
}

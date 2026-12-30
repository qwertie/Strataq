import type {
    InferenceEvent,
    InferenceProvider,
    InferenceRequest,
    ProviderCapabilities,
    ProviderMessage,
    TurnMetrics,
} from '../types.js';
import { fetchJson, joinUrl, listProviderModels, type ProviderModels } from './models.js';
import { readSseEvents } from './sse.js';

/** Configuration options for `makeOpenAIProvider`. */
export interface OpenAIProviderOptions {
    id?: string;
    baseUrl: string;
    apiKey?: string;
    /** Default model. */
    model: string;
    /** Models offered by `listModels` (default: just `model`). */
    models?: ProviderModels;
    headers?: Record<string, string>;
    fetch?: typeof globalThis.fetch;
    capabilities?: ProviderCapabilities | (() => ProviderCapabilities);
    /** Endpoint path appended to `baseUrl` (default: `'/chat/completions'`). */
    path?: string;
    /** Extra fields merged into the JSON request body. */
    extraBody?: Record<string, unknown>;
}

/** Creates an OpenAI-compatible streaming `InferenceProvider` with append-only messages. */
export function makeOpenAIProvider(options: OpenAIProviderOptions): InferenceProvider {
    const fetchFn = options.fetch ?? globalThis.fetch;
    const url = joinUrl(options.baseUrl, options.path ?? '/chat/completions');

    return {
        id: options.id ?? 'openai',
        getCapabilities(): ProviderCapabilities {
            const resolved = typeof options.capabilities === 'function'
                ? options.capabilities()
                : options.capabilities;
            return { modelName: options.model, ...resolved };
        },
        listModels: signal => listProviderModels(options, async () => {
            const init = { headers: makeHeaders(), signal };
            const url = joinUrl(options.baseUrl, '/models');
            const list = await fetchJson<{ data?: { id: string }[] }>(fetchFn, url, init);
            return (list.data ?? []).map(({ id }) => ({ id }));
        }),
        async *streamChat(request: InferenceRequest): AsyncIterable<InferenceEvent> {
            const headers = makeHeaders();
            const body = buildOpenAIBody(options, request);
            const startTime = performance.now();
            let firstTokenTime: number | undefined;
            let streamedChunks = 0;
            const metrics: TurnMetrics = {};
            const pendingTools = new Map<number, PendingToolCall>();
            let finishReason: string | undefined;
            let reasoning = false;

            try {
                const res = await fetchFn(url, {
                    method: 'POST',
                    headers,
                    body: JSON.stringify(body),
                    signal: request.signal,
                });
                if (!res.ok) {
                    const errText = await res.text().catch(() => '');
                    throw new Error(`OpenAI request failed (${res.status}): ${errText || res.statusText}`);
                }
                if (!res.body) {
                    throw new Error('OpenAI response body is missing.');
                }

                for await (const frame of readSseEvents(res.body)) {
                    const raw = frame.data.trim();
                    if (raw === '' || raw === '[DONE]') {
                        if (raw === '[DONE]') {
                            break;
                        }
                        continue;
                    }
                    const chunk = parseJsonChunk(raw);
                    if (!chunk) {
                        continue;
                    }

                    applyUsageMetrics(metrics, chunk.usage);
                    applyTimingMetrics(metrics, chunk.timings);

                    const choice = chunk.choices?.[0];
                    if (!choice) {
                        continue;
                    }
                    if (choice.finish_reason) {
                        finishReason = choice.finish_reason;
                    }
                    const delta = choice.delta;
                    if (!delta) {
                        continue;
                    }

                    const reasoningText = delta.reasoning_content ?? delta.reasoning;
                    if (typeof reasoningText === 'string' && reasoningText.length > 0) {
                        firstTokenTime ??= performance.now();
                        streamedChunks += 1;
                        reasoning = true;
                        yield { kind: 'reasoning', text: reasoningText };
                    } else if (reasoning && (delta.content || delta.tool_calls?.length)) {
                        reasoning = false;
                        yield { kind: 'reasoning_end' };
                    }
                    if (typeof delta.content === 'string' && delta.content.length > 0) {
                        firstTokenTime ??= performance.now();
                        streamedChunks += 1;
                        yield { kind: 'content', text: delta.content };
                    }
                    if (delta.tool_calls && delta.tool_calls.length > 0) {
                        firstTokenTime ??= performance.now();
                        streamedChunks += 1;
                        accumulateToolCalls(pendingTools, delta.tool_calls);
                    }
                }
            } catch (err) {
                if (request.signal?.aborted) {
                    finalizeTimingMetrics(metrics, startTime, firstTokenTime, streamedChunks);
                    yield { kind: 'done', metrics, finish: 'cancel' };
                    return;
                }
                throw err;
            }

            const sortedIndexes = [...pendingTools.keys()].sort((a, b) => a - b);
            for (const index of sortedIndexes) {
                const pending = pendingTools.get(index);
                if (!pending) {
                    continue;
                }
                yield {
                    kind: 'tool_call',
                    id: pending.id || `call_${index}`,
                    name: pending.name,
                    arguments: parseToolArguments(pending.argsText),
                };
            }

            finalizeTimingMetrics(metrics, startTime, firstTokenTime, streamedChunks);
            const finish = resolveFinishReason(finishReason, pendingTools.size > 0, request.signal?.aborted);
            yield { kind: 'done', metrics, finish };
        },
    };

    function makeHeaders(): Record<string, string> {
        const headers: Record<string, string> = { 'Content-Type': 'application/json', ...options.headers };
        if (options.apiKey) {
            headers.Authorization = `Bearer ${options.apiKey}`;
        }
        return headers;
    }
}

interface PendingToolCall {
    id: string;
    name: string;
    argsText: string;
}

interface OpenAIMessagePart {
    type: 'text' | 'image_url';
    text?: string;
    image_url?: { url: string };
}

interface OpenAIToolCallWire {
    id: string;
    type: 'function';
    function: { name: string; arguments: string };
}

interface OpenAIMessageWire {
    role: 'system' | 'user' | 'assistant' | 'tool';
    content: string | OpenAIMessagePart[] | null;
    reasoning_content?: string;
    tool_calls?: OpenAIToolCallWire[];
    tool_call_id?: string;
}

interface OpenAIStreamToolCallDelta {
    index?: number;
    id?: string;
    function?: { name?: string; arguments?: string };
}

interface OpenAIStreamUsage {
    prompt_tokens?: number;
    completion_tokens?: number;
    prompt_tokens_details?: { cached_tokens?: number };
}

interface OpenAIStreamTimings {
    predicted_per_second?: number;
    predicted_n?: number;
    predicted_ms?: number;
    prompt_n?: number;
    prompt_ms?: number;
    cache_n?: number;
}

interface OpenAIStreamChunk {
    choices?: {
        delta?: {
            content?: string | null;
            reasoning_content?: string | null;
            reasoning?: string | null;
            tool_calls?: OpenAIStreamToolCallDelta[];
        };
        finish_reason?: string | null;
    }[];
    usage?: OpenAIStreamUsage;
    timings?: OpenAIStreamTimings;
}

function buildOpenAIBody(options: OpenAIProviderOptions, request: InferenceRequest): Record<string, unknown> {
    const body: Record<string, unknown> = {
        ...options.extraBody,
        model: request.model ?? options.model,
        messages: request.messages.map(convertMessageToOpenAI),
        stream: true,
        stream_options: { include_usage: true },
    };

    if (request.effort !== undefined) {
        body.reasoning_effort = request.effort;
    }
    if (request.temperature !== undefined) {
        body.temperature = request.temperature;
    }
    if (request.maxTokens !== undefined) {
        body.max_tokens = request.maxTokens;
    }
    if (request.tools && request.tools.length > 0) {
        body.tools = request.tools.map(tool => ({
            type: 'function',
            function: {
                name: tool.name,
                description: tool.description,
                parameters: tool.parameters,
            },
        }));
    }
    return body;
}

function convertMessageToOpenAI(msg: ProviderMessage): OpenAIMessageWire {
    if (msg.role === 'system') {
        return { role: 'system', content: msg.content };
    }
    if (msg.role === 'user') {
        if (msg.pictures && msg.pictures.length > 0) {
            const parts: OpenAIMessagePart[] = [];
            if (msg.content.length > 0) {
                parts.push({ type: 'text', text: msg.content });
            }
            for (const pic of msg.pictures) {
                parts.push({ type: 'image_url', image_url: { url: pic.url } });
            }
            return { role: 'user', content: parts };
        }
        return { role: 'user', content: msg.content };
    }
    if (msg.role === 'tool') {
        return {
            role: 'tool',
            tool_call_id: msg.toolCallId ?? '',
            // Some servers accept only a string here
            content: msg.note ? `${msg.content}\n✂ ${msg.note}` : msg.content,
        };
    }

    const wire: OpenAIMessageWire = {
        role: 'assistant',
        content: msg.content.length > 0 ? msg.content : (msg.toolCalls?.length ? null : ''),
    };
    if (msg.reasoning) {
        wire.reasoning_content = msg.reasoning;
    }
    if (msg.toolCalls && msg.toolCalls.length > 0) {
        wire.tool_calls = msg.toolCalls.map(tc => ({
            id: tc.id,
            type: 'function',
            function: {
                name: tc.name,
                arguments: JSON.stringify(tc.arguments),
            },
        }));
    }
    return wire;
}

function accumulateToolCalls(
    pendingTools: Map<number, PendingToolCall>,
    deltas: readonly OpenAIStreamToolCallDelta[],
) {
    for (const delta of deltas) {
        const idx = delta.index ?? 0;
        let existing = pendingTools.get(idx);
        if (!existing) {
            existing = { id: '', name: '', argsText: '' };
            pendingTools.set(idx, existing);
        }
        if (delta.id) {
            existing.id = delta.id;
        }
        if (delta.function?.name) {
            existing.name += delta.function.name;
        }
        if (delta.function?.arguments) {
            existing.argsText += delta.function.arguments;
        }
    }
}

function applyUsageMetrics(metrics: TurnMetrics, usage: OpenAIStreamUsage | undefined) {
    if (!usage) {
        return;
    }
    if (typeof usage.prompt_tokens === 'number') {
        metrics.promptTokens = usage.prompt_tokens;
    }
    if (typeof usage.completion_tokens === 'number') {
        metrics.outputTokens = usage.completion_tokens;
    }
    if (typeof usage.prompt_tokens_details?.cached_tokens === 'number') {
        metrics.cachedTokens = usage.prompt_tokens_details.cached_tokens;
    }
}

function applyTimingMetrics(metrics: TurnMetrics, timings: OpenAIStreamTimings | undefined) {
    if (!timings) {
        return;
    }
    if (typeof timings.predicted_per_second === 'number') {
        metrics.tokensPerSecond = timings.predicted_per_second;
    }
    if (typeof timings.predicted_n === 'number' && metrics.outputTokens === undefined) {
        metrics.outputTokens = timings.predicted_n;
    }
    if (typeof timings.predicted_ms === 'number') {
        metrics.decodeMs = timings.predicted_ms;
    }
    if (typeof timings.prompt_n === 'number' && metrics.promptTokens === undefined) {
        metrics.promptTokens = timings.prompt_n;
    }
    if (typeof timings.prompt_ms === 'number') {
        metrics.promptMs = timings.prompt_ms;
    }
    if (typeof timings.cache_n === 'number' && metrics.cachedTokens === undefined) {
        metrics.cachedTokens = timings.cache_n;
    }
}

function finalizeTimingMetrics(
    metrics: TurnMetrics,
    startTime: number,
    firstTokenTime: number | undefined,
    streamedChunks: number,
) {
    const endTime = performance.now();
    if (metrics.promptMs === undefined && firstTokenTime !== undefined) {
        metrics.promptMs = Math.max(0, firstTokenTime - startTime);
    }
    if (metrics.decodeMs === undefined && firstTokenTime !== undefined) {
        metrics.decodeMs = Math.max(0, endTime - firstTokenTime);
    }
    if (metrics.tokensPerSecond === undefined) {
        const tokenCount = metrics.outputTokens ?? streamedChunks;
        const decodeMs = metrics.decodeMs ?? Math.max(0, endTime - startTime);
        if (tokenCount > 0 && decodeMs > 0) {
            metrics.tokensPerSecond = tokenCount / (decodeMs / 1000);
        }
    }
}

function resolveFinishReason(
    reason: string | undefined,
    hasToolCalls: boolean,
    aborted: boolean | undefined,
): 'stop' | 'length' | 'tool_calls' | 'cancel' {
    if (aborted) {
        return 'cancel';
    }
    if (reason === 'tool_calls' || hasToolCalls) {
        return 'tool_calls';
    }
    if (reason === 'length') {
        return 'length';
    }
    return 'stop';
}

function parseJsonChunk(raw: string): OpenAIStreamChunk | undefined {
    try {
        const value: unknown = JSON.parse(raw);
        if (value && typeof value === 'object') {
            return value as OpenAIStreamChunk;
        }
        return undefined;
    } catch {
        return undefined;
    }
}

function parseToolArguments(raw: string): Record<string, unknown> {
    const trimmed = raw.trim();
    if (!trimmed) {
        return {};
    }
    try {
        const parsed: unknown = JSON.parse(trimmed);
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
            return parsed as Record<string, unknown>;
        }
        return { value: parsed };
    } catch {
        return { _raw: raw };
    }
}

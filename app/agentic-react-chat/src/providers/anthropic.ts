import type {
    EffortLevel,
    ImageAttachment,
    InferenceEvent,
    InferenceProvider,
    InferenceRequest,
    ModelInfo,
    ProviderCapabilities,
    ProviderMessage,
    TurnMetrics,
} from '../types.js';
import { fetchJson, joinUrl, listProviderModels, type ProviderModels } from './models.js';
import { readSseEvents } from './sse.js';

const THINKING_BUDGETS = { minimal: 1024, low: 1024, medium: 4096, high: 8192, xhigh: 16384, max: 32768 };

/** Configuration options for `makeAnthropicProvider`. */
export interface AnthropicProviderOptions {
    id?: string;
    baseUrl: string;
    apiKey?: string;
    /** Default model. */
    model: string;
    /** Models offered by `listModels` (default: just `model`). */
    models?: ProviderModels;
    /** Value sent in the `anthropic-version` header (default: `'2023-06-01'`). */
    anthropicVersion?: string;
    /** Default `max_tokens` when `request.maxTokens` is omitted (default: `4096`). */
    maxTokens?: number;
    headers?: Record<string, string>;
    fetch?: typeof globalThis.fetch;
    capabilities?: ProviderCapabilities | (() => ProviderCapabilities);
    /** Endpoint path appended to `baseUrl` (default: `'/v1/messages'`). */
    path?: string;
}

/** Creates an Anthropic Messages API streaming `InferenceProvider`. */
export function makeAnthropicProvider(options: AnthropicProviderOptions): InferenceProvider {
    const fetchFn = options.fetch ?? globalThis.fetch;
    const url = joinUrl(options.baseUrl, options.path ?? '/v1/messages');

    return {
        id: options.id ?? 'anthropic',
        getCapabilities(): ProviderCapabilities {
            const resolved = typeof options.capabilities === 'function'
                ? options.capabilities()
                : options.capabilities;
            return { modelName: options.model, ...resolved };
        },
        // Without an effort, `buildAnthropicBody` asks for no thinking budget
        listModels: async signal => (await listProviderModels(options, async () => {
            const init = { headers: makeHeaders(), signal };
            const url = joinUrl(options.baseUrl, '/v1/models?limit=1000');
            const list = await fetchJson<{ data?: { id: string; display_name?: string }[] }>(fetchFn, url, init);
            return (list.data ?? []).map(({ id, display_name: name }) => ({ id, name }));
        })).map((model): ModelInfo => ({ defaultEffort: 'none', ...model })),
        async *streamChat(request: InferenceRequest): AsyncIterable<InferenceEvent> {
            const headers = makeHeaders();
            const body = buildAnthropicBody(options, request);
            const startTime = performance.now();
            let firstTokenTime: number | undefined;
            let streamedChunks = 0;
            const metrics: TurnMetrics = {};
            const pendingTools = new Map<number, PendingToolUse>();
            let emittedToolCalls = 0;
            let stopReason: string | undefined;
            let thinkingIndex: number | undefined;

            try {
                const res = await fetchFn(url, {
                    method: 'POST',
                    headers,
                    body: JSON.stringify(body),
                    signal: request.signal,
                });
                if (!res.ok) {
                    const errText = await res.text().catch(() => '');
                    throw new Error(`Anthropic request failed (${res.status}): ${errText || res.statusText}`);
                }
                if (!res.body) {
                    throw new Error('Anthropic response body is missing.');
                }

                for await (const frame of readSseEvents(res.body)) {
                    const payload = parseAnthropicPayload(frame.data);
                    if (!payload) {
                        continue;
                    }
                    const eventType = payload.type ?? frame.event;

                    if (eventType === 'message_start') {
                        applyAnthropicUsage(metrics, payload.message?.usage);
                    } else if (eventType === 'content_block_start') {
                        const block = payload.content_block;
                        if (block?.type === 'tool_use' && typeof payload.index === 'number') {
                            pendingTools.set(payload.index, {
                                id: block.id ?? `toolu_${payload.index}`,
                                name: block.name ?? '',
                                argsText: '',
                            });
                        }
                    } else if (eventType === 'content_block_delta') {
                        const delta = payload.delta;
                        if (!delta) {
                            continue;
                        }
                        if (delta.type === 'text_delta' && typeof delta.text === 'string' && delta.text.length > 0) {
                            firstTokenTime ??= performance.now();
                            streamedChunks += 1;
                            yield { kind: 'content', text: delta.text };
                        } else if (
                            delta.type === 'thinking_delta'
                            && typeof delta.thinking === 'string'
                            && delta.thinking.length > 0
                        ) {
                            firstTokenTime ??= performance.now();
                            streamedChunks += 1;
                            thinkingIndex = payload.index;
                            yield { kind: 'reasoning', text: delta.thinking };
                        } else if (
                            delta.type === 'input_json_delta'
                            && typeof delta.partial_json === 'string'
                            && typeof payload.index === 'number'
                        ) {
                            firstTokenTime ??= performance.now();
                            streamedChunks += 1;
                            const pending = pendingTools.get(payload.index);
                            if (pending) {
                                pending.argsText += delta.partial_json;
                            }
                        }
                    } else if (eventType === 'content_block_stop' && typeof payload.index === 'number') {
                        const pending = pendingTools.get(payload.index);
                        if (payload.index === thinkingIndex) {
                            thinkingIndex = undefined;
                            yield { kind: 'reasoning_end' };
                        } else if (pending) {
                            pendingTools.delete(payload.index);
                            emittedToolCalls += 1;
                            yield {
                                kind: 'tool_call',
                                id: pending.id,
                                name: pending.name,
                                arguments: parseToolInput(pending.argsText),
                            };
                        }
                    } else if (eventType === 'message_delta') {
                        if (payload.delta?.stop_reason) {
                            stopReason = payload.delta.stop_reason;
                        }
                        applyAnthropicUsage(metrics, payload.usage);
                    } else if (eventType === 'message_stop') {
                        break;
                    }
                }
            } catch (err) {
                if (request.signal?.aborted) {
                    finalizeTiming(metrics, startTime, firstTokenTime, streamedChunks);
                    yield { kind: 'done', metrics, finish: 'cancel' };
                    return;
                }
                throw err;
            }

            const remaining = [...pendingTools.keys()].sort((a, b) => a - b);
            for (const idx of remaining) {
                const pending = pendingTools.get(idx);
                if (!pending) {
                    continue;
                }
                emittedToolCalls += 1;
                yield {
                    kind: 'tool_call',
                    id: pending.id,
                    name: pending.name,
                    arguments: parseToolInput(pending.argsText),
                };
            }

            finalizeTiming(metrics, startTime, firstTokenTime, streamedChunks);
            const finish = resolveAnthropicFinish(stopReason, emittedToolCalls > 0, request.signal?.aborted);
            yield { kind: 'done', metrics, finish };
        },
    };

    function makeHeaders(): Record<string, string> {
        const headers: Record<string, string> = {
            'Content-Type': 'application/json',
            'anthropic-version': options.anthropicVersion ?? '2023-06-01',
            ...options.headers,
        };
        if (options.apiKey) {
            headers['x-api-key'] = options.apiKey;
        }
        return headers;
    }
}

interface PendingToolUse {
    id: string;
    name: string;
    argsText: string;
}

type AnthropicContentBlock =
    | { type: 'text'; text: string }
    | { type: 'image'; source: { type: 'base64'; media_type: string; data: string } | { type: 'url'; url: string } }
    | { type: 'tool_use'; id: string; name: string; input: Record<string, unknown> }
    | { type: 'tool_result'; tool_use_id: string; content: string | { type: 'text'; text: string }[] };

interface AnthropicMessageWire {
    role: 'user' | 'assistant';
    content: AnthropicContentBlock[];
}

interface AnthropicUsageWire {
    input_tokens?: number;
    output_tokens?: number;
    cache_read_input_tokens?: number;
}

interface AnthropicEventPayload {
    type?: string;
    index?: number;
    message?: { usage?: AnthropicUsageWire };
    content_block?: { type?: string; id?: string; name?: string };
    delta?: {
        type?: string;
        text?: string;
        thinking?: string;
        partial_json?: string;
        stop_reason?: string | null;
    };
    usage?: AnthropicUsageWire;
}

function buildAnthropicBody(options: AnthropicProviderOptions, request: InferenceRequest): Record<string, unknown> {
    const { system, messages } = convertMessagesToAnthropic(request.messages);
    const thinkingBudget = mapEffortToThinkingBudget(request.effort);
    let maxTokens = request.maxTokens ?? options.maxTokens ?? 4096;
    if (thinkingBudget !== undefined && maxTokens <= thinkingBudget) {
        maxTokens = thinkingBudget + 1024;
    }

    const body: Record<string, unknown> = {
        model: request.model ?? options.model,
        max_tokens: maxTokens,
        stream: true,
        messages,
    };

    if (system) {
        body.system = system;
    }
    if (thinkingBudget !== undefined) {
        body.thinking = { type: 'enabled', budget_tokens: thinkingBudget };
    }
    if (request.temperature !== undefined && thinkingBudget === undefined) {
        body.temperature = request.temperature;
    }
    if (request.tools && request.tools.length > 0) {
        body.tools = request.tools.map(tool => ({
            name: tool.name,
            description: tool.description,
            input_schema: tool.parameters,
        }));
    }
    return body;
}

function convertMessagesToAnthropic(
    messages: readonly ProviderMessage[],
): { system: string; messages: AnthropicMessageWire[] } {
    const systemParts: string[] = [];
    const out: AnthropicMessageWire[] = [];

    for (const msg of messages) {
        if (msg.role === 'system') {
            if (msg.content.trim().length > 0) {
                systemParts.push(msg.content);
            }
            continue;
        }
        if (msg.role === 'user') {
            const blocks: AnthropicContentBlock[] = [];
            if (msg.pictures) {
                for (const pic of msg.pictures) {
                    blocks.push(convertImageBlock(pic));
                }
            }
            if (msg.content.length > 0 || blocks.length === 0) {
                blocks.push({ type: 'text', text: msg.content });
            }
            pushMergedMessage(out, 'user', blocks);
        } else if (msg.role === 'tool') {
            const block: AnthropicContentBlock = {
                type: 'tool_result',
                tool_use_id: msg.toolCallId ?? '',
                content: msg.note
                    ? [{ type: 'text', text: msg.content }, { type: 'text', text: msg.note }]
                    : msg.content,
            };
            pushMergedMessage(out, 'user', [block]);
        } else {
            const blocks: AnthropicContentBlock[] = [];
            if (msg.content.length > 0) {
                blocks.push({ type: 'text', text: msg.content });
            }
            if (msg.toolCalls) {
                for (const tc of msg.toolCalls) {
                    blocks.push({
                        type: 'tool_use',
                        id: tc.id,
                        name: tc.name,
                        input: tc.arguments,
                    });
                }
            }
            // Reasoning isn't replayed, so a response cut off after thinking leaves nothing to send
            if (blocks.length > 0) {
                pushMergedMessage(out, 'assistant', blocks);
            }
        }
    }

    return { system: systemParts.join('\n\n'), messages: out };
}

function pushMergedMessage(
    list: AnthropicMessageWire[],
    role: 'user' | 'assistant',
    blocks: AnthropicContentBlock[],
) {
    const last = list[list.length - 1];
    if (last && last.role === role) {
        last.content.push(...blocks);
    } else {
        list.push({ role, content: blocks });
    }
}

function convertImageBlock(pic: ImageAttachment): AnthropicContentBlock {
    const match = /^data:([^;,]+);base64,(.+)$/s.exec(pic.url);
    if (match) {
        return {
            type: 'image',
            source: {
                type: 'base64',
                media_type: pic.mimeType ?? match[1],
                data: match[2],
            },
        };
    }
    return {
        type: 'image',
        source: { type: 'url', url: pic.url },
    };
}

function mapEffortToThinkingBudget(effort: EffortLevel | undefined): number | undefined {
    return effort === undefined || effort === 'none' ? undefined : THINKING_BUDGETS[effort];
}

function applyAnthropicUsage(metrics: TurnMetrics, usage: AnthropicUsageWire | undefined) {
    if (!usage) {
        return;
    }
    if (typeof usage.input_tokens === 'number') {
        metrics.promptTokens = usage.input_tokens;
    }
    if (typeof usage.output_tokens === 'number') {
        metrics.outputTokens = usage.output_tokens;
    }
    if (typeof usage.cache_read_input_tokens === 'number') {
        metrics.cachedTokens = usage.cache_read_input_tokens;
    }
}

function finalizeTiming(
    metrics: TurnMetrics,
    startTime: number,
    firstTokenTime: number | undefined,
    streamedChunks: number,
) {
    const endTime = performance.now();
    if (firstTokenTime !== undefined) {
        metrics.promptMs = Math.max(0, firstTokenTime - startTime);
        metrics.decodeMs = Math.max(0, endTime - firstTokenTime);
    }
    const tokenCount = metrics.outputTokens ?? streamedChunks;
    const decodeMs = metrics.decodeMs ?? Math.max(0, endTime - startTime);
    if (tokenCount > 0 && decodeMs > 0) {
        metrics.tokensPerSecond = tokenCount / (decodeMs / 1000);
    }
}

function resolveAnthropicFinish(
    stopReason: string | undefined,
    hasToolCalls: boolean,
    aborted: boolean | undefined,
): 'stop' | 'length' | 'tool_calls' | 'cancel' {
    if (aborted) {
        return 'cancel';
    }
    if (stopReason === 'tool_use' || hasToolCalls) {
        return 'tool_calls';
    }
    if (stopReason === 'max_tokens') {
        return 'length';
    }
    return 'stop';
}

function parseAnthropicPayload(raw: string): AnthropicEventPayload | undefined {
    const trimmed = raw.trim();
    if (!trimmed) {
        return undefined;
    }
    try {
        const parsed: unknown = JSON.parse(trimmed);
        if (parsed && typeof parsed === 'object') {
            return parsed as AnthropicEventPayload;
        }
        return undefined;
    } catch {
        return undefined;
    }
}

function parseToolInput(raw: string): Record<string, unknown> {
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

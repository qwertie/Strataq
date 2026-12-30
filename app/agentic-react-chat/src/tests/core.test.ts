import 'fake-indexeddb/auto';
import { afterEach, describe, expect, it, vi } from 'vitest';

import type { FollowupMode } from '../core/ArcEngine.js';
import { ArcViewModel, type ArcViewModelOptions } from '../core/ArcViewModel.js';
import { makeFilePane, makeSearchPane } from '../core/panes.js';
import { buildSystemPrompt, DEFAULT_CALLOUT_GUIDANCE } from '../core/system-prompt.js';
import { ThreadViewModel } from '../core/ThreadViewModel.js';
import type { LocalEngine } from '../core/LocalEngine.js';
import { TurnRunner } from '../core/TurnRunner.js';
import { executeToolCall, makeApiHarness } from '../harnesses/api-harness.js';
import {
    estimateTokens, getToolResultBudget, limitToolResult, MAX_TOOL_RESULT_TOKENS,
} from '../harnesses/tool-result-limit.js';
import { makeAnthropicProvider } from '../providers/anthropic.js';
import { makeOpenAIProvider } from '../providers/openai.js';
import { readSseEvents } from '../providers/sse.js';
import { makeIndexedDBStore } from '../store/indexeddb-store.js';
import { makeMemoryStore } from '../store/memory-store.js';
import { makeMemorySettingsStorage, SettingsStore } from '../store/settings-store.js';
import { getToolCalls, getTurnText } from '../turns.js';
import type {
    AgentHarness,
    AgentRunRequest,
    AgentSessionOptions,
    ChatTurn,
    InferenceEvent,
    InferenceProvider,
    InferenceRequest,
    ProviderCapabilities,
    ProviderMessage,
    QuestionRecord,
    ToolDefinition,
    ToolPlugin,
    TurnMetrics,
    WorkspaceTools,
} from '../types.js';
import { getQuestions, makeTextTurn, summarizeTurn } from './turn-helpers.js';

afterEach(() => {
    localStorage.clear();
});

describe('readSseEvents', () => {
    it('parses LF, CRLF, comments, event names, and multi-line data across split chunks', async () => {
        const encoder = new TextEncoder();
        const raw = [
            ': keepalive comment\r\n',
            'event: greeting\r\n',
            'data: line one\r\n',
            'data: line two\r\n',
            '\r\n',
            'data: {"ok":true}\n',
            '\n',
            'event: final\n',
            'data: café trailing',
        ].join('');

        // Slice into tiny chunks including splitting CRLF and multi-byte UTF-8.
        const fullBytes = encoder.encode(raw);
        const stream = new ReadableStream<Uint8Array>({
            start(controller) {
                for (let i = 0; i < fullBytes.length; i += 3) {
                    controller.enqueue(fullBytes.slice(i, i + 3));
                }
                controller.close();
            },
        });

        const events = [];
        for await (const ev of readSseEvents(stream)) {
            events.push(ev);
        }

        expect(events).toEqual([
            { event: 'greeting', data: 'line one\nline two' },
            { data: '{"ok":true}' },
            { event: 'final', data: 'café trailing' },
        ]);
    });
});

describe('makeOpenAIProvider', () => {
    it('sends append-only messages and streams content, reasoning, tool_calls, and timings', async () => {
        let capturedUrl = '';
        let capturedHeaders: Record<string, string> = {};
        let capturedBody: Record<string, unknown> = {};

        const sseFrames = [
            `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: 'Think ' } }] })}\n\n`,
            `data: ${JSON.stringify({ choices: [{ delta: { reasoning: 'more.' } }] })}\n\n`,
            `data: ${JSON.stringify({ choices: [{ delta: { content: 'Checking file.' } }] })}\n\n`,
            `data: ${JSON.stringify({
                choices: [{
                    delta: {
                        tool_calls: [{ index: 0, id: 'call_1', function: { name: 'read_file', arguments: '{"pa' } }],
                    },
                }],
            })}\n\n`,
            `data: ${JSON.stringify({
                choices: [{
                    delta: {
                        tool_calls: [{ index: 0, function: { arguments: 'th":"a.txt"}' } }],
                    },
                    finish_reason: 'tool_calls',
                }],
            })}\n\n`,
            `data: ${JSON.stringify({
                choices: [],
                usage: {
                    prompt_tokens: 120,
                    completion_tokens: 30,
                    prompt_tokens_details: { cached_tokens: 80 },
                },
                timings: {
                    predicted_per_second: 94.5,
                    predicted_n: 30,
                    prompt_ms: 15,
                    predicted_ms: 317,
                },
            })}\n\n`,
            'data: [DONE]\n\n',
        ];

        const mockFetch = makeMockFetch(sseFrames, (url, init) => {
            capturedUrl = url;
            capturedHeaders = (init?.headers ?? {}) as Record<string, string>;
            capturedBody = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>;
        });

        const provider = makeOpenAIProvider({
            baseUrl: 'http://127.0.0.1:8080/v1/',
            apiKey: 'secret-key',
            model: 'qwen-test',
            extraBody: { seed: 42 },
            capabilities: () => ({ supportsVision: true, maxContext: 32768, maxConcurrency: 2 }),
            fetch: mockFetch,
        });

        expect(provider.getCapabilities?.()).toEqual({
            modelName: 'qwen-test',
            supportsVision: true,
            maxContext: 32768,
            maxConcurrency: 2,
        });

        const messages: ProviderMessage[] = [
            { role: 'system', content: 'Be helpful.' },
            {
                role: 'user',
                content: 'Look at this image',
                pictures: [{ url: 'data:image/png;base64,AAAA', mimeType: 'image/png' }],
            },
            {
                role: 'assistant',
                content: '',
                reasoning: 'Prior thought',
                toolCalls: [{ id: 'prev_1', name: 'ping', arguments: { x: 1 } }],
            },
            { role: 'tool', toolCallId: 'prev_1', content: 'pong' },
        ];

        const events = await collectEvents(provider.streamChat({
            messages,
            effort: 'high',
            temperature: 0.2,
            maxTokens: 512,
            tools: [{
                name: 'read_file',
                description: 'Read a file',
                parameters: { type: 'object', properties: { path: { type: 'string' } } },
            }],
        }));

        expect(capturedUrl).toBe('http://127.0.0.1:8080/v1/chat/completions');
        expect(capturedHeaders.Authorization).toBe('Bearer secret-key');
        expect(capturedBody.model).toBe('qwen-test');
        expect(capturedBody.seed).toBe(42);
        expect(capturedBody.reasoning_effort).toBe('high');
        expect(capturedBody.temperature).toBe(0.2);
        expect(capturedBody.max_tokens).toBe(512);
        expect(capturedBody.stream).toBe(true);
        expect(capturedBody.stream_options).toEqual({ include_usage: true });
        expect(capturedBody.messages).toEqual([
            { role: 'system', content: 'Be helpful.' },
            {
                role: 'user',
                content: [
                    { type: 'text', text: 'Look at this image' },
                    { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } },
                ],
            },
            {
                role: 'assistant',
                content: null,
                reasoning_content: 'Prior thought',
                tool_calls: [{
                    id: 'prev_1',
                    type: 'function',
                    function: { name: 'ping', arguments: '{"x":1}' },
                }],
            },
            { role: 'tool', tool_call_id: 'prev_1', content: 'pong' },
        ]);

        expect(events).toEqual([
            { kind: 'reasoning', text: 'Think ' },
            { kind: 'reasoning', text: 'more.' },
            { kind: 'reasoning_end' },
            { kind: 'content', text: 'Checking file.' },
            { kind: 'tool_call', id: 'call_1', name: 'read_file', arguments: { path: 'a.txt' } },
            {
                kind: 'done',
                finish: 'tool_calls',
                metrics: {
                    promptTokens: 120,
                    outputTokens: 30,
                    cachedTokens: 80,
                    tokensPerSecond: 94.5,
                    promptMs: 15,
                    decodeMs: 317,
                },
            },
        ]);
    });

    it('falls back to client-side decode timing when server timings are absent', async () => {
        const sseFrames = [
            `data: ${JSON.stringify({ choices: [{ delta: { content: 'Hello ' } }] })}\n\n`,
            `data: ${JSON.stringify({ choices: [{ delta: { content: 'world' }, finish_reason: 'stop' }] })}\n\n`,
            `data: ${JSON.stringify({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 4 } })}\n\n`,
            'data: [DONE]\n\n',
        ];

        const provider = makeOpenAIProvider({
            baseUrl: 'http://localhost:8080',
            model: 'fallback-model',
            fetch: makeDelayedMockFetch(sseFrames, 5),
        });

        const events = await collectEvents(provider.streamChat({
            messages: [{ role: 'user', content: 'Hi' }],
        }));

        const done = events[events.length - 1];
        expect(done.kind).toBe('done');
        if (done.kind === 'done') {
            expect(done.finish).toBe('stop');
            expect(done.metrics.promptTokens).toBe(10);
            expect(done.metrics.outputTokens).toBe(4);
            expect(done.metrics.tokensPerSecond).toBeGreaterThan(0);
        }
    });
});

describe('makeAnthropicProvider', () => {
    it('converts messages, images, tool_use/tool_result, effort thinking, and streams SSE events', async () => {
        let capturedHeaders: Record<string, string> = {};
        let capturedBody: Record<string, unknown> = {};

        const sseFrames = [
            'event: message_start\n'
                + `data: ${JSON.stringify({
                    type: 'message_start',
                    message: { usage: { input_tokens: 55, cache_read_input_tokens: 20, output_tokens: 1 } },
                })}\n\n`,
            'event: content_block_delta\n'
                + `data: ${JSON.stringify({
                    type: 'content_block_delta',
                    index: 0,
                    delta: { type: 'thinking_delta', thinking: 'Reasoning step.' },
                })}\n\n`,
            'event: content_block_stop\n'
                + `data: ${JSON.stringify({ type: 'content_block_stop', index: 0 })}\n\n`,
            'event: content_block_delta\n'
                + `data: ${JSON.stringify({
                    type: 'content_block_delta',
                    index: 1,
                    delta: { type: 'text_delta', text: 'Answer text.' },
                })}\n\n`,
            'event: content_block_start\n'
                + `data: ${JSON.stringify({
                    type: 'content_block_start',
                    index: 2,
                    content_block: { type: 'tool_use', id: 'toolu_1', name: 'lookup' },
                })}\n\n`,
            'event: content_block_delta\n'
                + `data: ${JSON.stringify({
                    type: 'content_block_delta',
                    index: 2,
                    delta: { type: 'input_json_delta', partial_json: '{"q":' },
                })}\n\n`,
            'event: content_block_delta\n'
                + `data: ${JSON.stringify({
                    type: 'content_block_delta',
                    index: 2,
                    delta: { type: 'input_json_delta', partial_json: '"cats"}' },
                })}\n\n`,
            'event: content_block_stop\n'
                + `data: ${JSON.stringify({ type: 'content_block_stop', index: 2 })}\n\n`,
            'event: message_delta\n'
                + `data: ${JSON.stringify({
                    type: 'message_delta',
                    delta: { stop_reason: 'tool_use' },
                    usage: { output_tokens: 18 },
                })}\n\n`,
            'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        ];

        const provider = makeAnthropicProvider({
            baseUrl: 'https://api.anthropic.com',
            apiKey: 'ant-key',
            model: 'claude-test',
            fetch: makeDelayedMockFetch(sseFrames, 2, (_url, init) => {
                capturedHeaders = (init?.headers ?? {}) as Record<string, string>;
                capturedBody = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>;
            }),
        });

        const events = await collectEvents(provider.streamChat({
            effort: 'medium',
            messages: [
                { role: 'system', content: 'System prompt' },
                {
                    role: 'user',
                    content: 'See pic',
                    pictures: [{ url: 'data:image/jpeg;base64,/9j/4AAQ', mimeType: 'image/jpeg' }],
                },
                {
                    role: 'assistant',
                    content: 'Running two tools',
                    toolCalls: [
                        { id: 't1', name: 'a', arguments: { n: 1 } },
                        { id: 't2', name: 'b', arguments: { n: 2 } },
                    ],
                },
                { role: 'tool', toolCallId: 't1', content: 'res1' },
                { role: 'tool', toolCallId: 't2', content: 'res2' },
                { role: 'assistant', content: '', reasoning: 'Cut off by a follow-up' },
                { role: 'user', content: 'Follow-up' },
            ],
            tools: [{
                name: 'lookup',
                description: 'Lookup term',
                parameters: { type: 'object', properties: { q: { type: 'string' } } },
            }],
        }));

        expect(capturedHeaders['x-api-key']).toBe('ant-key');
        expect(capturedHeaders['anthropic-version']).toBe('2023-06-01');
        expect(capturedBody.system).toBe('System prompt');
        expect(capturedBody.thinking).toEqual({ type: 'enabled', budget_tokens: 4096 });
        expect(capturedBody.max_tokens).toBe(5120);
        expect(capturedBody.messages).toEqual([
            {
                role: 'user',
                content: [
                    { type: 'image', source: { type: 'base64', media_type: 'image/jpeg', data: '/9j/4AAQ' } },
                    { type: 'text', text: 'See pic' },
                ],
            },
            {
                role: 'assistant',
                content: [
                    { type: 'text', text: 'Running two tools' },
                    { type: 'tool_use', id: 't1', name: 'a', input: { n: 1 } },
                    { type: 'tool_use', id: 't2', name: 'b', input: { n: 2 } },
                ],
            },
            {
                role: 'user',
                content: [
                    { type: 'tool_result', tool_use_id: 't1', content: 'res1' },
                    { type: 'tool_result', tool_use_id: 't2', content: 'res2' },
                    { type: 'text', text: 'Follow-up' },
                ],
            },
        ]);

        expect(events.slice(0, 4)).toEqual([
            { kind: 'reasoning', text: 'Reasoning step.' },
            { kind: 'reasoning_end' },
            { kind: 'content', text: 'Answer text.' },
            { kind: 'tool_call', id: 'toolu_1', name: 'lookup', arguments: { q: 'cats' } },
        ]);
        const done = events[4];
        expect(done.kind).toBe('done');
        if (done.kind === 'done') {
            expect(done.finish).toBe('tool_calls');
            expect(done.metrics.promptTokens).toBe(55);
            expect(done.metrics.outputTokens).toBe(18);
            expect(done.metrics.cachedTokens).toBe(20);
            expect(done.metrics.tokensPerSecond).toBeGreaterThan(0);
        }
    });
});

describe('model lists', () => {
    it('offers the configured models with the default model marked and listed', async () => {
        const provider = makeOpenAIProvider({
            baseUrl: 'http://x', model: 'b', models: ['a', { id: 'b', efforts: ['low'] }],
        });
        expect(await provider.listModels!()).toEqual([{ id: 'a' }, { id: 'b', efforts: ['low'], isDefault: true }]);
        const single = makeOpenAIProvider({ baseUrl: 'http://x', model: 'only' });
        expect(await single.listModels!()).toEqual([{ id: 'only', isDefault: true }]);
    });

    it('fetches the server\'s models and sends the requested model', async () => {
        const urls: string[] = [];
        const fetch = makeJsonFetch({ data: [{ id: 'claude-x', display_name: 'Claude X' }] }, url => urls.push(url));
        const provider = makeAnthropicProvider({
            baseUrl: 'http://x', apiKey: 'k', model: 'claude-y', models: 'fetch', fetch,
        });
        expect(await provider.listModels!()).toEqual([
            { id: 'claude-y', isDefault: true, defaultEffort: 'none' },
            { id: 'claude-x', name: 'Claude X', defaultEffort: 'none' },
        ]);
        expect(urls).toEqual(['http://x/v1/models?limit=1000']);

        let body: Record<string, unknown> = {};
        const streamFetch = makeMockFetch([], (_url, init) => {
            body = JSON.parse(String(init?.body));
        });
        const streaming = makeAnthropicProvider({ baseUrl: 'http://x', model: 'claude-y', fetch: streamFetch });
        await collectEvents(streaming.streamChat({ messages: [{ role: 'user', content: 'Hi' }], model: 'claude-x' }));
        expect(body.model).toBe('claude-x');
    });
});

describe('buildSystemPrompt', () => {
    it('assembles default callout guidance, plugin fragments, native overrides, and user prompt', () => {
        const fakeWorkspace = { mode: 'browser' } as WorkspaceTools;
        const plugins: ToolPlugin[] = [
            { id: 'p1', tools: [], systemPromptFragment: 'Use search wisely.' },
            {
                id: 'p2',
                tools: [],
                systemPromptFragment: ({ workspace }) => `Workspace mode: ${workspace?.mode ?? 'none'}.`,
            },
        ];

        const defaultPrompt = buildSystemPrompt(undefined, plugins, { workspace: fakeWorkspace });
        expect(defaultPrompt).toContain(DEFAULT_CALLOUT_GUIDANCE);
        expect(defaultPrompt).toContain('[!TIP]');
        expect(defaultPrompt).toContain('[!WARNING]');
        expect(defaultPrompt).toContain('[!NOTE]');
        expect(defaultPrompt).toContain('<details>');
        expect(defaultPrompt).toContain('[^1]: ');
        expect(defaultPrompt).toContain('^[The note.]');
        expect(defaultPrompt).toContain('Use search wisely.');
        expect(defaultPrompt).toContain('Workspace mode: browser.');

        const withUser = buildSystemPrompt({ user: 'Speak concisely.' }, plugins, { workspace: fakeWorkspace });
        expect(withUser.endsWith('\n\nSpeak concisely.')).toBe(true);

        const customString = buildSystemPrompt({ native: 'Custom native.', user: 'User part.' }, plugins);
        expect(customString).toBe('Custom native.\n\nUser part.');

        const customFn = buildSystemPrompt({
            native: fragments => `COUNT=${fragments.length}\n${fragments[1]}`,
        }, plugins);
        expect(customFn).toBe('COUNT=3\nUse search wisely.');
    });
});

describe('ArcViewModel', () => {
    it('runs multi-round tool loops while preserving an append-only KV-cache prefix', async () => {
        const recordedCalls: InferenceRequest[] = [];
        let callIndex = 0;

        const provider: InferenceProvider = {
            id: 'mock',
            getCapabilities: () => ({ maxContext: 8192, maxConcurrency: 1 }),
            async *streamChat(request) {
                recordedCalls.push({
                    ...request,
                    messages: structuredClone(request.messages),
                });
                callIndex += 1;
                if (callIndex === 1) {
                    yield { kind: 'reasoning', text: 'Need to add.' };
                    yield { kind: 'tool_call', id: 'c1', name: 'add', arguments: { a: 2, b: 3 } };
                    yield { kind: 'done', metrics: { promptTokens: 50, outputTokens: 10 }, finish: 'tool_calls' };
                } else if (callIndex === 2) {
                    yield { kind: 'content', text: 'The sum is 5.' };
                    yield { kind: 'done', metrics: { promptTokens: 70, outputTokens: 15 }, finish: 'stop' };
                } else {
                    yield { kind: 'content', text: 'Doubled is 10.' };
                    yield { kind: 'done', metrics: { promptTokens: 95, outputTokens: 12 }, finish: 'stop' };
                }
            },
        };

        const mathPlugin: ToolPlugin = {
            id: 'math',
            tools: [{
                name: 'add',
                description: 'Add two numbers',
                parameters: { type: 'object' },
                async execute(args) {
                    const sum = Number(args.a) + Number(args.b);
                    return { ok: true, text: String(sum) };
                },
            }],
        };

        const thread = await startChat({
            provider,
            autoTitle: false,
            plugins: [mathPlugin],
            systemPrompt: { native: 'System base' },
        });

        await thread.send('What is 2 + 3?');
        await thread.send('Now double it.');

        expect(recordedCalls).toHaveLength(3);
        const [call1, call2, call3] = recordedCalls;

        // Call 2 must strictly append onto Call 1's exact messages.
        expect(call2.messages.slice(0, call1.messages.length)).toEqual(call1.messages);
        expect(call2.messages.slice(call1.messages.length)).toEqual([
            {
                role: 'assistant',
                content: '',
                reasoning: 'Need to add.',
                toolCalls: [{ id: 'c1', name: 'add', arguments: { a: 2, b: 3 } }],
            },
            { role: 'tool', toolCallId: 'c1', content: '5', pictures: undefined },
        ]);

        // Call 3 (second user turn) must strictly append onto Call 2's exact messages!
        expect(call3.messages.slice(0, call2.messages.length)).toEqual(call2.messages);
        expect(call3.messages.slice(call2.messages.length)).toEqual([
            { role: 'assistant', content: 'The sum is 5.' },
            { role: 'user', content: 'Now double it.', pictures: undefined },
        ]);

        expect(thread.turns).toHaveLength(4);
        expect(thread.turns[1].parts.map(part => part.kind)).toEqual(['reasoning', 'tool', 'text']);
        expect(getToolCalls(thread.turns[1])[0].result?.text).toBe('5');
        expect(getTurnText(thread.turns[1])).toBe('The sum is 5.');
        expect(getTurnText(thread.turns[3])).toBe('Doubled is 10.');
        expect(thread.contextUsage).toEqual({ usedTokens: 107, maxTokens: 8192 });
        expect(thread.vm.catalog.threads[0].contextTokens).toBe(107);
    });

    it('Bug_2026_12_A: totals token metrics over every response of a tool loop', async () => {
        const { thread, store } = await runToolLoopWithMetrics([
            { promptTokens: 50, outputTokens: 10, decodeMs: 500, promptMs: 100 },
            { promptTokens: 70, outputTokens: 30, decodeMs: 1500, promptMs: 50 },
        ]);
        expect(thread.turns[1].metrics).toMatchObject({
            promptTokens: 70, outputTokens: 40, decodeMs: 2000, promptMs: 150, tokensPerSecond: 20,
        });
        const reopened = await restartChat(thread, { provider: makeIdleProvider(), store });
        expect(reopened.id).toBe(thread.id);
        expect(reopened.contextUsage.usedTokens).toBe(100);
    });

    it('Bug_2026_12_A: keeps only last-response sizes, and only measures speed over timed responses', async () => {
        const { thread } = await runToolLoopWithMetrics([
            { promptTokens: 50, cachedTokens: 40, outputTokens: 10, decodeMs: 1000 },
            { outputTokens: 30, tokensPerSecond: 7 },
        ]);
        const metrics = thread.turns[1].metrics!;
        expect(metrics).toMatchObject({ outputTokens: 40, tokensPerSecond: 7 });
        expect(metrics.promptTokens).toBeUndefined();
        expect(metrics.cachedTokens).toBeUndefined();
        expect(metrics.decodeMs).toBeUndefined();
    });

    it('generates titles by default, even when the provider is not concurrent', () => {
        const vm = new ArcViewModel({
            provider: makeSimpleProvider({ maxConcurrency: 1 }, () => 'Reply'),
            store: makeMemoryStore(),
            settingsStorage: makeMemorySettingsStorage(),
        });
        expect(vm.autoTitleEnabled).toBe(true);
    });

    it('obeys maxConcurrency for auto-title and never overwrites a manual rename', async () => {
        const singleVm = new ArcViewModel({
            provider: makeSimpleProvider({ maxConcurrency: 1 }, () => 'Reply'),
            store: makeMemoryStore(),
            settingsStorage: makeMemorySettingsStorage(),
            autoTitle: 'auto',
        });
        expect(singleVm.autoTitleEnabled).toBe(false);

        let resolveTitleGate!: () => void;
        const titleGate = new Promise<void>(resolve => {
            resolveTitleGate = resolve;
        });
        const titleRequests: InferenceRequest[] = [];

        const concurrentProvider: InferenceProvider = {
            id: 'concurrent',
            getCapabilities: () => ({ maxConcurrency: 4 }),
            async *streamChat(request) {
                if (request.maxTokens === 32 && !request.tools) {
                    titleRequests.push(request);
                    await titleGate;
                    yield { kind: 'content', text: '"Auto Generated Title"' };
                    yield { kind: 'done', metrics: {}, finish: 'stop' };
                    return;
                }
                yield { kind: 'content', text: 'Main answer' };
                yield { kind: 'done', metrics: {}, finish: 'stop' };
            },
        };

        const thread = await startChat({
            provider: concurrentProvider,
            plugins: [{
                id: 'dummy',
                tools: [{
                    name: 'noop',
                    description: 'noop',
                    parameters: {},
                    execute: async () => ({ ok: true, text: 'ok' }),
                }],
            }],
        });
        expect(thread.vm.autoTitleEnabled).toBe(true);

        await thread.send('Explain quantum tunneling');
        expect(titleRequests).toHaveLength(1);
        expect(titleRequests[0].tools).toBeUndefined();

        // User manually renames before the slow auto-title finishes.
        await thread.vm.catalog.rename(thread.id, 'My Custom Title');
        resolveTitleGate();
        await flushMicrotasks();

        expect(thread.vm.catalog.threads.find(item => item.id === thread.id)?.title).toBe('My Custom Title');

        // On a second new thread without manual rename, auto-title applies cleanly.
        const second = await startChat({
            provider: makeSimpleProvider({ maxConcurrency: 2 }, req => (
                req.maxTokens === 32 ? 'Quantum Tunneling Basics' : 'Answer'
            )),
        });
        await second.send('Tell me about tunneling');
        await flushMicrotasks();
        expect(second.vm.catalog.threads[0].title).toBe('Quantum Tunneling Basics');
    });

    it('captures effort and workingFolder at send time despite mid-run UI changes', async () => {
        let seenFolder: string | undefined;
        let seenEffort: string | undefined;
        let releaseTool!: () => void;
        const toolPaused = new Promise<void>(resolve => {
            releaseTool = resolve;
        });
        let toolStarted!: () => void;
        const toolStartedPromise = new Promise<void>(resolve => {
            toolStarted = resolve;
        });

        let round = 0;
        const provider: InferenceProvider = {
            id: 'capture-test',
            async *streamChat(request) {
                round += 1;
                seenEffort = request.effort;
                if (round === 1) {
                    yield { kind: 'tool_call', id: 'tc1', name: 'inspect', arguments: {} };
                    yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
                } else {
                    yield { kind: 'content', text: 'Done' };
                    yield { kind: 'done', metrics: {}, finish: 'stop' };
                }
            },
        };

        const plugin: ToolPlugin = {
            id: 'fs',
            tools: [{
                name: 'inspect',
                description: 'Inspect folder',
                parameters: {},
                async execute(_args, ctx) {
                    toolStarted();
                    await toolPaused;
                    seenFolder = ctx.workingFolder;
                    return { ok: true, text: `folder=${ctx.workingFolder}` };
                },
            }],
        };

        const thread = await startChat({
            provider,
            autoTitle: false,
            plugins: [plugin],
            initialWorkingFolder: '/repo/a',
        });
        thread.setEffort('high');

        const sendPromise = thread.send('Inspect repo');
        await toolStartedPromise;

        // Mutate UI settings mid-run.
        thread.setEffort('low');
        thread.setWorkingFolder('/repo/b');
        releaseTool();
        await sendPromise;

        expect(seenFolder).toBe('/repo/a');
        expect(seenEffort).toBe('high');
        expect(thread.turns[0].effort).toBe('high');
        expect(thread.turns[0].workingFolder).toBe('/repo/a');
        expect(thread.workingFolder).toBe('/repo/b');
    });

    it('Regression_2026_12_contextAfterRewind restores or clears the cached context count', async () => {
        const { provider } = makeScriptedProvider(async function* (_request, call) {
            yield { kind: 'done', metrics: { promptTokens: call * 100, outputTokens: 5 }, finish: 'stop' };
        });
        const store = makeMemoryStore();
        const thread = await startChat({ provider, store, autoTitle: false });
        const catalog = thread.vm.catalog;
        await thread.send('First');
        await thread.send('Second');
        expect(catalog.threads[0].contextTokens).toBe(205);

        await thread.rewindTo(thread.turns[2].id);
        expect(catalog.threads[0].contextTokens).toBe(105);
        expect((await store.getThreadMeta(thread.id))?.contextTokens).toBe(105);

        await thread.rewindTo(thread.turns[0].id);
        expect(catalog.threads[0].contextTokens).toBeUndefined();
        await thread.send('Start again');
        expect(catalog.threads[0].contextTokens).toBe(305);
    });

    it('rewinds a conversation, restores the unsent prompt and pictures, and copies margin notes to it', async () => {
        const thread = await startChat({
            provider: makeSimpleProvider({ maxConcurrency: 1 }, () => 'Assistant reply'),
        });

        const pic = { url: 'data:image/png;base64,BBBB', name: 'chart.png' };
        await thread.send('First prompt');
        await thread.send('Second prompt with image', [pic]);

        const firstTurnId = thread.turns[0].id;
        const secondUserTurnId = thread.turns[2].id;

        thread.setBlockAnnotation(firstTurnId, 'p0', { highlight: 'yellow' });
        thread.setBlockAnnotation(secondUserTurnId, 'p0', { collapsed: true });
        const note1 = thread.addMarginNote(firstTurnId, 'p0', 'Remember this point');
        thread.addMarginNote(secondUserTurnId, 'p0', 'Will be pruned');

        thread.copyNoteToDraft(note1.id);
        expect(thread.draftText).toBe('Remember this point');
        expect(thread.annotations.notes.find(n => n.id === note1.id)?.copiedToChat).toBe(true);

        thread.updateMarginNote(note1.id, 'Updated margin note');
        expect(thread.annotations.notes.find(n => n.id === note1.id)?.text).toBe('Updated margin note');

        await thread.rewindTo(secondUserTurnId);
        expect(thread.turns).toHaveLength(2);
        expect(thread.draftText).toBe('Second prompt with image');
        expect(thread.draftPictures).toEqual([pic]);
        expect(thread.annotations.blocks[`${secondUserTurnId}:p0`]).toBeUndefined();
        expect(thread.annotations.blocks[`${firstTurnId}:p0`]).toEqual({ highlight: 'yellow' });
        expect(thread.annotations.notes.map(n => n.id)).toEqual([note1.id]);

        thread.deleteMarginNote(note1.id);
        expect(thread.annotations.notes).toHaveLength(0);
    });

    it('retries a failed request by replacing its empty turn', async () => {
        const { thread, calls } = await sendAndFail([async function* () {
            throw new Error('No model is loaded');
        }]);
        expect(thread.turns[1].error).toBe('No model is loaded');

        await thread.retry(thread.turns[1].id);
        expect(summarizeTurns(thread.turns)).toEqual(['go', 'A:Retried']);
        expect(calls[1].messages).toEqual(calls[0].messages);
    });

    it('retries a response that failed midway by continuing after its partial output', async () => {
        const { thread, calls } = await sendAndFail([async function* () {
            yield { kind: 'content', text: 'Partial' };
            throw new Error('Connection reset');
        }]);

        await thread.retry(thread.turns[1].id);
        expect(summarizeTurns(thread.turns)).toEqual(['go', 'A:Partial', 'A:Retried']);
        expect(thread.turns[1].error).toBe('Connection reset');
        expect(calls[1].messages.at(-1)).toMatchObject({ role: 'assistant', content: 'Partial' });
    });

    it('keeps text that failed after a tool round in the history it retries with', async () => {
        const { thread, calls } = await sendAndFail([
            async function* () {
                yield { kind: 'tool_call', id: 'c1', name: 'probe', arguments: {} };
                yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
            },
            async function* () {
                yield { kind: 'content', text: 'Partial after tool' };
                throw new Error('Connection reset');
            },
        ], [makeToolPlugin('probe', async () => ({ ok: true, text: 'probed' }))]);

        await thread.retry(thread.turns[1].id);
        expect(calls[2].messages.slice(-3)).toMatchObject([
            { role: 'assistant', toolCalls: [{ id: 'c1' }] },
            { role: 'tool', content: 'probed' },
            { role: 'assistant', content: 'Partial after tool' },
        ]);
    });

    it('retries only the failed last turn', async () => {
        const { thread, calls } = await sendAndFail([async function* () {
            throw new Error('Down');
        }]);
        await thread.retry(thread.turns[0].id);
        expect(calls).toHaveLength(1);
    });

    it('Regression_2026_12_13 retries without the tool calls of a response that broke off', async () => {
        const { thread, calls } = await sendAndFail([async function* () {
            yield { kind: 'tool_call', id: 'c1', name: 'probe', arguments: {} };
            throw new Error('Connection reset');
        }], [makeToolPlugin('probe', async () => ({ ok: true, text: 'probed' }))]);
        expect(getToolCalls(thread.turns[1])).toEqual([]);
        expect(thread.turns[1].parts).toEqual([]);

        await thread.retry(thread.turns[1].id);
        expect(summarizeTurns(thread.turns)).toEqual(['go', 'A:Retried']);
        expect(calls[1].messages).toEqual(calls[0].messages);
    });

    it('Bug_2026_12_toolRoundCap keeps a turn going for as many tool rounds as the model wants', async () => {
        const rounds = 30;
        const { provider, calls } = makeScriptedProvider(async function* (_request, call) {
            if (call <= rounds) {
                yield { kind: 'tool_call', id: `c${call}`, name: 'noop', arguments: {} };
                yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
                return;
            }
            yield* reply('Finished');
        });
        const noop = makeToolPlugin('noop', async () => ({ ok: true, text: 'ok' }));
        const thread = await startChat({ provider, autoTitle: false, plugins: [noop] });
        await thread.send('go');
        expect(calls).toHaveLength(rounds + 1);
        expect(getTurnText(thread.turns.at(-1)!)).toBe('Finished');
        expect(thread.turns.some(turn => turn.notice)).toBe(false);
    });

    it('Regression_2026_12_14 answers an async question answered while its tool runs', async () => {
        const gate = makeGate();
        const store = makeMemoryStore();
        const { provider, calls } = makeScriptedProvider(async function* (_request, call) {
            if (call === 1) {
                yield { kind: 'tool_call', id: 'c1', name: 'ask', arguments: {} };
                yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
                return;
            }
            yield* reply('Answered');
        });
        let questionId = '';
        const ask = makeToolPlugin('ask', async (_args, ctx) => {
            questionId = (await ctx.askUser({ question: 'Where?', async: true })).id;
            ctx.emitInlineHtml('<p>Still running</p>');
            await gate.promise;
            return { ok: true, text: 'asked' };
        });
        const thread = await startChat({ provider, store, autoTitle: false, plugins: [ask] });
        const run = thread.send('go');
        await vi.waitFor(() => expect(questionId).not.toBe(''));
        const before = thread.turns[1].parts;
        await thread.answerQuestion(questionId, 'Staging');
        expect(getQuestions({ ...thread.turns[1], parts: before })[0].status).toBe('pending');
        expect(getQuestions(thread.turns[1])[0]).toMatchObject({ status: 'answered', answer: 'Staging' });
        expect((await store.loadAllTurns(thread.id))[1].parts.at(-1)?.kind).toBe('inline-html');
        gate.open();
        await run;
        await vi.waitFor(() => expect(calls).toHaveLength(2));
        expect(calls[1].messages.at(-1)?.content).toContain('Staging');
        expect(getQuestions(thread.turns[1])[0]).toMatchObject({ status: 'answered', answer: 'Staging' });
    });

    it('Regression_2026_12_15 lets every tool of a round finish before a Send soon message', async () => {
        const gate = makeGate();
        const ran: string[] = [];
        const { provider, calls } = makeScriptedProvider(async function* (_request, call) {
            if (call === 1) {
                yield { kind: 'tool_call', id: 'c1', name: 'slow', arguments: {} };
                yield { kind: 'tool_call', id: 'c2', name: 'slow', arguments: {} };
                yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
                return;
            }
            yield* reply('Steered');
        });
        const slow = makeToolPlugin('slow', async () => {
            ran.push('slow');
            await gate.promise;
            return { ok: true, text: 'done' };
        });
        const thread = await startChat({
            provider, autoTitle: false, followupMode: 'soon', isFollowupPoint: () => true, plugins: [slow],
        });
        const run = thread.send('go');
        await vi.waitFor(() => expect(ran).toHaveLength(1));
        await thread.send('steer');
        gate.open();
        await run;
        expect(ran).toHaveLength(2);
        expect(calls[1].messages.slice(-3)).toMatchObject([
            { role: 'tool', toolCallId: 'c1', content: 'done' },
            { role: 'tool', toolCallId: 'c2', content: 'done' },
            { role: 'user', content: 'steer' },
        ]);
    });

    it('runs turns through a custom AgentHarness', async () => {
        const sessions: AgentSessionOptions[] = [];
        const requests: AgentRunRequest[] = [];
        const harness: AgentHarness = {
            id: 'fake',
            openSession(options) {
                sessions.push(options);
                return {
                    async *run(request) {
                        requests.push(request);
                        yield { kind: 'reasoning', text: 'Hmm' };
                        yield { kind: 'tool_start', id: 't1', name: 'Bash', arguments: { command: 'ls' } };
                        yield { kind: 'content', text: 'Listed.' };
                        yield { kind: 'tool_end', id: 't1', result: { ok: true, text: 'a.ts' } };
                        yield { kind: 'step_end' };
                        yield { kind: 'content', text: '' };
                        yield { kind: 'reasoning', text: '' };
                        yield { kind: 'content', text: 'Done.' };
                        yield { kind: 'metrics', metrics: { promptTokens: 10, outputTokens: 5 } };
                        yield { kind: 'notice', text: 'Note' };
                    },
                };
            },
            generateText: async () => '"Listing files"',
        };
        const thread = await startChat({
            harnesses: [harness],
            autoTitle: true,
            plugins: [makeToolPlugin('probe', async () => ({ ok: true, text: 'probed' }))],
            systemPrompt: { user: 'Be brief.' },
        });
        await thread.send('List files');
        await thread.send('Again');

        expect(sessions).toHaveLength(1);
        expect(sessions[0].tools.map(tool => tool.name)).toEqual(['probe']);
        expect(sessions[0].systemPrompt).toContain('Be brief.');
        expect(requests[1].history.map(getTurnText)).toEqual(['List files', 'Listed.\n\nDone.', 'Again']);
        expect(summarizeTurn(thread.turns[1])).toMatchObject({
            text: 'Listed.\n\nDone.',
            reasoning: 'Hmm',
            notice: 'Note',
            toolCalls: [{ id: 't1', name: 'Bash', running: false, result: { text: 'a.ts' } }],
        });
        expect(thread.turns[1].parts.map(part => part.kind)).toEqual(['reasoning', 'tool', 'text', 'text']);
        expect(thread.contextUsage.usedTokens).toBe(15);
        await vi.waitFor(() => expect(thread.vm.catalog.threads[0].title).toBe('Listing files'));
    });

    it('supports blocking timed ask_user questions (answer and timeout)', async () => {
        let capturedRecord: QuestionRecord | undefined;
        let questionCreated!: (id: string) => void;
        const waitForQuestion = new Promise<string>(resolve => {
            questionCreated = resolve;
        });

        let step = 0;
        const provider: InferenceProvider = {
            id: 'q-blocking',
            async *streamChat() {
                step += 1;
                if (step === 1) {
                    yield { kind: 'tool_call', id: 'q1', name: 'ask_blocking', arguments: { timeout: 5000 } };
                    yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
                } else if (step === 2) {
                    yield { kind: 'content', text: 'Got your answer.' };
                    yield { kind: 'done', metrics: {}, finish: 'stop' };
                } else if (step === 3) {
                    yield { kind: 'tool_call', id: 'q2', name: 'ask_blocking', arguments: { timeout: 30 } };
                    yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
                } else {
                    yield { kind: 'content', text: 'Timed out gracefully.' };
                    yield { kind: 'done', metrics: {}, finish: 'stop' };
                }
            },
        };

        const plugin: ToolPlugin = {
            id: 'ask',
            tools: [{
                name: 'ask_blocking',
                description: 'Ask user',
                parameters: {},
                async execute(args, ctx) {
                    const timeoutMs = Number(args.timeout);
                    const promise = ctx.askUser({
                        question: 'Pick a color?',
                        options: ['Red', 'Blue'],
                        expiresAt: Date.now() + timeoutMs,
                    });
                    // Wait a tick so the question record is stored on the turn.
                    await Promise.resolve();
                    const lastTurn = thread.turns[thread.turns.length - 1];
                    const qId = getQuestions(lastTurn).at(-1)?.id;
                    if (qId && timeoutMs > 100) {
                        questionCreated(qId);
                    }
                    capturedRecord = await promise;
                    return { ok: true, text: `${capturedRecord.status}:${capturedRecord.answer ?? ''}` };
                },
            }],
        };

        const thread = await startChat({ provider, autoTitle: false, plugins: [plugin] });

        const run1 = thread.send('Ask me something');
        const qId = await waitForQuestion;
        await thread.answerQuestion(qId, 'Blue', ['Blue']);
        await run1;

        expect(capturedRecord?.status).toBe('answered');
        expect(capturedRecord?.answer).toBe('Blue');
        expect(capturedRecord?.selectedOptions).toEqual(['Blue']);

        // Second prompt triggers a short timeout.
        await thread.send('Ask me with short timeout');
        expect(capturedRecord?.status).toBe('timed_out');
    });

    it('delivers non-blocking async ask_user answers when busy and via follow-up when idle', async () => {
        const seenRequests: InferenceRequest[] = [];
        let pendingToolRelease!: () => void;
        const holdSecondTool = new Promise<void>(resolve => {
            pendingToolRelease = resolve;
        });
        let secondToolEntered!: () => void;
        const waitSecondTool = new Promise<void>(resolve => {
            secondToolEntered = resolve;
        });

        let callNo = 0;
        const provider: InferenceProvider = {
            id: 'q-async',
            async *streamChat(request) {
                seenRequests.push({ ...request, messages: structuredClone(request.messages) });
                callNo += 1;
                if (callNo === 1) {
                    yield { kind: 'tool_call', id: 'a1', name: 'ask_async', arguments: { q: 'Busy Q?' } };
                    yield { kind: 'tool_call', id: 'w1', name: 'wait_step', arguments: {} };
                    yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
                } else if (callNo === 2) {
                    yield { kind: 'content', text: 'Handled busy answer.' };
                    yield { kind: 'done', metrics: {}, finish: 'stop' };
                } else if (callNo === 3) {
                    yield { kind: 'tool_call', id: 'a2', name: 'ask_async', arguments: { q: 'Idle Q?' } };
                    yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
                } else if (callNo === 4) {
                    yield { kind: 'content', text: 'Working without waiting.' };
                    yield { kind: 'done', metrics: {}, finish: 'stop' };
                } else {
                    yield { kind: 'content', text: 'Follow-up processed idle answer.' };
                    yield { kind: 'done', metrics: {}, finish: 'stop' };
                }
            },
        };

        const askedIds: string[] = [];
        const plugin: ToolPlugin = {
            id: 'async-ask',
            tools: [
                {
                    name: 'ask_async',
                    description: 'Ask async',
                    parameters: {},
                    async execute(args, ctx) {
                        const rec = await ctx.askUser({
                            question: String(args.q),
                            async: true,
                        });
                        askedIds.push(rec.id);
                        return { ok: true, text: JSON.stringify({ id: rec.id, status: rec.status }) };
                    },
                },
                {
                    name: 'wait_step',
                    description: 'Wait until released',
                    parameters: {},
                    async execute() {
                        secondToolEntered();
                        await holdSecondTool;
                        return { ok: true, text: 'waited' };
                    },
                },
            ],
        };

        const thread = await startChat({ provider, autoTitle: false, plugins: [plugin] });

        // Case 1: Answer arrives WHILE agent is still busy -> injected at next model-call boundary.
        const busyRun = thread.send('Start busy async flow');
        await waitSecondTool;
        expect(askedIds).toHaveLength(1);
        expect(thread.isBusy).toBe(true);

        await thread.answerQuestion(askedIds[0], 'Deploy to staging');
        pendingToolRelease();
        await busyRun;

        const round2Messages = seenRequests[1].messages;
        const injectedMsg = round2Messages[round2Messages.length - 1];
        expect(injectedMsg.role).toBe('user');
        expect(injectedMsg.content).toContain('Deploy to staging');

        // Case 2: Answer arrives WHILE agent is idle -> starts a follow-up turn.
        await thread.send('Start idle async flow');
        expect(thread.isBusy).toBe(false);
        expect(askedIds).toHaveLength(2);

        const turnsBeforeAnswer = thread.turns.length;
        await thread.answerQuestion(askedIds[1], 'Ship to prod');
        expect(thread.turns.length).toBe(turnsBeforeAnswer + 2);
        expect(getTurnText(thread.turns[thread.turns.length - 2])).toContain('Ship to prod');
        expect(getTurnText(thread.turns[thread.turns.length - 1])).toBe('Follow-up processed idle answer.');
    });

    it('guards deleting a busy thread and supports panes, archive/search, and deletion', async () => {
        let releaseStream!: () => void;
        const streamGate = new Promise<void>(resolve => {
            releaseStream = resolve;
        });
        let streamEntered!: () => void;
        const waitStream = new Promise<void>(resolve => {
            streamEntered = resolve;
        });

        const provider: InferenceProvider = {
            id: 'slow',
            async *streamChat() {
                streamEntered();
                await streamGate;
                yield { kind: 'content', text: 'Done' };
                yield { kind: 'done', metrics: {}, finish: 'stop' };
            },
        };

        const thread = await startChat({ provider, windowSize: 2 });
        const vm = thread.vm;
        const run = thread.send('Hold on');
        await waitStream;

        // Deleting while busy must be ignored.
        await vm.deleteThread(thread.id);
        expect(getThreadIds(vm)).toContain(thread.id);

        releaseStream();
        await run;

        // Panes.
        const panes = thread.panes;
        panes.open(makeFilePane('a.ts', 'a.ts'));
        panes.open(makeSearchPane('foo', 'Search'));
        const [file, search] = panes.panes;
        expect(panes.isOpen('right')).toBe(true);
        expect(panes.getActive('right')?.id).toBe(search.id);
        panes.select(file.id);
        expect(panes.getActive('right')?.id).toBe(file.id);
        panes.close(file.id);
        expect(panes.getActive('right')?.id).toBe(search.id);
        panes.close(search.id);
        expect(panes.isOpen('right')).toBe(false);

        // Search and archive; archiving the selected conversation selects another.
        await vm.catalog.setSearchQuery('Hold');
        expect(vm.catalog.searchHits).toHaveLength(1);
        await vm.archiveThread(thread.id, true);
        expect(getThreadIds(vm)).not.toContain(thread.id);
        expect(vm.activeId).not.toBe(thread.id);
        await vm.catalog.setShowArchived(true);
        expect(getThreadIds(vm)).toContain(thread.id);

        // Clean delete once idle.
        await vm.deleteThread(thread.id);
        expect(getThreadIds(vm)).not.toContain(thread.id);
    });

    it('loads earlier turn windows and sorts settled threads below active threads', async () => {
        const options = {
            provider: makeSimpleProvider({ maxConcurrency: 1 }, () => 'Reply'),
            store: makeMemoryStore(),
            settingsStorage: makeMemorySettingsStorage(),
            windowSize: 2,
        };
        const first = await startChat(options);
        await first.send('Message 1');
        await first.send('Message 2');
        await first.send('Message 3');

        const t1 = await restartChat(first, options);
        expect(t1.id).toBe(first.id);
        expect(t1.turns).toHaveLength(2);
        expect(t1.totalTurns).toBe(6);
        expect(t1.hasEarlierTurns).toBe(true);

        await t1.loadEarlierTurns();
        expect(t1.turns).toHaveLength(4);
        expect(t1.hasEarlierTurns).toBe(true);

        await t1.loadEarlierTurns();
        expect(t1.turns).toHaveLength(6);
        expect(t1.hasEarlierTurns).toBe(false);

        const t2 = await t1.vm.newThread();
        t2.setDraftText('Unsent');
        await t1.vm.catalog.setSettled(t2.id, true);
        expect(getThreadIds(t1.vm)).toEqual([t1.id, t2.id]);
    });

    it('Bug_2026_12_abortToolPairing preserves tool_call/tool_result pairing on abort', async () => {
        const capturedRequests: ProviderMessage[][] = [];
        let callIdx = 0;

        const provider: InferenceProvider = {
            id: 'abort-pair',
            async *streamChat(req) {
                capturedRequests.push([...req.messages]);
                callIdx += 1;
                if (callIdx === 1) {
                    yield { kind: 'tool_call', id: 'tc1', name: 'abort_me', arguments: {} };
                    yield { kind: 'tool_call', id: 'tc2', name: 'never_runs', arguments: {} };
                    yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
                    return;
                }
                yield { kind: 'content', text: 'recovered' };
                yield { kind: 'done', metrics: {}, finish: 'stop' };
            },
        };

        const plugin: ToolPlugin = {
            id: 'test',
            tools: [
                {
                    name: 'abort_me',
                    description: 'Aborts the run during execution.',
                    parameters: { type: 'object', properties: {} },
                    execute: async () => {
                        thread.stop();
                        return { ok: true, text: 'done 1' };
                    },
                },
                {
                    name: 'never_runs',
                    description: 'Should be marked cancelled when aborted.',
                    parameters: { type: 'object', properties: {} },
                    execute: async () => ({ ok: true, text: 'unexpected' }),
                },
            ],
        };

        const thread = await startChat({ provider, plugins: [plugin], autoTitle: false });
        await thread.send('Run two tools');
        await thread.send('Follow-up prompt');

        expect(capturedRequests).toHaveLength(2);
        const toolResults = capturedRequests[1].filter(m => m.role === 'tool');
        expect(toolResults.map(m => m.toolCallId)).toEqual(['tc1', 'tc2']);
    });

    it('Bug_2026_12_selectThreadRace ends on the conversation selected last, with its turns', async () => {
        const store = makeMemoryStore();
        const options = {
            provider: makeSimpleProvider({}, () => 'ok'),
            store,
            settingsStorage: makeMemorySettingsStorage(),
            autoTitle: false,
        };
        const a = await startChat(options);
        await a.send('a');
        const b = await a.vm.newThread();
        await b.send('b');

        const loadGate = makeGate();
        const loadWindow = store.loadWindow.bind(store);
        store.loadWindow = async (id, windowOptions) => {
            if (id === a.id) {
                await loadGate.promise;
            }
            return loadWindow(id, windowOptions);
        };
        const { vm } = await restartChat(a, options);
        const slowSelect = vm.select(a.id);
        await vm.select(b.id);
        expect(vm.activeId).toBe(b.id);
        expect(summarizeTurns(vm.active!.turns)).toEqual(['b', 'A:ok']);

        loadGate.open();
        await slowSelect;
        expect(vm.activeId).toBe(b.id);
        expect(summarizeTurns(vm.active!.turns)).toEqual(['b', 'A:ok']);
    });
});

function makeMockFetch(
    frames: readonly string[],
    onCall?: (url: string, init?: RequestInit) => void,
): typeof globalThis.fetch {
    const encoder = new TextEncoder();
    const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        onCall?.(String(input), init);
        const body = new ReadableStream<Uint8Array>({
            start(controller) {
                for (const frame of frames) {
                    controller.enqueue(encoder.encode(frame));
                }
                controller.close();
            },
        });
        return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
    });
    return fn as typeof globalThis.fetch;
}

function makeJsonFetch(body: unknown, onCall?: (url: string) => void): typeof globalThis.fetch {
    const fn = vi.fn(async (input: RequestInfo | URL) => {
        onCall?.(String(input));
        return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } });
    });
    return fn as typeof globalThis.fetch;
}

function makeDelayedMockFetch(
    frames: readonly string[],
    delayMs: number,
    onCall?: (url: string, init?: RequestInit) => void,
): typeof globalThis.fetch {
    const encoder = new TextEncoder();
    const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        onCall?.(String(input), init);
        const body = new ReadableStream<Uint8Array>({
            async start(controller) {
                for (const frame of frames) {
                    await new Promise(resolve => setTimeout(resolve, delayMs));
                    controller.enqueue(encoder.encode(frame));
                }
                controller.close();
            },
        });
        return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
    });
    return fn as typeof globalThis.fetch;
}

function makeSimpleProvider(
    capabilities: ProviderCapabilities,
    responder: (req: InferenceRequest) => string,
): InferenceProvider {
    return {
        id: 'simple',
        getCapabilities: () => capabilities,
        async *streamChat(request) {
            yield { kind: 'content', text: responder(request) };
            yield { kind: 'done', metrics: { promptTokens: 10, outputTokens: 5 }, finish: 'stop' };
        },
    };
}

async function collectEvents(iterable: AsyncIterable<InferenceEvent>): Promise<InferenceEvent[]> {
    const out: InferenceEvent[] = [];
    for await (const ev of iterable) {
        out.push(ev);
    }
    return out;
}

async function flushMicrotasks(): Promise<void> {
    for (let i = 0; i < 6; i += 1) {
        await new Promise(resolve => setTimeout(resolve, 0));
    }
}

describe('conversation isolation', () => {
    it('Regression_2026_12_3 includes archived folders and folders from older turns', async () => {
        const store = makeMemoryStore();
        await store.saveThreadMeta({
            id: 'old', title: 'Archived', archived: true, settled: true,
            workingFolder: '/current', createdAt: 0, updatedAt: 0, turnCount: 1,
        });
        await store.saveTurns('old', [{
            ...makeTextTurn('user', 'Test', 'prompt'), workingFolder: '/earlier',
        }]);
        const vm = new ArcViewModel({
            provider: makeIdleProvider(), store, settingsStorage: makeMemorySettingsStorage(),
        });
        expect(await vm.catalog.listWorkingFolders()).toEqual(['/current', '/earlier']);
        await vm.deleteThread('old');
        expect(await vm.catalog.listWorkingFolders()).toEqual([]);
    });

    it('Regression_2026_12_2 restores each unsent prompt from IndexedDB and isolates panes', async () => {
        const options = {
            provider: makeIdleProvider(),
            store: makeIndexedDBStore('thread-drafts-' + Date.now()),
            settingsStorage: makeMemorySettingsStorage(),
        };
        const a = await startChat(options);
        a.setDraftText('unfinished A');
        const b = await a.vm.newThread();
        b.setDraftText('unfinished B');
        a.panes.open(makeFilePane('a.ts', 'File'));
        expect(b.panes.panes).toHaveLength(0);
        await a.vm.select(a.id);
        expect(a.vm.active?.panes.getActive('right')?.title).toBe('File');

        const restored = await restartChat(a, options);
        const vm = restored.vm;
        await vm.select(a.id);
        expect(vm.active?.draftText).toBe('unfinished A');
        await vm.select(b.id);
        expect(vm.active?.draftText).toBe('unfinished B');
    });

    it('Regression_2026_12_1 runs and stops two chats independently', async () => {
        const signals: AbortSignal[] = [];
        const provider: InferenceProvider = {
            id: 'paused',
            async *streamChat({ signal }) {
                signals.push(signal!);
                yield { kind: 'content', text: 'waiting' };
                await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
            },
        };
        const first = await startChat({ provider, autoTitle: false });
        const vm = first.vm;
        const a = first.send('one');
        await vi.waitFor(() => expect(signals).toHaveLength(1));
        const second = await vm.newThread();
        expect(second.isBusy).toBe(false);
        const b = second.send('two');
        await vi.waitFor(() => expect(signals).toHaveLength(2));
        second.stop();
        await b;
        expect(signals[0].aborted).toBe(false);
        await vm.select(first.id);
        expect(vm.active?.isBusy).toBe(true);
        expect(getTurnText(vm.active!.turns.at(-1)!)).toBe('waiting');
        first.stop();
        await a;
    });

    it('keeps updating a conversation whose agent works while another is selected', async () => {
        const gates = [makeGate(), makeGate()];
        const { provider } = makeScriptedProvider(async function* () {
            yield { kind: 'content', text: 'Partial' };
            await gates[0].promise;
            yield { kind: 'content', text: ' more' };
            await gates[1].promise;
            yield* reply(' done');
        });
        const thread = await startChat({ provider, autoTitle: false });
        const vm = thread.vm;
        const run = thread.send('go');
        await vi.waitFor(() => expect(getTurnText(thread.turns.at(-1)!)).toBe('Partial'));
        const other = await vm.newThread();

        gates[0].open();
        await vi.waitFor(() => expect(getTurnText(thread.turns.at(-1)!)).toBe('Partial more'));
        expect(vm.activeId).toBe(other.id);
        expect(other.turns).toEqual([]);
        expect(vm.getThreadStatus(thread.id)).toBe('working');

        gates[1].open();
        await run;
        expect(summarizeTurns(thread.turns)).toEqual(['go', 'A:Partial more done']);
        expect(vm.getThread(thread.id)).toBe(thread);
        expect(vm.getThreadStatus(thread.id)).toBe('done');
    });

    it('releases the ActiveConversation once the agent is idle', async () => {
        const gate = makeGate();
        const { provider } = makeScriptedProvider(async function* () {
            await gate.promise;
            yield* reply('Done');
        });
        const thread = await startChat({ provider, autoTitle: false });
        const vm = thread.vm;
        expect(vm.engine.getActivity(thread.id)).toBeUndefined();
        const run = thread.send('go');
        expect(vm.engine.getActivity(thread.id)?.isBusy).toBe(true);
        gate.open();
        await run;
        expect(vm.engine.getActivity(thread.id)).toBeUndefined();
        expect(summarizeTurns(thread.turns)).toEqual(['go', 'A:Done']);
    });
});

describe('thread status', () => {
    it('is Working, then Waiting while a tool runs, then Done (saved) until the thread is opened', async () => {
        const toolStarted = makeGate();
        const toolGate = makeGate();
        const store = makeMemoryStore();
        const thread = await startOneToolChat(async () => {
            toolStarted.open();
            await toolGate.promise;
            return { ok: true, text: 'ok' };
        }, store);
        const vm = thread.vm;
        const sent = thread.send('Go');
        expect(vm.getThreadStatus(thread.id)).toBe('working');
        await toolStarted.promise;
        expect(vm.getThreadStatus(thread.id)).toBe('waiting');
        await vm.newThread();
        toolGate.open();
        await sent;
        expect(vm.getThreadStatus(thread.id)).toBe('done');
        expect((await store.getThreadMeta(thread.id))?.unread).toBe(true);
        await vm.select(thread.id);
        expect(vm.getThreadStatus(thread.id)).toBeUndefined();
        expect((await store.getThreadMeta(thread.id))?.unread).toBeUndefined();
    });

    it('is Question while a question awaits an answer', async () => {
        const thread = await startOneToolChat(async (_args, ctx) => {
            const record = await ctx.askUser({ question: 'Proceed?' });
            return { ok: true, text: record.answer ?? '' };
        });
        const vm = thread.vm;
        const sent = thread.send('Go');
        await vi.waitFor(() => expect(vm.getThreadStatus(thread.id)).toBe('question'));
        const question = getQuestions(thread.turns.at(-1)!)[0];
        await thread.answerQuestion(question.id, 'Yes');
        await sent;
        expect(vm.getThreadStatus(thread.id)).toBeUndefined();
    });

    it('reports whether a thread has an unsent prompt, and previews it in its metadata', async () => {
        const thread = await startChat({ provider: makeReplyProvider() });
        thread.setDraftText('  ');
        expect(thread.hasDraft).toBe(false);
        expect(thread.meta?.draftPreview).toBeUndefined();
        thread.setDraftText('unsent\nsecond line');
        expect(thread.hasDraft).toBe(true);
        expect(thread.meta?.draftPreview).toBe('unsent');
    });

    it('titles a new conversation after the start of its first prompt', async () => {
        const thread = await startChat({ provider: makeReplyProvider(), autoTitle: false });
        expect(thread.title).toBe('New chat');
        await thread.send('Fix the flaky login test\nIt fails on CI');
        const next = await thread.vm.newThread();
        await next.send('Please refactor the thread list so that each row shows three lines of text');
        expect(thread.vm.catalog.threads.map(item => item.title).sort()).toEqual([
            'Fix the flaky login test',
            'Please refactor the thread list so that each row…',
        ]);
    });

    it('keeps concurrent metadata changes', async () => {
        const thread = await startChat({ provider: makeReplyProvider() });
        const catalog = thread.vm.catalog;
        await Promise.all([
            catalog.update(thread.id, { unread: true }),
            catalog.update(thread.id, { snoozedUntil: 5 }),
            catalog.update(thread.id, meta => ({ title: `${meta.title}!` })),
        ]);
        expect(catalog.getMeta(thread.id)).toMatchObject({ unread: true, snoozedUntil: 5, title: 'New chat!' });
    });

    it('Bug_2026_12_patchDeleted keeps a conversation deleted while a change to it is written', async () => {
        const store = makeMemoryStore();
        const thread = await startChat({ provider: makeReplyProvider(), store });
        await thread.send('Hi');
        const catalog = thread.vm.catalog;
        const during = catalog.patch(thread.id, { title: 'During' });
        const deleting = catalog.delete(thread.id);
        const after = catalog.patch(thread.id, { title: 'After' });
        await Promise.all([during, deleting, after]);
        expect(catalog.getMeta(thread.id)).toBeUndefined();
        expect(await store.getThreadMeta(thread.id)).toBeUndefined();
    });

    it('marks a thread read if its run finishes while it is being selected', async () => {
        const toolGate = makeGate();
        const loadGate = makeGate();
        const store = makeMemoryStore();
        const loadWindow = store.loadWindow.bind(store);
        let isLoadGated = false;
        store.loadWindow = async (...args) => {
            if (isLoadGated) {
                await loadGate.promise;
            }
            return loadWindow(...args);
        };
        const thread = await startOneToolChat(async () => {
            await toolGate.promise;
            return { ok: true, text: 'ok' };
        }, store);
        const vm = thread.vm;
        const sent = thread.send('Go');
        await vm.newThread();
        isLoadGated = true;
        const selected = vm.select(thread.id);
        toolGate.open();
        await sent;
        loadGate.open();
        await selected;
        expect(vm.getThreadStatus(thread.id)).toBeUndefined();
    });

    it('saves settings across reloads in localStorage by default', () => {
        const provider = makeReplyProvider();
        const vm = new ArcViewModel({ provider, groupByFolder: false });
        vm.setGroupByFolder(true);
        vm.setFollowupMode('now');
        vm.settings.set('snoozeTimes', '1 hour');
        const reloaded = new ArcViewModel({ provider, groupByFolder: false });
        expect(reloaded.groupByFolder).toBe(true);
        expect(reloaded.followupMode).toBe('now');
        expect(reloaded.settings.get('snoozeTimes', '')).toBe('1 hour');
        expect(reloaded.settings.get('snoozeTimes', 0)).toBe(0);

        const unsaved = new ArcViewModel({ provider, settingsStorage: makeMemorySettingsStorage() });
        expect(unsaved.groupByFolder).toBe(false);
    });

    it('starts new conversations and model switches at the default effort, which Settings can change',
        async () => {
        const provider: InferenceProvider = {
            ...makeReplyProvider(),
            listModels: async () => [
                { id: 'a', isDefault: true, efforts: ['low', 'high'], defaultEffort: 'high' },
                { id: 'b', efforts: ['low', 'high'] },
            ],
        };
        const options = { provider, settingsStorage: makeMemorySettingsStorage() };
        const thread = await startChat(options);
        const models = thread.vm.models;
        const harnessId = thread.harness.id;
        expect(thread.effort).toBe('high');
        thread.setEffort('low');
        const next = await thread.vm.newThread();
        expect(next.model).toBe('a');
        expect(next.effort).toBe('high');

        next.setEffort('low');
        next.setModel('b');
        expect(next.effort).toBeUndefined();
        models.setDefaultEffort(harnessId, 'b', 'low');
        models.setModelShown(harnessId, 'a', false);
        expect(next.effort).toBe('low');

        const reloaded = (await startChat(options)).vm.models;
        expect(reloaded.getDefaultEffort(harnessId, 'b')).toBe('low');
        expect(reloaded.isModelShown(harnessId, 'a')).toBe(false);
        expect(reloaded.isModelShown(harnessId, 'b')).toBe(true);
        reloaded.setDefaultEffort(harnessId, 'b', undefined);
        expect(reloaded.getDefaultEffort(harnessId, 'b')).toBeUndefined();
    });

    function startOneToolChat(execute: ToolDefinition['execute'], store = makeMemoryStore()): Promise<ThreadViewModel> {
        const { provider } = makeScriptedProvider(async function* (_request, call) {
            if (call === 1) {
                yield { kind: 'tool_call', id: 't1', name: 'tool', arguments: {} };
                yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
            } else {
                yield* reply('Finished');
            }
        });
        const plugins = [makeToolPlugin('tool', execute)];
        return startChat({ provider, store, autoTitle: false, plugins });
    }

    function makeReplyProvider(): InferenceProvider {
        return makeScriptedProvider(() => reply('Hi')).provider;
    }
});

describe('thread metadata', () => {
    it('Regression_2026_12_branch: ignores a lookup after the thread changes folders', async () => {
        const store = makeMemoryStore();
        await store.saveThreadMeta({
            id: 't', title: 'T', createdAt: 0, updatedAt: 5, turnCount: 1, workingFolder: '/old',
        });
        let finishLookup: ((branch: string) => void) | undefined;
        const workspace: WorkspaceTools = {
            mode: 'folder',
            getBranch: () => new Promise(resolve => { finishLookup = resolve; }),
            listFiles: async () => [], readFiles: async () => ({}), writeFiles: async () => ({}),
        };
        const thread = await startChat({
            provider: makeSimpleProvider({}, () => 'Hi'), store, plugins: [{ id: 'ws', tools: [], workspace }],
        });
        const catalog = thread.vm.catalog;
        const lookup = catalog.refreshBranch('t');
        await catalog.update('t', { workingFolder: '/new' });
        finishLookup!('old-branch');
        await lookup;
        expect(catalog.threads[0].lastKnownBranch).toBeUndefined();
    });

    it('keeps the branch the workspace reports for a thread, ignoring failures', async () => {
        const store = makeMemoryStore();
        await store.saveThreadMeta({ id: 't', title: 'T', createdAt: 0, updatedAt: 5, turnCount: 1, workingFolder: '/w' });
        let branch: () => Promise<string | undefined> = async () => 'main';
        const workspace: WorkspaceTools = {
            mode: 'folder',
            getBranch: folder => (folder === '/w' ? branch() : Promise.resolve(undefined)),
            listFiles: async () => [],
            readFiles: async () => ({}),
            writeFiles: async () => ({}),
        };
        const thread = await startChat({
            provider: makeSimpleProvider({}, () => 'Hi'), store, plugins: [{ id: 'ws', tools: [], workspace }],
        });
        const catalog = thread.vm.catalog;

        await catalog.refreshBranch('t');
        expect(catalog.threads[0]).toMatchObject({ lastKnownBranch: 'main', updatedAt: 5 });
        branch = () => Promise.reject(new Error('offline'));
        await catalog.refreshBranch('t');
        expect(catalog.threads[0].lastKnownBranch).toBe('main');
        branch = async () => undefined;
        await catalog.refreshBranch('t');
        expect(catalog.threads[0].lastKnownBranch).toBeUndefined();
    });

    it('finds the favicon of a working folder once, as a data URL', async () => {
        const readFiles = vi.fn(async (paths: readonly string[], folder?: string) => Object.fromEntries(paths.map(path => [
            path,
            folder === '/w' && path === 'public/favicon.png' ? { content: 'iVBO', encoding: 'base64' as const }
                : folder === '/w' && path === 'app/icon.svg' ? { content: '<svg/>', encoding: 'utf8' as const }
                    : { content: '', error: 'File not found' },
        ])));
        const workspace: WorkspaceTools = {
            mode: 'folder', listFiles: async () => [], readFiles, writeFiles: async () => ({}),
        };
        const { catalog } = new ArcViewModel({
            provider: makeSimpleProvider({}, () => 'Hi'), store: makeMemoryStore(),
            settingsStorage: makeMemorySettingsStorage(), plugins: [{ id: 'ws', tools: [], workspace }],
        });

        expect(catalog.getFolderIconUrl('/w')).toBeUndefined();
        expect(catalog.getFolderIconUrl('/none')).toBeUndefined();
        await vi.waitFor(() => expect(catalog.getFolderIconUrl('/w')).toBe('data:image/png;base64,iVBO'));
        expect(catalog.getFolderIconUrl('/none')).toBeUndefined();
        expect(readFiles).toHaveBeenCalledTimes(2);
    });

    it('renames a thread without changing when it was last active', async () => {
        const store = makeMemoryStore();
        await store.saveThreadMeta({ id: 't', title: 'T', createdAt: 0, updatedAt: 5, turnCount: 1 });
        const thread = await startChat({ provider: makeSimpleProvider({}, () => 'Hi'), store });
        await thread.vm.catalog.rename('t', 'Renamed');
        expect(thread.vm.catalog.threads[0]).toMatchObject({ title: 'Renamed', updatedAt: 5 });
    });
});

describe('navigation', () => {
    const page = { id: 'page', title: 'Page', type: 'page' };

    it('Regression_2026_12_A opens an unlisted conversation apart from the last one and storage', async () => {
        const store = makeMemoryStore();
        const first = await startIdleChat(store);
        const vm = first.vm;
        first.setWorkingFolder('/repo');
        const chat = await vm.newThread();
        chat.setDraftText('later');
        chat.panes.open(makeFilePane('a.ts', 'File'));
        await vm.openUnlisted(page);
        expect(vm.activeId).toBe('page');
        expect(vm.active?.type).toBe('page');
        expect(vm.active?.panes.isOpen('right')).toBe(false);
        expect(vm.active?.workingFolder).toBe('/repo');
        await vi.waitFor(() => expect(getThreadIds(vm)).toEqual([chat.id]));
        expect(await store.getThreadMeta('page')).toBeUndefined();
        await vm.catalog.setSearchQuery('Page');
        expect(vm.catalog.searchHits).toEqual([]);
    });

    it('goes back to where the user was, with its panes', async () => {
        const a = await startIdleChat();
        const vm = a.vm;
        expect(vm.canGoBack).toBe(false);
        a.setDraftText('a');
        a.panes.open(makeFilePane('a.ts', 'File'));
        const b = await vm.newThread();
        b.setDraftText('b');
        await vm.select(b.id);
        await vm.openUnlisted(page);
        await vm.goBack();
        expect(vm.activeId).toBe(b.id);
        await vm.goBack();
        expect(vm.activeId).toBe(a.id);
        expect(vm.active?.type).toBe('chat');
        expect(vm.active?.panes.isOpen('right')).toBe(true);
        expect(vm.canGoBack).toBe(false);
        await vm.goBack();
        expect(vm.activeId).toBe(a.id);
    });

    it('goes back past deleted conversations and automatic selections', async () => {
        const a = await startIdleChat();
        const vm = a.vm;
        a.setDraftText('a');
        const b = await vm.newThread();
        b.setDraftText('b');
        const c = await vm.newThread();
        c.setDraftText('c');
        await vm.deleteThread(b.id);
        await vm.archiveThread(c.id, true);
        expect(vm.activeId).toBe(a.id);
        expect(vm.canGoBack).toBe(false);
        await vm.goBack();
        expect(vm.activeId).toBe(a.id);
    });

    it('Regression_2026_12_B lets later navigation supersede opening an unlisted conversation', async () => {
        const { vm } = await startIdleChat();
        const opening = vm.openUnlisted(page);
        const starting = vm.newThread();
        await Promise.all([opening, starting]);
        expect(vm.active?.type).toBe('chat');
    });

    it('Regression_2026_12_C goes back to a conversation sent from during navigation', async () => {
        const store = makeMemoryStore();
        const thread = await startIdleChat(store);
        const vm = thread.vm;
        const gate = makeGate();
        const save = store.saveThreadMeta.bind(store);
        store.saveThreadMeta = async meta => {
            await gate.promise;
            return save(meta);
        };
        const sending = thread.send('hi');
        await vm.openUnlisted(page);
        gate.open();
        await sending;
        await vm.goBack();
        expect(vm.activeId).toBe(thread.id);
        expect(getThreadIds(vm)).toEqual([thread.id]);
    });

    function startIdleChat(store = makeMemoryStore()): Promise<ThreadViewModel> {
        return startChat({ provider: makeIdleProvider(), store });
    }
});

describe('conversations kept across leaving them and restarts', () => {
    it('lists a new chat once its prompt is started, unlists it if the prompt is cleared, and deletes '
        + 'it when left empty', async () => {
        const first = await startChat({ provider: makeIdleProvider() });
        const vm = first.vm;
        expect(vm.catalog.getMeta(first.id)?.title).toBe('New chat');
        expect(getThreadIds(vm)).toEqual([]);
        first.setDraftText('u');
        expect(getThreadIds(vm)).toEqual([first.id]);
        first.setDraftText('');
        expect(getThreadIds(vm)).toEqual([]);
        expect(vm.active).toBe(first);

        const second = await vm.newThread();
        await vi.waitFor(() => expect(vm.catalog.getMeta(first.id)).toBeUndefined());
        expect(vm.findThread(first.id)).toBeUndefined();

        second.setDraftText('unsent');
        const third = await vm.newThread();
        expect(getThreadIds(vm)).toEqual([second.id]);
        await vm.select(second.id);
        await vi.waitFor(() => expect(vm.catalog.getMeta(third.id)).toBeUndefined());
        expect(vm.catalog.getMeta(second.id)?.draftPreview).toBe('unsent');
    });

    it('lists a new chat while its first prompt runs', async () => {
        const gate = makeGate();
        const { provider } = makeScriptedProvider(async function* () {
            await gate.promise;
            yield* reply('Reply');
        });
        const thread = await startChat({ provider, autoTitle: false });
        const run = thread.send('Hi');
        expect(getThreadIds(thread.vm)).toEqual([thread.id]);
        gate.open();
        await run;
        expect(getThreadIds(thread.vm)).toEqual([thread.id]);
    });

    it('forgets an empty chat that was selected when the app closed', async () => {
        const options = makeRestartableOptions({ provider: makeSimpleProvider({}, () => 'Hi'), autoTitle: false });
        const first = await startChat(options);
        await first.send('Hi');
        const empty = await first.vm.newThread();
        const restarted = await restartChat(empty, options);
        expect(restarted.id).toBe(first.id);
        expect(await options.store!.getThreadMeta(empty.id)).toBeUndefined();
    });

    it('keeps an empty chat while an unlisted conversation shows, and deletes it on leaving that for '
        + 'another chat', async () => {
        const store = makeMemoryStore();
        const first = await startChat({ provider: makeIdleProvider(), store });
        const vm = first.vm;
        first.setDraftText('first');
        const empty = await vm.newThread();
        await vm.openUnlisted({ id: 'page', title: 'Page', type: 'page' });
        expect(vm.catalog.getMeta(empty.id)).toBeDefined();
        await vm.select(first.id);
        await vi.waitFor(async () => expect(await store.getThreadMeta(empty.id)).toBeUndefined());
    });

    it('keeps follow-ups and the unsent prompt across Stop and a restart, and resume() delivers them',
        async () => {
        const { provider, calls } = makeScriptedProvider(async function* ({ signal }, call) {
            if (call === 1) {
                yield { kind: 'content', text: 'waiting' };
                await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
                return;
            }
            yield* reply('Reply');
        });
        const options = makeRestartableOptions({ provider, autoTitle: false });
        const thread = await startChat(options);
        const run = thread.send('one');
        await vi.waitFor(() => expect(calls).toHaveLength(1));
        await thread.send('two');
        await thread.send('three');
        thread.setDraftText('unsent');
        expect(thread.isResumable).toBe(false);
        thread.stop();
        await run;
        expect(thread.followups.map(f => f.text)).toEqual(['two', 'three']);
        expect(thread.isResumable).toBe(true);

        const restarted = await restartChat(thread, options);
        expect(restarted.id).toBe(thread.id);
        expect(restarted.followups.map(f => f.text)).toEqual(['two', 'three']);
        expect(restarted.draftText).toBe('unsent');
        expect(restarted.isResumable).toBe(true);

        await restarted.resume();
        expect(summarizeTurns(restarted.turns)).toEqual(['one', 'A:waiting', 'two', 'three', 'A:Reply']);
        expect(restarted.followups).toEqual([]);
        expect(restarted.isResumable).toBe(false);
        expect(restarted.draftText).toBe('unsent');
    });

    it('keeps most of a turn that was cut off by closing the app, and ends it when it resumes', async () => {
        const store = makeMemoryStore();
        const gate = makeGate();
        const { provider } = makeScriptedProvider(async function* () {
            yield { kind: 'content', text: 'Let me look.' };
            yield { kind: 'tool_call', id: 'c1', name: 'look', arguments: {} };
            yield { kind: 'done', finish: 'tool_calls', metrics: {} };
        });
        const look = makeToolPlugin('look', async () => {
            await gate.promise;
            return { ok: true, text: 'Seen' };
        });
        class EagerRunner extends TurnRunner {
            protected override readonly saveDelayMs = 1;
        }
        const thread = await startChat({
            provider, store, autoTitle: false, plugins: [look], make: { turnRunner: engine => new EagerRunner(engine) },
        });
        void thread.send('Go');
        await vi.waitFor(async () => {
            const [, turn] = await store.loadAllTurns(thread.id);
            expect(turn && summarizeTurn(turn)).toMatchObject({ text: 'Let me look.', toolCalls: [{ running: true }] });
        });

        // As if the app was closed here and opened again
        const { provider: next, calls } = makeScriptedProvider(async function* () {
            yield { kind: 'content', text: 'Continuing.' };
            yield { kind: 'done', finish: 'stop', metrics: {} };
        });
        const restarted = await startChat({ provider: next, store, autoTitle: false });
        expect(restarted.isResumable).toBe(true);
        await restarted.resume();
        expect(calls[0].messages.map(message => message.content))
            .toEqual([expect.any(String), 'Go', 'Let me look.', 'Ended without a result.']);
        expect(summarizeTurn(restarted.turns[1])).toMatchObject({
            completedAt: expect.any(Number), toolCalls: [{ running: false }],
        });
        expect(getTurnText(restarted.turns[2])).toBe('Continuing.');
        await thread.vm.dispose();
        gate.open();
    });

    it('continues a run that was cut off by closing the app', async () => {
        const { provider, calls } = makeScriptedProvider(async function* ({ signal }, call) {
            if (call === 1) {
                yield { kind: 'content', text: 'Cut' };
                await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
                return;
            }
            yield* reply('Continued');
        });
        const options = makeRestartableOptions({ provider, autoTitle: false });
        const closed = await startChat(options);
        const run = closed.send('go');
        await vi.waitFor(() => expect(getTurnText(closed.turns.at(-1)!)).toBe('Cut'));

        const restarted = await restartChat(closed, options);
        expect(restarted.id).toBe(closed.id);
        expect(restarted.meta?.running).toBe(true);
        expect(restarted.isResumable).toBe(true);
        await restarted.resume();
        expect(calls).toHaveLength(2);
        expect(summarizeTurns(restarted.turns)).toEqual(['go', 'A:', 'A:Continued']);
        expect(restarted.meta?.running).toBeUndefined();
        expect(restarted.isResumable).toBe(false);

        closed.stop();
        await run;
    });

    it('Regression_2026_12_D clears an unsent prompt sent while the user opens another conversation', async () => {
        const options = makeRestartableOptions({ provider: makeIdleProvider(), autoTitle: false });
        const first = await startChat(options);
        first.setDraftText('first');
        const sending = first.send('first');
        const second = await first.vm.newThread();
        second.setDraftText('second');
        await sending;

        const restarted = await restartChat(first, options);
        const vm = restarted.vm;
        expect(restarted.id).toBe(second.id);
        expect(restarted.draftText).toBe('second');
        expect(vm.catalog.getMeta(first.id)?.draftPreview).toBeUndefined();
        const sent = vm.getThread(first.id);
        await sent.load();
        expect(sent.draftText).toBe('');
        expect(summarizeTurns(sent.turns)).toEqual(['first', 'A:']);
    });

    function makeRestartableOptions(options: ArcViewModelOptions): ArcViewModelOptions {
        return { store: makeMemoryStore(), settingsStorage: makeMemorySettingsStorage(), ...options };
    }
});

describe('model selection', () => {
    it('Bug_2026_12_modelOverrideEffort uses the overridden model\'s default effort', async () => {
        const { provider, calls } = makeScriptedProvider(() => reply('OK'));
        provider.listModels = async () => [
            { id: 'a', isDefault: true, efforts: ['low', 'high'], defaultEffort: 'high' },
            { id: 'b', efforts: ['low'], defaultEffort: 'low' },
        ];
        const thread = await startChat({ provider, autoTitle: false });
        await thread.send('one', undefined, { model: 'b' });
        await thread.send('two', undefined, { model: 'b', effort: 'low' });
        expect(calls.map(call => [call.model, call.effort])).toEqual([['b', 'low'], ['b', 'low']]);
    });

    it('sends the chosen model, records it, and restores it with its thread', async () => {
        const { provider, calls } = makeScriptedProvider(() => reply('OK'));
        provider.listModels = async () => [
            { id: 'small', isDefault: true, efforts: ['low', 'high'], capabilities: { maxContext: 1000 } },
            { id: 'big', name: 'Big', efforts: ['low'], capabilities: { maxContext: 9000 } },
        ];
        const first = await startChat({ provider, autoTitle: false });
        const vm = first.vm;
        expect(first.model).toBe('small');
        expect(first.capabilities.maxContext).toBe(1000);

        first.setEffort('high');
        await first.send('one');
        first.setModel('big');
        expect(first.effort).toBeUndefined();
        expect(first.contextUsage.maxTokens).toBe(9000);
        await first.send('two');

        expect(calls.map(call => [call.model, call.effort])).toEqual([['small', 'high'], ['big', undefined]]);
        expect(first.turns.map(turn => turn.model)).toEqual(['small', 'small', 'big', 'big']);

        const second = await vm.newThread();
        second.setModel('small');
        second.setEffort('low');
        await second.send('three');
        await vm.select(first.id);
        expect([vm.active?.model, vm.active?.effort]).toEqual(['big', undefined]);
        expect([second.model, second.effort]).toEqual(['small', 'low']);
    });
});

describe('switching harnesses', () => {
    it('continues a conversation in another harness without the first one\'s reasoning', async () => {
        const first = makeScriptedProvider(async function* () {
            yield { kind: 'reasoning', text: 'Private thought' };
            yield* reply('From first');
        });
        const second = makeScriptedProvider(() => reply('From second'));
        const thread = await startChat({
            harnesses: [
                makeApiHarness({ ...first.provider, id: 'first' }),
                makeApiHarness({ ...second.provider, id: 'second' }),
            ],
            autoTitle: false,
        });
        const vm = thread.vm;
        await thread.send('one');
        thread.setModel(undefined, 'second');
        await thread.send('two');

        expect(second.calls[0].messages.slice(1)).toEqual([
            { role: 'user', content: 'one', pictures: undefined },
            { role: 'assistant', content: 'From first', reasoning: undefined },
            { role: 'user', content: 'two', pictures: undefined },
        ]);
        expect(thread.turns.map(turn => turn.harness)).toEqual(['first', 'first', 'second', 'second']);

        thread.setModel(undefined, 'first');
        await thread.send('three');
        expect(first.calls[1].messages.slice(1, 3)).toMatchObject([
            { role: 'user', content: 'one' },
            { role: 'assistant', content: 'From first', reasoning: 'Private thought' },
        ]);

        const other = await vm.newThread();
        other.setModel(undefined, 'second');
        await vm.select(thread.id);
        expect(vm.active?.harness.id).toBe('first');
        expect(() => thread.setModel(undefined, 'missing')).toThrow();
    });
});

describe('tool results that would fill the context window', () => {
    const lines = (count: number) => Array.from({ length: count }, (_, i) => `line ${i}`).join('\n');

    it('leaves results within the budget alone', () => {
        const result = { ok: true, text: 'short' };
        expect(limitToolResult(result, { maxTokens: 100 })).toBe(result);
    });

    it('keeps the start and end of a long text and says what it left out', () => {
        const text = lines(10_000);
        const limited = limitToolResult({ ok: true, text }, { maxTokens: 500 });
        expect(limited.truncated).toBe(true);
        expect(estimateTokens(limited.text)).toBeLessThanOrEqual(500);
        expect(limited.text).toMatch(/^line 0\nline 1\n/);
        expect(limited.text).toMatch(/\nline 9999$/);
        expect(limited.text).toMatch(/\n\[\d+ of \d+ characters omitted here to keep your context window from filling/);
    });

    it('keeps the first pictures that fit in half the budget', () => {
        const pictures = Array.from({ length: 5 }, (_, i) => ({ url: `data:image/png;base64,${i}` }));
        const limited = limitToolResult({ ok: true, text: 'Screenshots', pictures }, { maxTokens: 4000 });
        expect(limited.pictures).toEqual([pictures[0]]);
        expect(limited.text).toMatch(/^Screenshots\n\[4 pictures omitted here/);
    });

    it('Bug_2026_12_toolNotice fits omission notices inside small and exhausted budgets', () => {
        for (const maxTokens of [0, 1, 10, 50, 100]) {
            const limited = limitToolResult({ ok: true, text: 'x'.repeat(1000) }, { maxTokens });
            expect(limited.truncated).toBe(true);
            expect(estimateTokens(limited.text)).toBeLessThanOrEqual(maxTokens);
        }
    });

    it('Bug_2026_12_pictureNotice counts the notice when only pictures need omitting', () => {
        const limited = limitToolResult({
            ok: true, text: 'x'.repeat(4800), pictures: [{ url: 'https://example.test/image.png' }],
        }, { maxTokens: 1600 });
        expect(limited.truncated).toBe(true);
        expect(limited.pictures).toBeUndefined();
        expect(estimateTokens(limited.text)).toBeLessThanOrEqual(1600);
        expect(limited.text).toContain('1 picture');
    });

    it('Bug_2026_12_responseReserve keeps room for the response, up to half the window', () => {
        expect(getToolResultBudget(8000, 4500, 3000)).toEqual({ maxTokens: 500 });
        expect(getToolResultBudget(8000, 1000, 8000)).toEqual({ maxTokens: 1000 });
    });

    it('budgets 25K tokens or an eighth of the context window per result, or a share of what is left', () => {
        expect(getToolResultBudget(undefined, 0, undefined)).toEqual({ maxTokens: MAX_TOOL_RESULT_TOKENS });
        expect(getToolResultBudget(1_000_000, 10_000, 4000)).toEqual({ maxTokens: MAX_TOOL_RESULT_TOKENS });
        expect(getToolResultBudget(100_000, 10_000, 4000)).toEqual({ maxTokens: 12_500 });
        expect(getToolResultBudget(100_000, 80_000, 4000, 2)).toEqual({ maxTokens: 8000 });
        expect(getToolResultBudget(100_000, 99_000, 4000)).toEqual({ maxTokens: 0 });
    });

    it('limits every tool result even when the context window is unknown', async () => {
        const plugin = makeToolPlugin('dump', async () => ({ ok: true, text: 'x'.repeat(1_000_000) }));
        const ctx = {} as Parameters<ToolDefinition['execute']>[1];
        const result = await executeToolCall(plugin.tools[0], { name: 'dump', arguments: {} }, ctx);
        expect(result.truncated).toBe(true);
        expect(estimateTokens(result.text)).toBeLessThanOrEqual(MAX_TOOL_RESULT_TOKENS);
    });

    it('Bug_2026_12_unknownTool limits missing-tool errors too', async () => {
        const ctx = {} as Parameters<ToolDefinition['execute']>[1];
        const result = await executeToolCall(undefined, { name: 'missing'.repeat(100), arguments: {} }, ctx,
            { maxTokens: 10 });
        expect(result.ok).toBe(false);
        expect(result.truncated).toBe(true);
        expect(estimateTokens(result.text)).toBeLessThanOrEqual(10);
    });

    it('shows the model a result that fits its context window, as the transcript shows it', async () => {
        const { provider, calls } = makeToolCallingProvider(['t1'], {});
        const thread = await startChat({
            provider: { ...provider, getCapabilities: () => ({ maxContext: 8000 }) },
            autoTitle: false,
            plugins: [makeToolPlugin('dump', async () => ({ ok: true, text: lines(100_000) }))],
        });
        await thread.send('Go');
        const sent = calls[1].messages.find(message => message.role === 'tool')!;
        expect(estimateTokens(sent.content)).toBeLessThanOrEqual(1000);
        expect(getToolCalls(thread.turns[1])[0].result).toMatchObject({ truncated: true, text: sent.content });
    });

    it('shares what is left of a nearly full context window among the results', async () => {
        const { provider, calls } = makeToolCallingProvider(['t1', 't2'], { promptTokens: 3000, outputTokens: 0 });
        const thread = await startChat({
            provider: { ...provider, getCapabilities: () => ({ maxContext: 8000 }) },
            autoTitle: false,
            plugins: [makeToolPlugin('dump', async () => ({ ok: true, text: lines(100_000) }))],
        });
        await thread.send('Go');
        // Then the conversation is compacted
        const sent = calls[1].messages.filter(message => message.role === 'tool').map(message => message.content);
        expect(estimateTokens(sent[0]) + estimateTokens(sent[1])).toBeLessThanOrEqual(1000);
    });

    /** A provider that first calls the tool `dump` once per id in `ids`, reporting `metrics`, then
     *  replies 'Done'. */
    function makeToolCallingProvider(ids: string[], metrics: TurnMetrics) {
        return makeScriptedProvider((_request, call) => (call > 1 ? reply('Done') : (async function* () {
            for (const id of ids) {
                yield { kind: 'tool_call', id, name: 'dump', arguments: {} } satisfies InferenceEvent;
            }
            yield { kind: 'done', metrics, finish: 'tool_calls' } satisfies InferenceEvent;
        })()));
    }
});

describe('subagents', () => {
    it('runs a spawned subagent in a fresh session, in a conversation of its own', async () => {
        const { provider, calls } = makeSpawningProvider(() => reply('Report'));
        const thread = await startSubagentChat(provider);
        await thread.send('go');

        expect(calls[0].tools?.map(tool => tool.name)).toEqual(['spawn_agent']);
        expect(calls[1].tools).toBeUndefined();
        expect(calls[1].messages.map(message => message.role)).toEqual(['system', 'user']);
        expect(calls[1].messages[1].content).toBe('Find x');
        expect(summarizeTurn(thread.turns[1])).toMatchObject({
            text: 'Final',
            toolCalls: [{
                id: 's1', result: { ok: true, text: 'Report' },
                agent: { id: 's1', name: 'helper', status: 'done' },
            }],
        });
        const parentId = thread.id;
        const { threadId } = getToolCalls(thread.turns[1])[0].agent!;
        expect(getThreadIds(thread.vm)).toEqual([parentId]);
        expect(thread.subagents).toMatchObject([
            { id: threadId, title: 'helper', parentId, agent: { id: 's1', status: 'done' } },
        ]);
        expect(await summarizeSubagent(thread.vm, threadId)).toEqual(['Find x', 'A:Report']);
    });

    it('lets an Interrupt wait for the subagent, while Stop stops it', async () => {
        const gate = makeGate();
        const { provider } = makeSpawningProvider(async function* () {
            await gate.promise;
            yield* reply('Report');
        });
        const thread = await startSubagentChat(provider, 'now');
        const run = thread.send('go');
        await vi.waitFor(() => expect(thread.runningSubagents).toBe(1));
        await thread.send('steer');
        gate.open();
        await run;
        expect(getToolCalls(thread.turns[1])[0]).toMatchObject({ result: { ok: true }, agent: { status: 'done' } });
        expect(summarizeTurns(thread.turns).slice(2)).toEqual(['steer', 'A:Final']);

        const stopped = makeSpawningProvider(async function* ({ signal }) {
            await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
            throw new Error('aborted');
        });
        const thread2 = await startSubagentChat(stopped.provider);
        const run2 = thread2.send('go');
        await vi.waitFor(() => expect(thread2.runningSubagents).toBe(1));
        thread2.stop();
        await run2;
        expect(getToolCalls(thread2.turns[1])[0]).toMatchObject({
            result: { ok: false, text: 'The subagent stopped: the user stopped the agent. Its partial report: (none)' },
            agent: { status: 'stopped' },
        });
    });

    it('Bug_2026_12_stopAfterInterrupt stops a subagent an Interrupt spared, and drops the follow-up', async () => {
        const { provider } = makeSpawningProvider(async function* ({ signal }) {
            await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
            throw new Error('aborted');
        });
        const thread = await startSubagentChat(provider, 'now');
        const run = thread.send('go');
        await vi.waitFor(() => expect(thread.runningSubagents).toBe(1));
        await thread.send('steer');
        thread.stop();
        await run;
        expect(getToolCalls(thread.turns[1])[0].agent?.status).toBe('stopped');
        expect(thread.followups.map(followup => followup.text)).toEqual(['steer']);
        expect(thread.turns).toHaveLength(2);
    });

    it('Bug_2026_12_childQuestionSignal cancels a stopped subagent\'s question but not on Interrupt', async () => {
        const records: QuestionRecord[] = [];
        const ask = makeToolPlugin('ask', async (_args, ctx) => {
            records.push(await ctx.askUser({ question: 'Which?' }));
            return { ok: true, text: records.at(-1)!.status };
        });
        const { provider } = makeSpawningProvider(async function* (_request) {
            if (!_request.messages.some(message => message.role === 'tool')) {
                yield { kind: 'tool_call', id: 'q1', name: 'ask', arguments: {} };
                yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
            } else {
                yield* reply('Child done');
            }
        });
        const thread = await startChat({
            harnesses: [makeApiHarness(provider, { subagents: true })],
            autoTitle: false, followupMode: 'now', plugins: [ask],
        });
        const run = thread.send('go');
        await vi.waitFor(() => expect(getQuestions(thread.turns.at(-1)!)).toHaveLength(1));
        await thread.send('steer');
        expect(getQuestions(thread.turns[1])[0].status).toBe('pending');
        thread.stopAgent('s1');
        await run;
        expect(records.map(record => record.status)).toEqual(['cancelled']);
    });

    it('Bug_2026_12_unfinishedChildTools ends the tool cards of a subagent that stopped', async () => {
        const harness: AgentHarness = {
            id: 'fake',
            openSession: () => ({
                async *run() {
                    yield { kind: 'tool_start', id: 't1', name: 'spawn_agent', arguments: {} };
                    yield { kind: 'agent_start', agentId: 't1', parentToolCallId: 't1' };
                    yield { kind: 'tool_start', id: 'c1', name: 'grep', arguments: {}, agentId: 't1' };
                    yield { kind: 'agent_end', status: 'stopped', agentId: 't1' };
                    yield { kind: 'tool_end', id: 't1', result: { ok: false, text: 'stopped' } };
                },
            }),
        };
        const store = makeMemoryStore();
        const thread = await startChat({ harnesses: [harness], store, autoTitle: false });
        await thread.send('go');
        const { threadId } = getToolCalls(thread.turns[1])[0].agent!;
        const subagent = await loadSubagent(thread.vm, threadId);
        expect(getToolCalls(subagent.turns[0])).toMatchObject([
            { id: 'c1', running: false, result: { ok: false, text: 'Ended without a result.' } },
        ]);

        const reloaded = await restartChat(thread, { harnesses: [harness], store, autoTitle: false });
        expect(getToolCalls(reloaded.turns[1])[0].agent).toMatchObject({ id: 't1', status: 'stopped' });
        expect(reloaded.vm.catalog.getMeta(threadId)?.agent?.status).toBe('stopped');
    });

    it('stops one subagent and lets the main agent continue', async () => {
        const { provider } = makeSpawningProvider(async function* ({ signal }) {
            yield { kind: 'content', text: 'Half' };
            await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
            throw new Error('aborted');
        });
        const thread = await startSubagentChat(provider);
        const run = thread.send('go');
        await vi.waitFor(() => expect(getToolCalls(thread.turns.at(-1)!)[0]?.agent).toBeDefined());
        const { threadId } = getToolCalls(thread.turns.at(-1)!)[0].agent!;
        const subagent = await loadSubagent(thread.vm, threadId);
        await vi.waitFor(() => expect(getTurnText(subagent.turns.at(-1)!)).toBe('Half'));
        thread.stopAgent('s1');
        await run;
        expect(summarizeTurn(thread.turns[1])).toMatchObject({
            text: 'Final',
            toolCalls: [{
                result: { text: 'The subagent stopped: the user stopped this subagent. Its partial report: Half' },
            }],
        });
    });

    /** A provider whose main agent spawns a subagent that runs `child`, then replies 'Final'. */
    function makeSpawningProvider(child: (request: InferenceRequest) => AsyncGenerator<InferenceEvent>) {
        return makeScriptedProvider((request, call) => {
            if (call === 1) {
                return (async function* (): AsyncGenerator<InferenceEvent> {
                    const args = { name: 'helper', task: 'Find x' };
                    yield { kind: 'tool_call', id: 's1', name: 'spawn_agent', arguments: args };
                    yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
                })();
            }
            return request.messages.some(message => message.content === 'Find x') ? child(request) : reply('Final');
        });
    }

    function startSubagentChat(provider: InferenceProvider, followupMode: FollowupMode = 'queue') {
        const harnesses = [makeApiHarness(provider, { subagents: true })];
        return startChat({ harnesses, autoTitle: false, followupMode });
    }
});

describe('subagents in the background and turns the agent starts on its own', () => {
    it('Regression_2026_12_subagentSteps separates responses despite empty stream events', async () => {
        const { thread, session } = await startBackgroundChat();
        await thread.send('go');
        const { threadId } = getToolCalls(thread.turns[1])[0].agent!;
        const onEvent = session.options!.onEvent!;
        onEvent({ kind: 'content', text: 'First', agentId: 'b1' });
        onEvent({ kind: 'step_end', agentId: 'b1' });
        onEvent({ kind: 'content', text: '', agentId: 'b1' });
        onEvent({ kind: 'reasoning', text: '', agentId: 'b1' });
        onEvent({ kind: 'content', text: 'Second', agentId: 'b1' });
        onEvent({ kind: 'agent_end', status: 'done', agentId: 'b1' });
        await vi.waitFor(async () => {
            expect(await summarizeSubagent(thread.vm, threadId))
                .toEqual(['Favorite color?', 'A:First\n\nSecond']);
        });
    });

    it('Bug_2026_12_agentWake shows a turn the agent started on its own after the notice that woke it', async () => {
        const { thread, session } = await startBackgroundChat();
        const vm = thread.vm;
        await thread.send('go');
        const { threadId } = getToolCalls(thread.turns[1])[0].agent!;
        expect(getToolCalls(thread.turns[1])[0].agent).toMatchObject({ status: 'running', background: true });
        expect(vm.getThreadStatus(threadId)).toBe('working');

        session.options!.onEvent!({ kind: 'content', text: 'Blue', agentId: 'b1' });
        session.options!.onEvent!({ kind: 'agent_end', status: 'done', agentId: 'b1' });
        const gate = makeGate();
        const turnIds: string[][] = [];
        session.options!.onWake!({
            notice: 'Agent "Color" completed',
            async *run(_context, ids) {
                turnIds.push([...ids]);
                await gate.promise;
                yield { kind: 'content', text: 'It says blue' };
            },
        });
        expect(thread.isBusy).toBe(true);
        await thread.send('Did you see?');
        expect(thread.followups.map(followup => followup.text)).toEqual(['Did you see?']);
        gate.open();
        await vi.waitFor(() => expect(thread.isBusy).toBe(false));

        expect(summarizeTurns(thread.turns)).toEqual([
            'go', 'A:Launched it', 'Agent "Color" completed', 'A:It says blue', 'Did you see?', 'A:Later',
        ]);
        expect(thread.turns[2].sender).toBe('harness');
        expect(turnIds).toEqual([[thread.turns[2].id, thread.turns[3].id]]);
        await vi.waitFor(() => expect(getToolCalls(thread.turns[1])[0].agent?.status).toBe('done'));
        expect(await summarizeSubagent(vm, threadId)).toEqual(['Favorite color?', 'A:Blue']);
        expect(vm.catalog.getMeta(threadId)).toMatchObject({ agent: { status: 'done' }, preview: 'Blue' });
    });

    it('adds a resumed subagent\'s runs to the same conversation and opens it in a pane', async () => {
        const { thread, session } = await startBackgroundChat();
        await thread.send('go');
        session.options!.onEvent!({ kind: 'agent_end', status: 'done', agentId: 'b1' });
        session.options!.onWake!({
            async *run() {
                yield { kind: 'tool_start', id: 'm1', name: 'SendMessage', arguments: {} };
                yield { kind: 'agent_start', agentId: 'b1', parentToolCallId: 'm1', prompt: 'And why?',
                    background: true };
                yield { kind: 'tool_end', id: 'm1', result: { ok: true, text: 'Sent' } };
                yield { kind: 'content', text: 'Asked why', agentId: 'b1' };
                yield { kind: 'agent_end', status: 'done', agentId: 'b1' };
            },
        });
        await vi.waitFor(() => expect(thread.isBusy).toBe(false));

        const first = getToolCalls(thread.turns[1])[0].agent!;
        expect(getToolCalls(thread.turns[2])[0].agent).toMatchObject({ threadId: first.threadId, status: 'done' });
        expect(thread.subagents).toHaveLength(1);
        expect(await summarizeSubagent(thread.vm, first.threadId)).toEqual([
            'Favorite color?', 'A:', 'And why?', 'A:Asked why',
        ]);
        await thread.vm.openSubagent(first.threadId);
        expect(thread.panes.panes).toMatchObject([
            { kind: 'subagent', title: 'Color', data: { threadId: first.threadId } },
        ]);
    });

    it('deletes a conversation\'s subagents with it', async () => {
        const store = makeMemoryStore();
        const { thread } = await startBackgroundChat(store);
        const vm = thread.vm;
        await thread.send('go');
        await vm.deleteThread(thread.id);
        expect(vm.catalog.getSubagents(thread.id)).toEqual([]);
        // The new conversation that took the deleted one's place is empty, so it isn't stored
        expect(await store.listThreads()).toEqual([]);
    });

    it('Bug_2026_12_lateChildStatus persists a completion during the parent\'s final metadata write', async () => {
        const store = makeMemoryStore();
        const { thread, session } = await startBackgroundChat(store);
        const saveMeta = store.saveThreadMeta.bind(store);
        let finished = false;
        store.saveThreadMeta = async meta => {
            if (!meta.parentId && meta.turnCount === 2 && !finished) {
                finished = true;
                session.options!.onEvent!({ kind: 'agent_end', status: 'done', agentId: 'b1' });
            }
            await saveMeta(meta);
        };
        await thread.send('go');
        await thread.vm.catalog.settleWrites();
        expect(getToolCalls((await store.loadAllTurns(thread.id))[1])[0].agent?.status).toBe('done');
    });

    it('marks a subagent that ran when the app was closed as stopped', async () => {
        const store = makeMemoryStore();
        const first = await startBackgroundChat(store);
        await first.thread.send('go');
        const { id } = first.thread;
        const { threadId } = getToolCalls(first.thread.turns[1])[0].agent!;
        await first.thread.vm.catalog.settleWrites();
        const { thread } = await startBackgroundChat(store, false);
        const { catalog } = thread.vm;
        await vi.waitFor(() => expect(catalog.getMeta(threadId)?.agent?.status).toBe('stopped'));
        await catalog.settleWrites();
        expect(getToolCalls((await store.loadAllTurns(id))[1])[0].agent?.status).toBe('stopped');
        expect((await store.loadAllTurns(threadId)).at(-1)?.completedAt).toEqual(expect.any(Number));
    });

    /** Starts a chat whose harness's first run starts the background subagent 'b1' and whose later
     *  runs reply 'Later'. The test drives what happens between runs through `session`. */
    async function startBackgroundChat(store = makeMemoryStore(), startWithSubagent = true) {
        const session: { options?: AgentSessionOptions } = {};
        let runs = 0;
        const harness: AgentHarness = {
            id: 'bg',
            openSession: options => {
                session.options = options;
                return {
                    async *run() {
                        runs += 1;
                        if (runs > 1 || !startWithSubagent) {
                            yield { kind: 'content', text: 'Later' };
                            return;
                        }
                        yield { kind: 'tool_start', id: 'a1', name: 'Agent', arguments: {} };
                        yield { kind: 'agent_start', agentId: 'b1', parentToolCallId: 'a1', name: 'Color',
                            prompt: 'Favorite color?', background: true };
                        yield { kind: 'tool_end', id: 'a1', result: { ok: true, text: 'Launched' } };
                        yield { kind: 'content', text: 'Launched it' };
                    },
                };
            },
        };
        const thread = await startChat({ harnesses: [harness], store, autoTitle: false });
        return { thread, session };
    }
});

it('Bug_2026_12_strictModeDisposal keeps owned harnesses alive when initialization immediately resumes', async () => {
    const dispose = vi.fn();
    const harness: AgentHarness = {
        ...makeApiHarness({ id: 'p', async *streamChat() {} }), dispose,
    };
    const vm = new ArcViewModel({ harnesses: [harness], store: makeMemoryStore(), autoTitle: false });
    const first = vm.init();
    const disposing = vm.dispose();
    await vm.init();
    await Promise.all([first, disposing]);
    expect(dispose).not.toHaveBeenCalled();
    await vm.dispose();
    expect(dispose).toHaveBeenCalledOnce();
});

it('Bug_2026_12_disposedInitialization does not select a conversation after the view is disposed', async () => {
    const gate = makeGate();
    const vm = new ArcViewModel({
        provider: { id: 'p', async *streamChat() {}, listModels: async () => { await gate.promise; return []; } },
        store: makeMemoryStore(), autoTitle: false,
    });
    const initializing = vm.init();
    await vm.dispose();
    gate.open();
    await initializing;
    expect(vm.activeId).toBeUndefined();
});

it('Bug_2026_12_strictModeEvents still shows replies after dispose and init, as React\'s StrictMode does', async () => {
    const provider: InferenceProvider = {
        id: 'p',
        async *streamChat() {
            yield { kind: 'content', text: 'Hello' };
        },
    };
    const vm = new ArcViewModel({ provider, store: makeMemoryStore(), autoTitle: false });
    void vm.init();
    void vm.dispose();
    await vm.init();
    await vm.active!.send('Hi');
    expect(vm.active!.turns.map(getTurnText)).toEqual(['Hi', 'Hello']);
});

describe('settings of runs the user didn\'t start from the picker', () => {
    it('Bug_2026_12_harnessOnlyOverride uses that harness\'s default model', async () => {
        const { thread, second } = await startTwoHarnessChat();
        thread.setEffort('high');
        await thread.send('hi', undefined, { harness: 'second' });
        expect([second.calls[0].model, second.calls[0].effort]).toEqual(['second-model', undefined]);
    });

    it('Bug_2026_12_backgroundAnswerHarness answers a question with its own thread\'s harness', async () => {
        let questionId = '';
        const ask = makeToolPlugin('ask', async (_args, ctx) => {
            questionId = (await ctx.askUser({ question: 'Where?', async: true })).id;
            return { ok: true, text: 'asked' };
        });
        const { thread, first, second } = await startTwoHarnessChat([ask], async function* (_request, call) {
            if (call === 1) {
                yield { kind: 'tool_call', id: 'c1', name: 'ask', arguments: {} };
                yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
            } else {
                yield* reply('From first');
            }
        });
        await thread.send('start');
        const other = await thread.vm.newThread();
        other.setModel(undefined, 'second');
        await thread.answerQuestion(questionId, 'Staging');
        expect(first.calls.at(-1)?.messages.at(-1)?.content).toContain('Staging');
        expect(second.calls).toEqual([]);
    });

    async function startTwoHarnessChat(
        plugins: ToolPlugin[] = [],
        firstScript: Parameters<typeof makeScriptedProvider>[0] = () => reply('From first'),
    ) {
        const first = makeScriptedProvider(firstScript);
        first.provider.listModels = async () => [{ id: 'first-model', isDefault: true }];
        const second = makeScriptedProvider(() => reply('From second'));
        second.provider.listModels = async () => [{ id: 'second-model', isDefault: true }];
        const thread = await startChat({
            harnesses: [
                makeApiHarness({ ...first.provider, id: 'first' }),
                makeApiHarness({ ...second.provider, id: 'second' }),
            ],
            autoTitle: false, plugins,
        });
        return { thread, first, second };
    }
});

describe('follow-ups sent while the agent works', () => {
    it('queues them and sends the whole queue together when the agent stops', async () => {
        const gate = makeGate();
        const { provider, calls } = makeScriptedProvider(async function* (_request, call) {
            if (call === 1) {
                yield { kind: 'content', text: 'Working' };
                await gate.promise;
            }
            yield* reply(`Reply ${call}`);
        });
        const thread = await startChat({ provider, autoTitle: false });
        const run = thread.send('one');
        await vi.waitFor(() => expect(calls).toHaveLength(1));
        thread.setDraftText('two');
        await thread.send('two');
        await thread.send('three');
        expect(thread.followups.map(f => [f.text, f.soon])).toEqual([['two', false], ['three', false]]);
        expect(thread.draftText).toBe('');

        gate.open();
        await run;
        expect(thread.followups).toEqual([]);
        expect(summarizeTurns(thread.turns)).toEqual(['one', 'A:WorkingReply 1', 'two', 'three', 'A:Reply 2']);
        expect(calls[1].messages.slice(-2)).toEqual([
            { role: 'user', content: 'two', pictures: undefined },
            { role: 'user', content: 'three', pictures: undefined },
        ]);
    });

    it('delivers Send soon messages right after the running tool calls finish', async () => {
        const toolGate = makeGate();
        const { provider, calls } = makeScriptedProvider(async function* (_request, call) {
            if (call === 1) {
                yield { kind: 'tool_call', id: 'c1', name: 'wait', arguments: {} };
                yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
                return;
            }
            yield* reply('Steered');
        });
        const thread = await startChat({
            provider, autoTitle: false,
            plugins: [makeToolPlugin('wait', async () => {
                await toolGate.promise;
                return { ok: true, text: 'waited' };
            })],
        });
        const run = thread.send('go');
        await vi.waitFor(() => expect(getToolCalls(thread.turns.at(-1)!)[0]?.running).toBe(true));
        await thread.send('steer');
        thread.setFollowupSoon(thread.followups[0].id, true);
        expect(thread.followups[0].soon).toBe(true);

        toolGate.open();
        await run;
        expect(calls).toHaveLength(2);
        expect(calls[1].messages.slice(-3)).toMatchObject([
            { role: 'assistant', toolCalls: [{ id: 'c1' }] },
            { role: 'tool', toolCallId: 'c1', content: 'waited' },
            { role: 'user', content: 'steer' },
        ]);
        expect(summarizeTurns(thread.turns)).toEqual(['go', 'A:', 'steer', 'A:Steered']);
    });

    it.each([
        {
            name: 'a finished thought',
            events: [
                { kind: 'reasoning', text: ' more' },
                { kind: 'reasoning_end' },
                { kind: 'content', text: 'never sent' },
            ] satisfies InferenceEvent[],
            cutOff: { content: '', reasoning: 'Thinking more' },
        },
        {
            name: 'a newline',
            events: [
                { kind: 'content', text: 'Line one' },
                { kind: 'content', text: ' ends\nnext' },
                { kind: 'content', text: 'never sent' },
            ] satisfies InferenceEvent[],
            cutOff: { content: 'Line one ends\nnext', reasoning: 'Thinking' },
        },
    ])('delivers Send soon messages mid-response at $name once the delay has passed', async ({ events, cutOff }) => {
        const { thread, calls } = await runSendSoonMidResponse(events, 0);
        expect(calls[1].messages.slice(-2)).toEqual([
            { role: 'assistant', ...cutOff },
            { role: 'user', content: 'steer', pictures: undefined },
        ]);
        expect(summarizeTurns(thread.turns)).toEqual(['go', `A:${cutOff.content}`, 'steer', 'A:Steered']);
    });

    it('lets a response younger than the delay continue past newlines and finished thoughts', async () => {
        const { calls } = await runSendSoonMidResponse([
            { kind: 'reasoning_end' },
            { kind: 'content', text: 'All\n' },
            { kind: 'content', text: 'done' },
        ], 60_000);
        expect(calls[1].messages.slice(-2)).toEqual([
            { role: 'assistant', content: 'All\ndone', reasoning: 'Thinking' },
            { role: 'user', content: 'steer', pictures: undefined },
        ]);
    });

    it('tells the agent which requested tools a Stop kept from running', async () => {
        const { provider, calls } = makeScriptedProvider(async function* ({ signal }, call) {
            if (call === 1) {
                yield { kind: 'content', text: 'Checking' };
                yield { kind: 'tool_call', id: 'c1', name: 'probe', arguments: {} };
                await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
                throw new Error('aborted');
            }
            yield* reply('OK');
        });
        const thread = await startChat({
            provider, autoTitle: false,
            plugins: [makeToolPlugin('probe', async () => ({ ok: true, text: 'probed' }))],
        });
        const run = thread.send('go');
        await vi.waitFor(() => expect(getToolCalls(thread.turns.at(-1)!)).toHaveLength(1));
        thread.stop();
        await run;
        const notRun = 'Not run: the user stopped the agent.';
        expect(getToolCalls(thread.turns[1])).toMatchObject([{ id: 'c1', running: false, result: { text: notRun } }]);

        await thread.send('next');
        expect(calls[1].messages.slice(-3)).toMatchObject([
            { role: 'assistant', content: 'Checking', toolCalls: [{ id: 'c1' }] },
            { role: 'tool', toolCallId: 'c1', content: notRun },
            { role: 'user', content: 'next' },
        ]);
    });

    it('interrupts running tool calls when the follow-up behavior is "now"', async () => {
        const { provider, calls } = makeScriptedProvider(async function* (_request, call) {
            if (call === 1) {
                yield { kind: 'tool_call', id: 'c1', name: 'wait', arguments: {} };
                yield { kind: 'tool_call', id: 'c2', name: 'wait', arguments: {} };
                yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
                return;
            }
            yield* reply('Redirected');
        });
        const thread = await startChat({
            provider, autoTitle: false, followupMode: 'now',
            plugins: [makeToolPlugin('wait', async (_args, ctx) => {
                await new Promise(resolve => ctx.signal.addEventListener('abort', resolve, { once: true }));
                return { ok: false, text: 'aborted' };
            })],
        });
        const run = thread.send('go');
        await vi.waitFor(() => expect(getToolCalls(thread.turns.at(-1)!)[0]?.running).toBe(true));
        await thread.send('do this instead');
        await run;

        expect(thread.followups).toEqual([]);
        expect(calls[1].messages.slice(-4)).toMatchObject([
            { role: 'assistant', toolCalls: [{ id: 'c1' }, { id: 'c2' }] },
            { role: 'tool', toolCallId: 'c1', content: 'aborted' },
            { role: 'tool', toolCallId: 'c2', content: 'Not run: the user interrupted to send a new message.' },
            { role: 'user', content: 'do this instead' },
        ]);
        expect(summarizeTurns(thread.turns)).toEqual(['go', 'A:', 'do this instead', 'A:Redirected']);
        expect(thread.isBusy).toBe(false);
    });

    it('keeps the queue after Stop; Edit prepends to the unsent prompt and Send soon then sends at once', async () => {
        const { provider, calls } = makeScriptedProvider(async function* ({ signal }, call) {
            if (call === 1) {
                yield { kind: 'content', text: 'waiting' };
                await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
                return;
            }
            yield* reply('Reply');
        });
        const thread = await startChat({ provider, autoTitle: false });
        const run = thread.send('one');
        await vi.waitFor(() => expect(calls).toHaveLength(1));
        await thread.send('two', [{ url: 'data:image/png;base64,AAAA' }]);
        await thread.send('three');
        thread.stop();
        await run;
        expect(thread.followups.map(f => f.text)).toEqual(['two', 'three']);

        thread.setDraftText('draft');
        thread.setDraftPictures([{ url: 'data:image/png;base64,BBBB' }]);
        await thread.editFollowup(thread.followups[0].id);
        expect(thread.draftText).toBe('two\n\ndraft');
        expect(thread.draftPictures.map(pic => pic.url)).toEqual([
            'data:image/png;base64,AAAA', 'data:image/png;base64,BBBB',
        ]);
        expect(thread.followups.map(f => f.text)).toEqual(['three']);

        thread.setFollowupSoon(thread.followups[0].id, true);
        await vi.waitFor(() => expect(summarizeTurns(thread.turns).at(-1)).toBe('A:Reply'));
        expect(summarizeTurns(thread.turns).slice(-2)).toEqual(['three', 'A:Reply']);
        expect(thread.followups).toEqual([]);
    });

    it('keeps the partial response in history when an interrupted provider throws', async () => {
        const { provider, calls } = makeScriptedProvider(async function* ({ signal }, call) {
            if (call === 1) {
                yield { kind: 'tool_call', id: 'c1', name: 'noop', arguments: {} };
                yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
                return;
            }
            if (call === 2) {
                yield { kind: 'content', text: 'Partial' };
                await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
                throw new Error('aborted');
            }
            yield* reply('Redirected');
        });
        const thread = await startChat({
            provider, autoTitle: false, followupMode: 'now',
            plugins: [makeToolPlugin('noop', async () => ({ ok: true, text: 'ok' }))],
        });
        const run = thread.send('go');
        await vi.waitFor(() => expect(getTurnText(thread.turns.at(-1)!)).toBe('Partial'));
        await thread.send('steer');
        await run;
        expect(calls[2].messages.slice(-2)).toEqual([
            { role: 'assistant', content: 'Partial' },
            { role: 'user', content: 'steer', pictures: undefined },
        ]);
    });

    it('applies the SendOverrides of a queued message when delivering it', async () => {
        const gate = makeGate();
        const { provider, calls } = makeScriptedProvider(async function* (_request, call) {
            if (call === 1) {
                await gate.promise;
            }
            yield* reply(`Reply ${call}`);
        });
        const thread = await startChat({ provider, autoTitle: false });
        const run = thread.send('one', undefined, { effort: 'low' });
        await vi.waitFor(() => expect(calls).toHaveLength(1));
        await thread.send('two', undefined, { effort: 'high', temperature: 0.8 });
        gate.open();
        await run;
        expect(calls[1]).toMatchObject({ effort: 'high', temperature: 0.8 });
        expect(summarizeTurn(thread.turns[2])).toMatchObject({ text: 'two', effort: 'high' });
    });

    it('ignores Interrupt for a follow-up that is no longer queued', async () => {
        const { provider, calls } = makeScriptedProvider(async function* ({ signal }) {
            yield { kind: 'content', text: 'waiting' };
            await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
        });
        const thread = await startChat({ provider, autoTitle: false });
        const run = thread.send('go');
        await vi.waitFor(() => expect(calls).toHaveLength(1));
        thread.interruptWithFollowup('stale');
        expect(calls[0].signal!.aborted).toBe(false);
        thread.stop();
        await run;
    });
});

/** Makes an `ArcViewModel` that keeps conversations and settings in memory unless `options` give
 *  others, starts it, and returns the conversation it selects. */
describe('writes that race with each other', () => {
    it('Regression_2026_12_G keeps follow-ups queued while a refresh lists unwritten metadata', async () => {
        const store = makeMemoryStore();
        const thread = await startChat({ provider: makeIdleProvider(), store });
        const gate = makeGate();
        const save = store.saveThreadMeta.bind(store);
        store.saveThreadMeta = async meta => {
            await gate.promise;
            return save(meta);
        };
        const conversation = (thread.vm.engine as LocalEngine).getConversation(thread.id);
        conversation.queueFollowup('f1', undefined, {}, 'queue');
        await thread.vm.catalog.refresh();
        conversation.queueFollowup('f2', undefined, {}, 'queue');
        gate.open();
        await thread.vm.catalog.settleWrites();
        expect(thread.followups.map(f => f.text)).toEqual(['f1', 'f2']);
        expect((await store.getThreadMeta(thread.id))?.followups?.map(f => f.text)).toEqual(['f1', 'f2']);
    });

    it('Regression_2026_12_H keeps the annotations when the user types before they load', async () => {
        const store = makeMemoryStore();
        const first = await startChat({ provider: makeIdleProvider(), store });
        first.addMarginNote('turn', 'b0', 'note');
        first.setDraftText('draft');
        await first.vm.catalog.settleWrites();
        const gate = makeGate();
        const load = store.loadAnnotations.bind(store);
        store.loadAnnotations = async id => {
            await gate.promise;
            return load(id);
        };
        const vm = new ArcViewModel({ provider: makeIdleProvider(), store, settingsStorage: makeMemorySettingsStorage() });
        const starting = vm.init();
        await vi.waitFor(() => expect(vm.active).toBeDefined());
        vm.active!.setDraftText('typed');
        gate.open();
        await starting;
        await vm.catalog.settleWrites();
        expect(vm.active!.annotations.notes.map(note => note.text)).toEqual(['note']);
        expect(vm.active!.draftText).toBe('typed');
        const saved = await load(vm.active!.id);
        expect(saved.notes.map(note => note.text)).toEqual(['note']);
        expect(saved.draft?.text).toBe('typed');
    });

    it('Regression_2026_12_I keeps a follow-up queued if saving it as a turn fails', async () => {
        const store = makeMemoryStore();
        const thread = await startChat({ provider: makeIdleProvider(), store });
        (thread.vm.engine as LocalEngine).getConversation(thread.id).queueFollowup('later', undefined, thread.captureRunSettings(), 'queue');
        store.saveTurns = async () => {
            throw new Error('disk full');
        };
        await expect(thread.resume()).rejects.toThrow('disk full');
        expect(thread.followups.map(f => f.text)).toEqual(['later']);
        expect(thread.isResumable).toBe(true);
    });

    it('Regression_2026_12_J keeps the effort chosen while the agent runs', async () => {
        const store = makeMemoryStore();
        const gate = makeGate();
        const provider: InferenceProvider = {
            id: 'slow',
            async *streamChat() {
                await gate.promise;
                yield { kind: 'content', text: 'ok' };
            },
        };
        const thread = await startChat({ provider, store });
        const sending = thread.send('hi');
        expect(thread.isBusy).toBe(true);
        thread.setEffort('high');
        gate.open();
        await sending;
        await thread.vm.catalog.settleWrites();
        expect((await store.getThreadMeta(thread.id))?.effort).toBe('high');
    });

    it('Regression_2026_12_K loads again after a failed load', async () => {
        const store = makeMemoryStore();
        const thread = await startChat({ provider: makeIdleProvider(), store });
        const loadWindow = store.loadWindow.bind(store);
        let isOffline = true;
        store.loadWindow = async (id, options) => {
            if (isOffline) {
                throw new Error('offline');
            }
            return loadWindow(id, options);
        };
        const view = new ThreadViewModel(thread.vm, 'stored');
        await expect(view.load()).rejects.toThrow('offline');
        isOffline = false;
        await view.load();
        expect(view.isLoaded).toBe(true);
    });

    it('Regression_2026_12_L ignores settings that fail to save, and saves them in order', async () => {
        const failing = new SettingsStore({
            load: () => ({}),
            save: () => {
                throw new Error('quota');
            },
        });
        expect(() => failing.set('a', 1)).not.toThrow();
        expect(failing.get('a', 0)).toBe(1);

        const gates = [makeGate(), makeGate()];
        const saved: string[] = [];
        let saves = 0;
        const ordered = new SettingsStore({
            load: () => ({}),
            save: async values => {
                await gates[saves++].promise;
                saved.push(String(values.k));
            },
        });
        ordered.set('k', 'old');
        ordered.set('k', 'new');
        gates[1].open();
        gates[0].open();
        await vi.waitFor(() => expect(saved).toEqual(['old', 'new']));
    });
});

async function startChat(options: ArcViewModelOptions): Promise<ThreadViewModel> {
    const vm = new ArcViewModel({ store: makeMemoryStore(), settingsStorage: makeMemorySettingsStorage(), ...options });
    await vm.init();
    return vm.active!;
}

/** Simulates restarting the app: waits for the writes of `thread`'s view model, then starts another
 *  with `options`, which should share its store (and settings, to reopen the same conversation). */
async function restartChat(thread: ThreadViewModel, options: ArcViewModelOptions): Promise<ThreadViewModel> {
    await thread.vm.catalog.settleWrites();
    return startChat(options);
}

function getThreadIds(vm: ArcViewModel): string[] {
    return vm.catalog.threads.map(meta => meta.id);
}

async function runSendSoonMidResponse(events: readonly InferenceEvent[], followupDelayMs: number) {
    const gate = makeGate();
    const { provider, calls } = makeScriptedProvider(async function* (_request, call) {
        if (call === 1) {
            yield { kind: 'reasoning', text: 'Thinking' };
            await gate.promise;
            yield* events;
            yield { kind: 'done', metrics: {}, finish: 'stop' };
            return;
        }
        yield* reply('Steered');
    });
    const thread = await startChat({ provider, autoTitle: false, followupMode: 'soon', followupDelayMs });
    const run = thread.send('go');
    await vi.waitFor(() => expect(calls).toHaveLength(1));
    await thread.send('steer');
    expect(thread.followups[0].soon).toBe(true);
    gate.open();
    await run;
    expect(calls).toHaveLength(2);
    return { thread, calls };
}

/** Sends 'go' to a provider that runs `scripts` on its first calls and replies 'Retried' after. */
async function sendAndFail(scripts: Array<() => AsyncGenerator<InferenceEvent>>, plugins: ToolPlugin[] = []) {
    const { provider, calls } = makeScriptedProvider((_request, call) => scripts[call - 1]?.() ?? reply('Retried'));
    const thread = await startChat({ provider, autoTitle: false, plugins });
    await thread.send('go');
    return { thread, calls };
}

/** Sends 'Go' to a provider that calls a tool in each response but the last, ending each response
 *  with the next of `responseMetrics`. */
async function runToolLoopWithMetrics(responseMetrics: TurnMetrics[]) {
    const { provider } = makeScriptedProvider(async function* (_request, call) {
        const isLast = call === responseMetrics.length;
        if (!isLast) {
            yield { kind: 'tool_call', id: `c${call}`, name: 'noop', arguments: {} };
        }
        yield { kind: 'done', metrics: responseMetrics[call - 1], finish: isLast ? 'stop' : 'tool_calls' };
    });
    const plugin: ToolPlugin = {
        id: 'noop',
        tools: [{
            name: 'noop',
            description: 'Does nothing',
            parameters: { type: 'object' },
            execute: async () => ({ ok: true, text: '' }),
        }],
    };
    const store = makeMemoryStore();
    const thread = await startChat({ provider, store, autoTitle: false, plugins: [plugin] });
    await thread.send('Go');
    return { thread, store };
}

function makeScriptedProvider(
    script: (request: InferenceRequest, call: number) => AsyncGenerator<InferenceEvent>,
): { provider: InferenceProvider; calls: InferenceRequest[] } {
    const calls: InferenceRequest[] = [];
    const provider: InferenceProvider = {
        id: 'scripted',
        streamChat(request) {
            calls.push({ ...request, messages: structuredClone(request.messages) });
            return script(request, calls.length);
        },
    };
    return { provider, calls };
}

/** A provider whose responses are empty. */
function makeIdleProvider(): InferenceProvider {
    return { id: 'idle', async *streamChat() {} };
}

async function* reply(text: string): AsyncGenerator<InferenceEvent> {
    yield { kind: 'content', text };
    yield { kind: 'done', metrics: {}, finish: 'stop' };
}

function makeToolPlugin(name: string, execute: ToolDefinition['execute']): ToolPlugin {
    return { id: name, tools: [{ name, description: name, parameters: { type: 'object' }, execute }] };
}

function makeGate(): { promise: Promise<void>; open(): void } {
    let open!: () => void;
    const promise = new Promise<void>(resolve => {
        open = resolve;
    });
    return { promise, open };
}

/** Gets the view model of a subagent's conversation, loaded once its writes are done. */
async function loadSubagent(vm: ArcViewModel, threadId: string): Promise<ThreadViewModel> {
    await vm.catalog.settleWrites(threadId);
    const thread = vm.getThread(threadId);
    await thread.load();
    return thread;
}

/** Loads and summarizes the conversation of a subagent. */
async function summarizeSubagent(vm: ArcViewModel, threadId: string): Promise<string[]> {
    return summarizeTurns((await loadSubagent(vm, threadId)).turns);
}

function summarizeTurns(turns: readonly ChatTurn[]): string[] {
    return turns.map(turn => (turn.role === 'user' ? getTurnText(turn) : `A:${getTurnText(turn)}`));
}

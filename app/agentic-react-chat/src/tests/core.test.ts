import 'fake-indexeddb/auto';
import { describe, expect, it, vi } from 'vitest';

import { ChatController, type FollowupMode } from '../core/ChatController.js';
import { makeApiHarness } from '../harnesses/api-harness.js';
import { buildSystemPrompt, DEFAULT_CALLOUT_GUIDANCE } from '../core/system-prompt.js';
import { makeAnthropicProvider } from '../providers/anthropic.js';
import { makeOpenAIProvider } from '../providers/openai.js';
import { readSseEvents } from '../providers/sse.js';
import { IndexedDBThreadStore, makeIndexedDBStore } from '../store/indexeddb-store.js';
import { makeMemoryStore, MemoryThreadStore } from '../store/memory-store.js';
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
    ThreadMeta,
    ThreadStore,
    ToolDefinition,
    ToolPlugin,
    WorkspaceAdapter,
} from '../types.js';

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

describe.each([
    { name: 'MemoryThreadStore', create: () => makeMemoryStore() },
    {
        name: 'IndexedDBThreadStore',
        create: () => makeIndexedDBStore(`test-db-${Date.now()}-${Math.random().toString(36).slice(2)}`),
    },
])('$name', ({ create }) => {
    it('sorts threads, paginates windows, searches history, truncates, and deletes', async () => {
        const store: ThreadStore = create();
        expect(store instanceof MemoryThreadStore || store instanceof IndexedDBThreadStore).toBe(true);

        const t1: ThreadMeta = { id: 't1', title: 'Alpha Project', createdAt: 10, updatedAt: 100, turnCount: 0 };
        const t2: ThreadMeta = {
            id: 't2',
            title: 'Settled Work',
            createdAt: 20,
            updatedAt: 500,
            settled: true,
            turnCount: 0,
        };
        const t3: ThreadMeta = { id: 't3', title: 'Beta Notes', createdAt: 30, updatedAt: 300, turnCount: 0 };
        const t4: ThreadMeta = {
            id: 't4',
            title: 'Archived Alpha',
            createdAt: 40,
            updatedAt: 900,
            archived: true,
            turnCount: 0,
        };

        await Promise.all([
            store.saveThreadMeta(t1),
            store.saveThreadMeta(t2),
            store.saveThreadMeta(t3),
            store.saveThreadMeta(t4),
        ]);

        const activeList = await store.listThreads();
        expect(activeList.map(m => m.id)).toEqual(['t3', 't1', 't2']);

        const fullList = await store.listThreads({ includeArchived: true });
        expect(fullList.map(m => m.id)).toEqual(['t4', 't3', 't1', 't2']);

        const turns: ChatTurn[] = [
            { id: 'u1', role: 'user', content: 'First message about widgets', createdAt: 1 },
            { id: 'a1', role: 'assistant', content: 'Widgets are great!', createdAt: 2 },
            { id: 'u2', role: 'user', content: 'Second message about gadgets', createdAt: 3 },
            { id: 'a2', role: 'assistant', content: 'Gadgets reply', createdAt: 4 },
            { id: 'u3', role: 'user', content: 'Third message about widgets again', createdAt: 5 },
        ];
        await store.saveTurns('t1', turns);

        // Windowed load (trailing 2, then earlier 2, then remaining 1).
        const win1 = await store.loadWindow('t1', { limit: 2 });
        expect(win1.turns.map(t => t.id)).toEqual(['a2', 'u3']);
        expect(win1.totalTurns).toBe(5);
        expect(win1.startIndex).toBe(3);
        expect(win1.hasEarlier).toBe(true);

        const win2 = await store.loadWindow('t1', { limit: 2, beforeIndex: win1.startIndex });
        expect(win2.turns.map(t => t.id)).toEqual(['a1', 'u2']);
        expect(win2.startIndex).toBe(1);
        expect(win2.hasEarlier).toBe(true);

        const win3 = await store.loadWindow('t1', { limit: 2, beforeIndex: win2.startIndex });
        expect(win3.turns.map(t => t.id)).toEqual(['u1']);
        expect(win3.startIndex).toBe(0);
        expect(win3.hasEarlier).toBe(false);

        // Case-insensitive search across title & turns.
        const widgetHits = await store.searchThreads('WIDGETS');
        expect(widgetHits).toHaveLength(1);
        expect(widgetHits[0].threadId).toBe('t1');
        expect(widgetHits[0].matchCount).toBe(3);
        expect(widgetHits[0].snippet.toLowerCase()).toContain('widgets');

        const alphaWithoutArchived = await store.searchThreads('alpha');
        expect(alphaWithoutArchived.map(h => h.threadId)).toEqual(['t1']);
        const alphaWithArchived = await store.searchThreads('alpha', { includeArchived: true });
        expect(alphaWithArchived.map(h => h.threadId)).toEqual(['t4', 't1']);

        // Annotations & truncation cleanup.
        await store.saveAnnotations('t1', {
            blocks: {
                'u1:b0': { highlight: 'yellow' },
                'u2:b0': { collapsed: true },
                'u3:b1': { size: 'lg' },
            },
            notes: [
                { id: 'n1', turnId: 'u1', blockKey: 'b0', text: 'Keep me', createdAt: 10 },
                { id: 'n2', turnId: 'a2', blockKey: 'b0', text: 'Remove me', createdAt: 11 },
            ],
        });

        const removed = await store.truncateFrom('t1', 'u2');
        expect(removed?.id).toBe('u2');
        expect(removed?.content).toBe('Second message about gadgets');

        const remainingTurns = await store.loadAllTurns('t1');
        expect(remainingTurns.map(t => t.id)).toEqual(['u1', 'a1']);

        const updatedMeta = await store.getThreadMeta('t1');
        expect(updatedMeta?.turnCount).toBe(2);

        const cleanedAnn = await store.loadAnnotations('t1');
        expect(cleanedAnn.blocks).toEqual({ 'u1:b0': { highlight: 'yellow' } });
        expect(cleanedAnn.notes.map(n => n.id)).toEqual(['n1']);

        await store.deleteThread('t1');
        expect(await store.getThreadMeta('t1')).toBeUndefined();
        expect(await store.loadAllTurns('t1')).toEqual([]);
        expect(await store.loadAnnotations('t1')).toEqual({ blocks: {}, notes: [] });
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
            { id: 'claude-y', isDefault: true }, { id: 'claude-x', name: 'Claude X' },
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
        const fakeWorkspace = { mode: 'browser' } as WorkspaceAdapter;
        const plugins: ToolPlugin[] = [
            { id: 'p1', tools: [], systemPromptFragment: 'Use search wisely.' },
            {
                id: 'p2',
                tools: [],
                systemPromptFragment: ({ workspace }) => `Workspace mode: ${workspace?.mode ?? 'none'}.`,
            },
        ];

        const defaultPrompt = buildSystemPrompt(undefined, plugins, fakeWorkspace);
        expect(defaultPrompt).toContain(DEFAULT_CALLOUT_GUIDANCE);
        expect(defaultPrompt).toContain('[!TIP]');
        expect(defaultPrompt).toContain('[!WARNING]');
        expect(defaultPrompt).toContain('[!NOTE]');
        expect(defaultPrompt).toContain('<details>');
        expect(defaultPrompt).toContain('Use search wisely.');
        expect(defaultPrompt).toContain('Workspace mode: browser.');

        const withUser = buildSystemPrompt({ user: 'Speak concisely.' }, plugins, fakeWorkspace);
        expect(withUser.endsWith('\n\nSpeak concisely.')).toBe(true);

        const customString = buildSystemPrompt({ native: 'Custom native.', user: 'User part.' }, plugins);
        expect(customString).toBe('Custom native.\n\nUser part.');

        const customFn = buildSystemPrompt({
            native: fragments => `COUNT=${fragments.length}\n${fragments[1]}`,
        }, plugins);
        expect(customFn).toBe('COUNT=3\nUse search wisely.');
    });
});

describe('ChatController', () => {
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

        const ctrl = new ChatController({
            provider,
            store: makeMemoryStore(),
            autoTitle: false,
            plugins: [mathPlugin],
            systemPrompt: { native: 'System base' },
        });
        await ctrl.init();

        await ctrl.send('What is 2 + 3?');
        await ctrl.send('Now double it.');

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

        expect(ctrl.turns).toHaveLength(4);
        expect(ctrl.turns[1].parts?.map(part => part.kind)).toEqual(['reasoning', 'toolCalls', 'content']);
        expect(ctrl.turns[1].toolCalls?.[0].result?.text).toBe('5');
        expect(ctrl.turns[1].content).toBe('The sum is 5.');
        expect(ctrl.turns[3].content).toBe('Doubled is 10.');
        expect(ctrl.contextUsage).toEqual({ usedTokens: 107, maxTokens: 8192 });
    });

    it('generates titles by default, even when the provider is not concurrent', () => {
        const ctrl = new ChatController({
            provider: makeSimpleProvider({ maxConcurrency: 1 }, () => 'Reply'),
            store: makeMemoryStore(),
        });
        expect(ctrl.autoTitleEnabled).toBe(true);
    });

    it('obeys maxConcurrency for auto-title and never overwrites a manual rename', async () => {
        const singleCtrl = new ChatController({
            provider: makeSimpleProvider({ maxConcurrency: 1 }, () => 'Reply'),
            store: makeMemoryStore(),
            autoTitle: 'auto',
        });
        expect(singleCtrl.autoTitleEnabled).toBe(false);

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

        const ctrl = new ChatController({
            provider: concurrentProvider,
            store: makeMemoryStore(),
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
        expect(ctrl.autoTitleEnabled).toBe(true);

        await ctrl.send('Explain quantum tunneling');
        const threadId = ctrl.activeThreadId!;
        expect(titleRequests).toHaveLength(1);
        expect(titleRequests[0].tools).toBeUndefined();

        // User manually renames before the slow auto-title finishes.
        await ctrl.renameThread(threadId, 'My Custom Title');
        resolveTitleGate();
        await flushMicrotasks();

        expect(ctrl.threads.find(item => item.id === threadId)?.title).toBe('My Custom Title');

        // On a second new thread without manual rename, auto-title applies cleanly.
        const secondCtrl = new ChatController({
            provider: makeSimpleProvider({ maxConcurrency: 2 }, req => (
                req.maxTokens === 32 ? 'Quantum Tunneling Basics' : 'Answer'
            )),
            store: makeMemoryStore(),
        });
        await secondCtrl.send('Tell me about tunneling');
        await flushMicrotasks();
        expect(secondCtrl.threads[0].title).toBe('Quantum Tunneling Basics');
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

        const ctrl = new ChatController({
            provider,
            store: makeMemoryStore(),
            autoTitle: false,
            plugins: [plugin],
            initialWorkingFolder: '/repo/a',
        });
        ctrl.setEffort('high');

        const sendPromise = ctrl.send('Inspect repo');
        await toolStartedPromise;

        // Mutate UI settings mid-run.
        ctrl.setEffort('low');
        ctrl.setWorkingFolder('/repo/b');
        releaseTool();
        await sendPromise;

        expect(seenFolder).toBe('/repo/a');
        expect(seenEffort).toBe('high');
        expect(ctrl.turns[0].effort).toBe('high');
        expect(ctrl.turns[0].workingFolder).toBe('/repo/a');
        expect(ctrl.workingFolder).toBe('/repo/b');
    });

    it('rewinds a conversation, restores draft and pictures, and copies margin notes to composer', async () => {
        const ctrl = new ChatController({
            provider: makeSimpleProvider({ maxConcurrency: 1 }, () => 'Assistant reply'),
            store: makeMemoryStore(),
        });

        const pic = { url: 'data:image/png;base64,BBBB', name: 'chart.png' };
        await ctrl.send('First prompt');
        await ctrl.send('Second prompt with image', [pic]);

        const firstTurnId = ctrl.turns[0].id;
        const secondUserTurnId = ctrl.turns[2].id;

        await ctrl.setBlockAnnotation(firstTurnId, 'p0', { highlight: 'yellow' });
        await ctrl.setBlockAnnotation(secondUserTurnId, 'p0', { collapsed: true });
        const note1 = await ctrl.addMarginNote(firstTurnId, 'p0', 'Remember this point');
        await ctrl.addMarginNote(secondUserTurnId, 'p0', 'Will be pruned');

        await ctrl.copyNoteToComposer(note1.id);
        expect(ctrl.composerDraft).toBe('Remember this point');
        expect(ctrl.annotations.notes.find(n => n.id === note1.id)?.copiedToChat).toBe(true);

        await ctrl.updateMarginNote(note1.id, 'Updated margin note');
        expect(ctrl.annotations.notes.find(n => n.id === note1.id)?.text).toBe('Updated margin note');

        await ctrl.rewindTo(secondUserTurnId);
        expect(ctrl.turns).toHaveLength(2);
        expect(ctrl.composerDraft).toBe('Second prompt with image');
        expect(ctrl.composerPictures).toEqual([pic]);
        expect(ctrl.annotations.blocks[`${secondUserTurnId}:p0`]).toBeUndefined();
        expect(ctrl.annotations.blocks[`${firstTurnId}:p0`]).toEqual({ highlight: 'yellow' });
        expect(ctrl.annotations.notes.map(n => n.id)).toEqual([note1.id]);

        await ctrl.deleteMarginNote(note1.id);
        expect(ctrl.annotations.notes).toHaveLength(0);
    });

    it('retries a failed request by replacing its empty turn', async () => {
        const { ctrl, calls } = await sendAndFail([async function* () {
            throw new Error('No model is loaded');
        }]);
        expect(ctrl.turns[1].error).toBe('No model is loaded');

        await ctrl.retry(ctrl.turns[1].id);
        expect(summarizeTurns(ctrl.turns)).toEqual(['go', 'A:Retried']);
        expect(calls[1].messages).toEqual(calls[0].messages);
    });

    it('retries a response that failed midway by continuing after its partial output', async () => {
        const { ctrl, calls } = await sendAndFail([async function* () {
            yield { kind: 'content', text: 'Partial' };
            throw new Error('Connection reset');
        }]);

        await ctrl.retry(ctrl.turns[1].id);
        expect(summarizeTurns(ctrl.turns)).toEqual(['go', 'A:Partial', 'A:Retried']);
        expect(ctrl.turns[1].error).toBe('Connection reset');
        expect(calls[1].messages.at(-1)).toMatchObject({ role: 'assistant', content: 'Partial' });
    });

    it('keeps text that failed after a tool round in the history it retries with', async () => {
        const { ctrl, calls } = await sendAndFail([
            async function* () {
                yield { kind: 'tool_call', id: 'c1', name: 'probe', arguments: {} };
                yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
            },
            async function* () {
                yield { kind: 'content', text: 'Partial after tool' };
                throw new Error('Connection reset');
            },
        ], [makeToolPlugin('probe', async () => ({ ok: true, text: 'probed' }))]);

        await ctrl.retry(ctrl.turns[1].id);
        expect(calls[2].messages.slice(-3)).toMatchObject([
            { role: 'assistant', toolCalls: [{ id: 'c1' }] },
            { role: 'tool', content: 'probed' },
            { role: 'assistant', content: 'Partial after tool' },
        ]);
    });

    it('retries only the failed last turn', async () => {
        const { ctrl, calls } = await sendAndFail([async function* () {
            throw new Error('Down');
        }]);
        await ctrl.retry(ctrl.turns[0].id);
        expect(calls).toHaveLength(1);
    });

    it('Regression_2026_12_13 retries without the tool calls of a response that broke off', async () => {
        const { ctrl, calls } = await sendAndFail([async function* () {
            yield { kind: 'tool_call', id: 'c1', name: 'probe', arguments: {} };
            throw new Error('Connection reset');
        }], [makeToolPlugin('probe', async () => ({ ok: true, text: 'probed' }))]);
        expect(ctrl.turns[1].toolCalls).toEqual([]);
        expect(ctrl.turns[1].parts).toEqual([]);

        await ctrl.retry(ctrl.turns[1].id);
        expect(summarizeTurns(ctrl.turns)).toEqual(['go', 'A:Retried']);
        expect(calls[1].messages).toEqual(calls[0].messages);
    });

    it('Regression_2026_12_14 answers an async question answered during the last tool round', async () => {
        const gate = makeGate();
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
            await gate.promise;
            return { ok: true, text: 'asked' };
        });
        const ctrl = new ChatController({
            provider, store: makeMemoryStore(), autoTitle: false, maxToolRounds: 1, plugins: [ask],
        });
        const run = ctrl.send('go');
        await vi.waitFor(() => expect(questionId).not.toBe(''));
        await ctrl.answerQuestion(questionId, 'Staging');
        gate.open();
        await run;
        await vi.waitFor(() => expect(calls).toHaveLength(2));
        expect(calls[1].messages.at(-1)?.content).toContain('Staging');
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
        const ctrl = new ChatController({
            provider, store: makeMemoryStore(), autoTitle: false, followupMode: 'soon',
            isFollowupPoint: () => true, plugins: [slow],
        });
        const run = ctrl.send('go');
        await vi.waitFor(() => expect(ran).toHaveLength(1));
        await ctrl.send('steer');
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
                        yield { kind: 'content', text: 'Done.' };
                        yield { kind: 'metrics', metrics: { promptTokens: 10, outputTokens: 5 } };
                        yield { kind: 'notice', text: 'Note' };
                    },
                };
            },
            generateText: async () => '"Listing files"',
        };
        const ctrl = new ChatController({
            harnesses: [harness],
            store: makeMemoryStore(),
            autoTitle: true,
            plugins: [makeToolPlugin('probe', async () => ({ ok: true, text: 'probed' }))],
            systemPrompt: { user: 'Be brief.' },
        });
        await ctrl.send('List files');
        await ctrl.send('Again');

        expect(sessions).toHaveLength(1);
        expect(sessions[0].tools.map(tool => tool.name)).toEqual(['probe']);
        expect(sessions[0].systemPrompt).toContain('Be brief.');
        expect(requests[1].history.map(turn => turn.content)).toEqual(['List files', 'Listed.\n\nDone.', 'Again']);
        expect(ctrl.turns[1]).toMatchObject({
            content: 'Listed.\n\nDone.',
            reasoning: 'Hmm',
            notice: 'Note',
            toolCalls: [{ id: 't1', name: 'Bash', running: false, result: { text: 'a.ts' } }],
        });
        expect(ctrl.turns[1].parts?.map(part => part.kind)).toEqual(['reasoning', 'toolCalls', 'content']);
        expect(ctrl.contextUsage.usedTokens).toBe(15);
        await vi.waitFor(() => expect(ctrl.threads[0].title).toBe('Listing files'));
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
                    const lastTurn = ctrl.turns[ctrl.turns.length - 1];
                    const qId = lastTurn.questions?.[lastTurn.questions.length - 1]?.id;
                    if (qId && timeoutMs > 100) {
                        questionCreated(qId);
                    }
                    capturedRecord = await promise;
                    return { ok: true, text: `${capturedRecord.status}:${capturedRecord.answer ?? ''}` };
                },
            }],
        };

        const ctrl = new ChatController({
            provider,
            store: makeMemoryStore(),
            autoTitle: false,
            plugins: [plugin],
        });

        const run1 = ctrl.send('Ask me something');
        const qId = await waitForQuestion;
        await ctrl.answerQuestion(qId, 'Blue', ['Blue']);
        await run1;

        expect(capturedRecord?.status).toBe('answered');
        expect(capturedRecord?.answer).toBe('Blue');
        expect(capturedRecord?.selectedOptions).toEqual(['Blue']);

        // Second prompt triggers a short timeout.
        await ctrl.send('Ask me with short timeout');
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

        const ctrl = new ChatController({
            provider,
            store: makeMemoryStore(),
            autoTitle: false,
            plugins: [plugin],
        });

        // Case 1: Answer arrives WHILE agent is still busy -> injected at next model-call boundary.
        const busyRun = ctrl.send('Start busy async flow');
        await waitSecondTool;
        expect(askedIds).toHaveLength(1);
        expect(ctrl.busy).toBe(true);

        await ctrl.answerQuestion(askedIds[0], 'Deploy to staging');
        pendingToolRelease();
        await busyRun;

        const round2Messages = seenRequests[1].messages;
        const injectedMsg = round2Messages[round2Messages.length - 1];
        expect(injectedMsg.role).toBe('user');
        expect(injectedMsg.content).toContain('Deploy to staging');

        // Case 2: Answer arrives WHILE agent is idle -> starts a follow-up turn.
        await ctrl.send('Start idle async flow');
        expect(ctrl.busy).toBe(false);
        expect(askedIds).toHaveLength(2);

        const turnsBeforeAnswer = ctrl.turns.length;
        await ctrl.answerQuestion(askedIds[1], 'Ship to prod');
        expect(ctrl.turns.length).toBe(turnsBeforeAnswer + 2);
        expect(ctrl.turns[ctrl.turns.length - 2].content).toContain('Ship to prod');
        expect(ctrl.turns[ctrl.turns.length - 1].content).toBe('Follow-up processed idle answer.');
    });

    it('guards deleting a busy thread and supports panel tabs, archive/search, and pagination', async () => {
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

        const ctrl = new ChatController({
            provider,
            store: makeMemoryStore(),
            windowSize: 2,
        });
        const meta = await ctrl.newThread();
        const run = ctrl.send('Hold on');
        await waitStream;

        // Deleting while busy must be ignored.
        await ctrl.deleteThread(meta.id);
        expect(ctrl.threads.some(item => item.id === meta.id)).toBe(true);

        releaseStream();
        await run;

        // Panel tabs.
        ctrl.openPanelTab({ id: 'tab1', kind: 'file', title: 'a.ts', path: 'a.ts' });
        ctrl.openPanelTab({ id: 'tab2', kind: 'search', title: 'Search', query: 'foo' });
        expect(ctrl.rightPanelOpen).toBe(true);
        expect(ctrl.activePanelTabId).toBe('tab2');
        ctrl.selectPanelTab('tab1');
        expect(ctrl.activePanelTabId).toBe('tab1');
        ctrl.closePanelTab('tab1');
        expect(ctrl.activePanelTabId).toBe('tab2');
        ctrl.closePanelTab('tab2');
        expect(ctrl.rightPanelOpen).toBe(false);

        // Search and archive.
        await ctrl.setSearchQuery('Hold');
        expect(ctrl.searchHits).toHaveLength(1);
        await ctrl.archiveThread(meta.id, true);
        expect(ctrl.threads).toHaveLength(0);
        await ctrl.setShowArchived(true);
        expect(ctrl.threads).toHaveLength(1);

        // Clean delete once idle.
        await ctrl.deleteThread(meta.id);
        expect(ctrl.threads).toHaveLength(0);
    });

    it('loads earlier turn windows and sorts settled threads below active threads', async () => {
        const store = makeMemoryStore();
        const ctrl = new ChatController({
            provider: makeSimpleProvider({ maxConcurrency: 1 }, () => 'Reply'),
            store,
            windowSize: 2,
        });
        const t1 = await ctrl.newThread();
        await ctrl.send('Message 1');
        await ctrl.send('Message 2');
        await ctrl.send('Message 3');

        await ctrl.selectThread(t1.id);
        expect(ctrl.turns).toHaveLength(2);
        expect(ctrl.totalTurns).toBe(6);
        expect(ctrl.hasEarlierTurns).toBe(true);

        await ctrl.loadEarlierTurns();
        expect(ctrl.turns).toHaveLength(4);
        expect(ctrl.hasEarlierTurns).toBe(true);

        await ctrl.loadEarlierTurns();
        expect(ctrl.turns).toHaveLength(6);
        expect(ctrl.hasEarlierTurns).toBe(false);

        const t2 = await ctrl.newThread();
        await ctrl.setSettled(t2.id, true);
        expect(ctrl.threads.map(m => m.id)).toEqual([t1.id, t2.id]);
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

        let controller!: ChatController;
        const plugin: ToolPlugin = {
            id: 'test',
            tools: [
                {
                    name: 'abort_me',
                    description: 'Aborts the controller during execution.',
                    parameters: { type: 'object', properties: {} },
                    execute: async () => {
                        controller.stop();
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

        controller = new ChatController({
            provider,
            store: makeMemoryStore(),
            plugins: [plugin],
            autoTitle: false,
        });
        await controller.send('Run two tools');
        await controller.send('Follow-up prompt');

        expect(capturedRequests).toHaveLength(2);
        const toolResults = capturedRequests[1].filter(m => m.role === 'tool');
        expect(toolResults.map(m => m.toolCallId)).toEqual(['tc1', 'tc2']);
    });

    it('Bug_2026_12_selectThreadRace ignores stale slower selectThread completions', async () => {
        const baseStore = makeMemoryStore();
        let releaseSlow!: () => void;
        const slowGate = new Promise<void>(resolve => {
            releaseSlow = resolve;
        });

        let slowThreadId = '';
        const store: ThreadStore = {
            ...baseStore,
            listThreads: (opts) => baseStore.listThreads(opts),
            getThreadMeta: (id) => baseStore.getThreadMeta(id),
            saveThreadMeta: (m) => baseStore.saveThreadMeta(m),
            deleteThread: (id) => baseStore.deleteThread(id),
            loadAllTurns: (id) => baseStore.loadAllTurns(id),
            saveTurns: (id, turns) => baseStore.saveTurns(id, turns),
            truncateFrom: (id, turnId) => baseStore.truncateFrom(id, turnId),
            searchThreads: (q, opts) => baseStore.searchThreads(q, opts),
            loadAnnotations: (id) => baseStore.loadAnnotations(id),
            saveAnnotations: (id, ann) => baseStore.saveAnnotations(id, ann),
            loadWindow: async (id, opts) => {
                if (id === slowThreadId) {
                    await slowGate;
                }
                return baseStore.loadWindow(id, opts);
            },
        };

        const ctrl = new ChatController({
            provider: makeSimpleProvider({}, () => 'ok'),
            store,
            autoTitle: false,
        });
        const t1 = await ctrl.newThread();
        const t2 = await ctrl.newThread();
        slowThreadId = t1.id;

        const slowSelect = ctrl.selectThread(t1.id);
        await ctrl.selectThread(t2.id);
        releaseSlow();
        await slowSelect;

        expect(ctrl.activeThreadId).toBe(t2.id);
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
            id: 'prompt', createdAt: 0, role: 'user', content: 'Test', workingFolder: '/earlier',
        }]);
        const provider: InferenceProvider = { id: 'idle', async *streamChat() {} };
        const ctrl = new ChatController({ provider, store });
        expect(await ctrl.listWorkingFolders()).toEqual(['/current', '/earlier']);
        await ctrl.deleteThread('old');
        expect(await ctrl.listWorkingFolders()).toEqual([]);
    });

    it('Regression_2026_12_2 restores each draft from IndexedDB and isolates sidebar tabs', async () => {
        const store = makeIndexedDBStore('thread-drafts-' + Date.now());
        const provider: InferenceProvider = { id: 'idle', async *streamChat() {} };
        const options = { provider, store, draftStorageKey: false as const };
        const ctrl = new ChatController(options);
        const a = await ctrl.newThread();
        ctrl.setComposerDraft('unfinished A');
        const b = await ctrl.newThread();
        ctrl.setComposerDraft('unfinished B');
        ctrl.openPanelTab({ id: 'file', kind: 'file', title: 'File' }, a.id);
        expect(ctrl.panelTabs).toHaveLength(0);
        await ctrl.selectThread(a.id);
        expect(ctrl.activePanelTabId).toBe('file');
        const restored = new ChatController(options);
        await restored.selectThread(a.id);
        expect(restored.composerDraft).toBe('unfinished A');
        await restored.selectThread(b.id);
        expect(restored.composerDraft).toBe('unfinished B');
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
        const ctrl = new ChatController({ provider, store: makeMemoryStore(), autoTitle: false });
        const first = await ctrl.newThread();
        const a = ctrl.send('one');
        await vi.waitFor(() => expect(signals).toHaveLength(1));
        await ctrl.newThread();
        expect(ctrl.busy).toBe(false);
        const b = ctrl.send('two');
        await vi.waitFor(() => expect(signals).toHaveLength(2));
        ctrl.stop();
        await b;
        expect(signals[0].aborted).toBe(false);
        await ctrl.selectThread(first.id);
        expect(ctrl.busy).toBe(true);
        expect(ctrl.turns.at(-1)?.content).toBe('waiting');
        ctrl.stop();
        await a;
    });
});

describe('model selection', () => {
    it('sends the chosen model, records it, and restores it with its thread', async () => {
        const { provider, calls } = makeScriptedProvider(() => reply('OK'));
        provider.listModels = async () => [
            { id: 'small', isDefault: true, efforts: ['low', 'high'], capabilities: { maxContext: 1000 } },
            { id: 'big', name: 'Big', efforts: ['low'], capabilities: { maxContext: 9000 } },
        ];
        const ctrl = new ChatController({ provider, store: makeMemoryStore(), autoTitle: false });
        await ctrl.init();
        expect(ctrl.model).toBe('small');
        expect(ctrl.capabilities.maxContext).toBe(1000);

        ctrl.setEffort('high');
        await ctrl.send('one');
        const first = ctrl.activeThreadId!;
        ctrl.setModel('big');
        expect(ctrl.effort).toBeUndefined();
        expect(ctrl.contextUsage.maxTokens).toBe(9000);
        await ctrl.send('two');

        expect(calls.map(call => [call.model, call.effort])).toEqual([['small', 'high'], ['big', undefined]]);
        expect(ctrl.turns.map(turn => turn.model)).toEqual(['small', 'small', 'big', 'big']);

        await ctrl.newThread();
        ctrl.setModel('small');
        ctrl.setEffort('low');
        await ctrl.send('three');
        await ctrl.selectThread(first);
        expect([ctrl.model, ctrl.effort]).toEqual(['big', undefined]);
    });
});

describe('switching harnesses', () => {
    it('continues a conversation in another harness without the first one\'s reasoning', async () => {
        const first = makeScriptedProvider(async function* () {
            yield { kind: 'reasoning', text: 'Private thought' };
            yield* reply('From first');
        });
        const second = makeScriptedProvider(() => reply('From second'));
        const ctrl = new ChatController({
            harnesses: [
                makeApiHarness({ ...first.provider, id: 'first' }),
                makeApiHarness({ ...second.provider, id: 'second' }),
            ],
            store: makeMemoryStore(),
            autoTitle: false,
        });
        await ctrl.init();
        await ctrl.send('one');
        const threadId = ctrl.activeThreadId!;
        ctrl.setModel(undefined, 'second');
        await ctrl.send('two');

        expect(second.calls[0].messages.slice(1)).toEqual([
            { role: 'user', content: 'one', pictures: undefined },
            { role: 'assistant', content: 'From first', reasoning: undefined },
            { role: 'user', content: 'two', pictures: undefined },
        ]);
        expect(ctrl.turns.map(turn => turn.harness)).toEqual(['first', 'first', 'second', 'second']);

        ctrl.setModel(undefined, 'first');
        await ctrl.send('three');
        expect(first.calls[1].messages.slice(1, 3)).toMatchObject([
            { role: 'user', content: 'one' },
            { role: 'assistant', content: 'From first', reasoning: 'Private thought' },
        ]);

        ctrl.setModel(undefined, 'second');
        await ctrl.newThread();
        await ctrl.selectThread(threadId);
        expect(ctrl.harness.id).toBe('first');
        expect(() => ctrl.setModel(undefined, 'missing')).toThrow();
    });
});

describe('subagents', () => {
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

    function makeController(provider: InferenceProvider, followupMode: FollowupMode = 'queue'): ChatController {
        return new ChatController({
            harnesses: [makeApiHarness(provider, { subagents: true })],
            store: makeMemoryStore(), autoTitle: false, followupMode,
        });
    }

    it('runs a spawned subagent in a fresh session and nests its transcript under the call', async () => {
        const { provider, calls } = makeSpawningProvider(() => reply('Report'));
        const ctrl = makeController(provider);
        await ctrl.send('go');

        expect(calls[0].tools?.map(tool => tool.name)).toEqual(['spawn_agent']);
        expect(calls[1].tools).toBeUndefined();
        expect(calls[1].messages.map(message => message.role)).toEqual(['system', 'user']);
        expect(calls[1].messages[1].content).toBe('Find x');
        expect(ctrl.turns[1]).toMatchObject({
            content: 'Final',
            toolCalls: [{
                id: 's1', result: { ok: true, text: 'Report' },
                agent: { id: 's1', name: 'helper', status: 'done', turn: { content: 'Report' } },
            }],
        });
    });

    it('lets an Interrupt wait for the subagent, while Stop stops it', async () => {
        const gate = makeGate();
        const { provider } = makeSpawningProvider(async function* () {
            await gate.promise;
            yield* reply('Report');
        });
        const ctrl = makeController(provider, 'now');
        const run = ctrl.send('go');
        await vi.waitFor(() => expect(ctrl.runningSubagents).toBe(1));
        await ctrl.send('steer');
        gate.open();
        await run;
        expect(ctrl.turns[1].toolCalls?.[0]).toMatchObject({ result: { ok: true }, agent: { status: 'done' } });
        expect(summarizeTurns(ctrl.turns).slice(2)).toEqual(['steer', 'A:Final']);

        const stopped = makeSpawningProvider(async function* ({ signal }) {
            await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
            throw new Error('aborted');
        });
        const ctrl2 = makeController(stopped.provider);
        const run2 = ctrl2.send('go');
        await vi.waitFor(() => expect(ctrl2.runningSubagents).toBe(1));
        ctrl2.stop();
        await run2;
        expect(ctrl2.turns[1].toolCalls?.[0]).toMatchObject({
            result: { ok: false, text: 'The subagent stopped: the user stopped the agent. Its partial report: (none)' },
            agent: { status: 'stopped' },
        });
    });

    it('Bug_2026_12_stopAfterInterrupt stops a subagent an Interrupt spared, and drops the follow-up', async () => {
        const { provider } = makeSpawningProvider(async function* ({ signal }) {
            await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
            throw new Error('aborted');
        });
        const ctrl = makeController(provider, 'now');
        const run = ctrl.send('go');
        await vi.waitFor(() => expect(ctrl.runningSubagents).toBe(1));
        await ctrl.send('steer');
        ctrl.stop();
        await run;
        expect(ctrl.turns[1].toolCalls?.[0].agent?.status).toBe('stopped');
        expect(ctrl.followups.map(followup => followup.text)).toEqual(['steer']);
        expect(ctrl.turns).toHaveLength(2);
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
        const ctrl = new ChatController({
            harnesses: [makeApiHarness(provider, { subagents: true })],
            store: makeMemoryStore(), autoTitle: false, followupMode: 'now', plugins: [ask],
        });
        const run = ctrl.send('go');
        await vi.waitFor(() => expect(ctrl.turns.at(-1)?.questions).toHaveLength(1));
        await ctrl.send('steer');
        expect(ctrl.turns[1].questions?.[0].status).toBe('pending');
        ctrl.stopAgent('s1');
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
        const ctrl = new ChatController({ harnesses: [harness], store, autoTitle: false });
        await ctrl.send('go');
        expect(ctrl.turns[1].toolCalls?.[0].agent?.turn.toolCalls).toMatchObject([
            { id: 'c1', running: false, result: { ok: false, text: 'Ended without a result.' } },
        ]);

        const reloaded = new ChatController({ harnesses: [harness], store, autoTitle: false });
        await reloaded.init();
        expect(reloaded.turns[1].toolCalls?.[0].agent).toMatchObject({ id: 't1', status: 'stopped' });
    });

    it('stops one subagent and lets the main agent continue', async () => {
        const { provider } = makeSpawningProvider(async function* ({ signal }) {
            yield { kind: 'content', text: 'Half' };
            await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
            throw new Error('aborted');
        });
        const ctrl = makeController(provider);
        const run = ctrl.send('go');
        await vi.waitFor(() => expect(ctrl.turns.at(-1)?.toolCalls?.[0]?.agent?.turn.content).toBe('Half'));
        ctrl.stopAgent('s1');
        await run;
        expect(ctrl.turns[1]).toMatchObject({
            content: 'Final',
            toolCalls: [{
                result: { text: 'The subagent stopped: the user stopped this subagent. Its partial report: Half' },
            }],
        });
    });
});

describe('settings of runs the user didn\'t start from the picker', () => {
    function makeTwoHarnessController(
        plugins: ToolPlugin[] = [],
        firstScript: Parameters<typeof makeScriptedProvider>[0] = () => reply('From first'),
    ) {
        const first = makeScriptedProvider(firstScript);
        first.provider.listModels = async () => [{ id: 'first-model', isDefault: true }];
        const second = makeScriptedProvider(() => reply('From second'));
        second.provider.listModels = async () => [{ id: 'second-model', isDefault: true }];
        const ctrl = new ChatController({
            harnesses: [
                makeApiHarness({ ...first.provider, id: 'first' }),
                makeApiHarness({ ...second.provider, id: 'second' }),
            ],
            store: makeMemoryStore(), autoTitle: false, plugins,
        });
        return { ctrl, first, second };
    }

    it('Bug_2026_12_harnessOnlyOverride uses that harness\'s default model', async () => {
        const { ctrl, second } = makeTwoHarnessController();
        await ctrl.init();
        ctrl.setEffort('high');
        await ctrl.send('hi', undefined, { harness: 'second' });
        expect([second.calls[0].model, second.calls[0].effort]).toEqual(['second-model', undefined]);
    });

    it('Bug_2026_12_backgroundAnswerHarness answers a question with its own thread\'s harness', async () => {
        let questionId = '';
        const ask = makeToolPlugin('ask', async (_args, ctx) => {
            questionId = (await ctx.askUser({ question: 'Where?', async: true })).id;
            return { ok: true, text: 'asked' };
        });
        const { ctrl, first, second } = makeTwoHarnessController([ask], async function* (_request, call) {
            if (call === 1) {
                yield { kind: 'tool_call', id: 'c1', name: 'ask', arguments: {} };
                yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
            } else {
                yield* reply('From first');
            }
        });
        await ctrl.init();
        await ctrl.send('start');
        await ctrl.newThread();
        ctrl.setModel(undefined, 'second');
        await ctrl.answerQuestion(questionId, 'Staging');
        expect(first.calls.at(-1)?.messages.at(-1)?.content).toContain('Staging');
        expect(second.calls).toEqual([]);
    });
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
        const ctrl = new ChatController({ provider, store: makeMemoryStore(), autoTitle: false });
        const run = ctrl.send('one');
        await vi.waitFor(() => expect(calls).toHaveLength(1));
        ctrl.setComposerDraft('two');
        await ctrl.send('two');
        await ctrl.send('three');
        expect(ctrl.followups.map(f => [f.text, f.soon])).toEqual([['two', false], ['three', false]]);
        expect(ctrl.composerDraft).toBe('');

        gate.open();
        await run;
        expect(ctrl.followups).toEqual([]);
        expect(summarizeTurns(ctrl.turns)).toEqual(['one', 'A:WorkingReply 1', 'two', 'three', 'A:Reply 2']);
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
        const ctrl = new ChatController({
            provider, store: makeMemoryStore(), autoTitle: false,
            plugins: [makeToolPlugin('wait', async () => {
                await toolGate.promise;
                return { ok: true, text: 'waited' };
            })],
        });
        const run = ctrl.send('go');
        await vi.waitFor(() => expect(ctrl.turns.at(-1)?.toolCalls?.[0]?.running).toBe(true));
        await ctrl.send('steer');
        ctrl.setFollowupSoon(ctrl.followups[0].id, true);
        expect(ctrl.followups[0].soon).toBe(true);

        toolGate.open();
        await run;
        expect(calls).toHaveLength(2);
        expect(calls[1].messages.slice(-3)).toMatchObject([
            { role: 'assistant', toolCalls: [{ id: 'c1' }] },
            { role: 'tool', toolCallId: 'c1', content: 'waited' },
            { role: 'user', content: 'steer' },
        ]);
        expect(summarizeTurns(ctrl.turns)).toEqual(['go', 'A:', 'steer', 'A:Steered']);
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
        const { ctrl, calls } = await runSendSoonMidResponse(events, 0);
        expect(calls[1].messages.slice(-2)).toEqual([
            { role: 'assistant', ...cutOff },
            { role: 'user', content: 'steer', pictures: undefined },
        ]);
        expect(summarizeTurns(ctrl.turns)).toEqual(['go', `A:${cutOff.content}`, 'steer', 'A:Steered']);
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
        const ctrl = new ChatController({
            provider, store: makeMemoryStore(), autoTitle: false,
            plugins: [makeToolPlugin('probe', async () => ({ ok: true, text: 'probed' }))],
        });
        const run = ctrl.send('go');
        await vi.waitFor(() => expect(ctrl.turns.at(-1)?.toolCalls).toHaveLength(1));
        ctrl.stop();
        await run;
        const notRun = 'Not run: the user stopped the agent.';
        expect(ctrl.turns[1].toolCalls).toMatchObject([{ id: 'c1', running: false, result: { text: notRun } }]);

        await ctrl.send('next');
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
        const ctrl = new ChatController({
            provider, store: makeMemoryStore(), autoTitle: false, followupMode: 'now',
            plugins: [makeToolPlugin('wait', async (_args, ctx) => {
                await new Promise(resolve => ctx.signal.addEventListener('abort', resolve, { once: true }));
                return { ok: false, text: 'aborted' };
            })],
        });
        const run = ctrl.send('go');
        await vi.waitFor(() => expect(ctrl.turns.at(-1)?.toolCalls?.[0]?.running).toBe(true));
        await ctrl.send('do this instead');
        await run;

        expect(ctrl.followups).toEqual([]);
        expect(calls[1].messages.slice(-4)).toMatchObject([
            { role: 'assistant', toolCalls: [{ id: 'c1' }, { id: 'c2' }] },
            { role: 'tool', toolCallId: 'c1', content: 'aborted' },
            { role: 'tool', toolCallId: 'c2', content: 'Not run: the user interrupted to send a new message.' },
            { role: 'user', content: 'do this instead' },
        ]);
        expect(summarizeTurns(ctrl.turns)).toEqual(['go', 'A:', 'do this instead', 'A:Redirected']);
        expect(ctrl.busy).toBe(false);
    });

    it('keeps the queue after Stop; Edit prepends to the composer and Send soon then sends at once', async () => {
        const { provider, calls } = makeScriptedProvider(async function* ({ signal }, call) {
            if (call === 1) {
                yield { kind: 'content', text: 'waiting' };
                await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
                return;
            }
            yield* reply('Reply');
        });
        const ctrl = new ChatController({ provider, store: makeMemoryStore(), autoTitle: false });
        const run = ctrl.send('one');
        await vi.waitFor(() => expect(calls).toHaveLength(1));
        await ctrl.send('two', [{ url: 'data:image/png;base64,AAAA' }]);
        await ctrl.send('three');
        ctrl.stop();
        await run;
        expect(ctrl.followups.map(f => f.text)).toEqual(['two', 'three']);

        ctrl.setComposerDraft('draft');
        ctrl.setComposerPictures([{ url: 'data:image/png;base64,BBBB' }]);
        ctrl.editFollowup(ctrl.followups[0].id);
        expect(ctrl.composerDraft).toBe('two\n\ndraft');
        expect(ctrl.composerPictures.map(pic => pic.url)).toEqual([
            'data:image/png;base64,AAAA', 'data:image/png;base64,BBBB',
        ]);
        expect(ctrl.followups.map(f => f.text)).toEqual(['three']);

        ctrl.setFollowupSoon(ctrl.followups[0].id, true);
        await vi.waitFor(() => expect(summarizeTurns(ctrl.turns).at(-1)).toBe('A:Reply'));
        expect(summarizeTurns(ctrl.turns).slice(-2)).toEqual(['three', 'A:Reply']);
        expect(ctrl.followups).toEqual([]);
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
        const ctrl = new ChatController({
            provider, store: makeMemoryStore(), autoTitle: false, followupMode: 'now',
            plugins: [makeToolPlugin('noop', async () => ({ ok: true, text: 'ok' }))],
        });
        const run = ctrl.send('go');
        await vi.waitFor(() => expect(ctrl.turns.at(-1)?.content).toBe('Partial'));
        await ctrl.send('steer');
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
        const ctrl = new ChatController({ provider, store: makeMemoryStore(), autoTitle: false });
        const run = ctrl.send('one', undefined, { effort: 'low' });
        await vi.waitFor(() => expect(calls).toHaveLength(1));
        await ctrl.send('two', undefined, { effort: 'high', temperature: 0.8 });
        gate.open();
        await run;
        expect(calls[1]).toMatchObject({ effort: 'high', temperature: 0.8 });
        expect(ctrl.turns[2]).toMatchObject({ content: 'two', effort: 'high' });
    });

    it('ignores Interrupt for a follow-up that is no longer queued', async () => {
        const { provider, calls } = makeScriptedProvider(async function* ({ signal }) {
            yield { kind: 'content', text: 'waiting' };
            await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
        });
        const ctrl = new ChatController({ provider, store: makeMemoryStore(), autoTitle: false });
        const run = ctrl.send('go');
        await vi.waitFor(() => expect(calls).toHaveLength(1));
        ctrl.interruptWithFollowup('stale');
        expect(calls[0].signal!.aborted).toBe(false);
        ctrl.stop();
        await run;
    });
});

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
    const ctrl = new ChatController({
        provider, store: makeMemoryStore(), autoTitle: false, followupMode: 'soon', followupDelayMs,
    });
    const run = ctrl.send('go');
    await vi.waitFor(() => expect(calls).toHaveLength(1));
    await ctrl.send('steer');
    expect(ctrl.followups[0].soon).toBe(true);
    gate.open();
    await run;
    expect(calls).toHaveLength(2);
    return { ctrl, calls };
}

/** Sends 'go' to a provider that runs `scripts` on its first calls and replies 'Retried' after. */
async function sendAndFail(scripts: Array<() => AsyncGenerator<InferenceEvent>>, plugins: ToolPlugin[] = []) {
    const { provider, calls } = makeScriptedProvider((_request, call) => scripts[call - 1]?.() ?? reply('Retried'));
    const ctrl = new ChatController({ provider, store: makeMemoryStore(), autoTitle: false, plugins });
    await ctrl.send('go');
    return { ctrl, calls };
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

function summarizeTurns(turns: readonly ChatTurn[]): string[] {
    return turns.map(turn => (turn.role === 'user' ? turn.content : `A:${turn.content}`));
}

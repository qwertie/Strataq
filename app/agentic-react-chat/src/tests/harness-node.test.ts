// @vitest-environment node
import type {
    AccountInfo,
    Options,
    SDKControlInitializeResponse,
    SDKMessage,
    SDKUserMessage,
} from '@anthropic-ai/claude-agent-sdk';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import type { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { describe, expect, it, vi } from 'vitest';

import { ArcViewModel, type ArcViewModelOptions } from '../core/ArcViewModel.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import {
    makeClaudeCodeHarness,
    makeCodexHarness,
    makeHarnessHost,
    planHarnessInput,
    toClaudeBilling,
    type ClaudeQuery,
    type CodexTransport,
    type HarnessSocket,
} from '../harness-node/index.js';
import { makeApiHarness } from '../harnesses/api-harness.js';
import { makeRemoteHarnesses } from '../harnesses/remote-harness.js';
import { makeMemoryStore } from '../store/memory-store.js';
import { makeMemorySettingsStorage } from '../store/settings-store.js';
import type {
    AgentHarness,
    AgentRunRequest,
    AgentSessionOptions,
    ChatTurn,
    HarnessBilling,
    InferenceEvent,
    InferenceProvider,
    InferenceRequest,
    ToolDefinition,
    ToolExecutionContext,
    ToolPlugin,
} from '../types.js';

describe('planHarnessInput', () => {
    const user = (id: string, content: string): ChatTurn => ({ id, role: 'user', content, createdAt: 0 });
    const assistant = (id: string, content: string): ChatTurn => ({ id, role: 'assistant', content, createdAt: 0 });

    it('sends just the new messages to a session that has seen the rest', () => {
        expect(planHarnessInput([], [user('u1', 'Hi')])).toEqual({ fresh: true, text: 'Hi', pictures: [] });
        const history = [user('u1', 'Hi'), assistant('a1', 'Hello'), user('u2', 'More'), user('u3', 'Please')];
        expect(planHarnessInput(['u1', 'a1'], history)).toEqual({ fresh: false, text: 'More\n\nPlease', pictures: [] });
    });

    it('catches the session up on turns another harness did, and starts over after a rewind', () => {
        const history = [user('u1', 'Hi'), assistant('a1', 'Hello'), user('u2', 'Next'), assistant('a2', 'Sure'),
            user('u3', 'Go')];
        const caughtUp = planHarnessInput(['u1', 'a1'], history);
        expect(caughtUp.fresh).toBe(false);
        const transcript = '<earlier-conversation>\nUser: Next\n\nAssistant: Sure\n</earlier-conversation>';
        expect(caughtUp.text).toContain(transcript);
        expect(caughtUp.text).toMatch(/new message:\n\nGo$/);

        const rewound = planHarnessInput(['u1', 'a1', 'u9'], history);
        expect(rewound.fresh).toBe(true);
        expect(rewound.text).toContain('User: Hi\n\nAssistant: Hello');
    });
});

describe('remote harnesses', () => {
    it('runs a harness on a host while the chat\'s tools run in the browser', async () => {
        const { provider, calls } = makeScriptedProvider(async function* (_request, call) {
            if (call === 1) {
                yield { kind: 'tool_call', id: 'c1', name: 'probe', arguments: { x: 1 } };
                yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
                return;
            }
            yield { kind: 'content', text: 'Done' };
            yield { kind: 'done', metrics: {}, finish: 'stop' };
        });
        provider.listModels = async () => [{ id: 'm1', isDefault: true }];
        const toolTurnIds: string[] = [];
        const probe: ToolPlugin = {
            id: 'probe',
            tools: [{
                name: 'probe', description: 'Probes', parameters: { type: 'object' },
                execute: async (args, ctx) => {
                    toolTurnIds.push(ctx.turnId);
                    return { ok: true, text: `probed ${JSON.stringify(args)}` };
                },
            }],
        };
        const thread = await startRemoteChat(provider, [probe]);
        expect(thread.vm.models.models).toEqual([{ id: 'm1', isDefault: true, harnessId: 'remote' }]);

        await thread.send('go');
        expect(thread.turns[1]).toMatchObject({
            content: 'Done',
            toolCalls: [{ id: 'c1', running: false, result: { ok: true, text: 'probed {"x":1}' } }],
        });
        expect(toolTurnIds).toEqual([thread.turns[1].id]);
        expect(calls[1].model).toBe('m1');
    });

    it('tells how a harness on a host is billed', async () => {
        const { provider } = makeScriptedProvider(async function* () {});
        const thread = await startRemoteChat(provider, [], { kind: 'unmetered', label: 'llama.cpp' });
        await vi.waitFor(() => expect(thread.vm.models.getBilling('remote'))
            .toEqual({ kind: 'unmetered', label: 'llama.cpp' }));
    });

    it('Bug_2026_12_billingRefresh keeps a fresh reply when an older lookup finishes later', async () => {
        let finishInitial!: (billing: HarnessBilling) => void;
        const initial = new Promise<HarnessBilling>(resolve => { finishInitial = resolve; });
        const { provider } = makeScriptedProvider(async function* () {});
        const harness: AgentHarness = {
            ...makeApiHarness(provider),
            getBilling: async fresh => fresh ? { kind: 'subscription' } : initial,
        };
        const [client, server] = makeSocketPair();
        makeHarnessHost([harness]).serve(server);
        const harnesses = makeRemoteHarnesses({
            connect: async () => client, harnesses: [{ id: harness.id }],
        });
        const thread = await startChat({ harnesses, store: makeMemoryStore() });
        await thread.vm.models.refreshBilling();
        expect(thread.vm.models.getBilling(harness.id)).toEqual({ kind: 'subscription' });
        finishInitial({ kind: 'signedOut' });
        await initial;
        await new Promise(resolve => setTimeout(resolve, 0));
        expect(thread.vm.models.getBilling(harness.id)).toEqual({ kind: 'subscription' });
    });

    it('passes Stop and its reason to the host', async () => {
        const reasons: unknown[] = [];
        const { provider } = makeScriptedProvider(async function* ({ signal }) {
            yield { kind: 'content', text: 'Working' };
            await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
            reasons.push(signal!.reason);
            throw new Error('aborted');
        });
        const thread = await startRemoteChat(provider);
        const run = thread.send('go');
        await vi.waitFor(() => expect(thread.turns.at(-1)?.content).toBe('Working'));
        thread.stop();
        await run;
        expect(reasons).toEqual([new Error('the user stopped the agent')]);
        expect(thread.turns[1].error).toBeUndefined();
    });
});

describe('remote sessions between runs', () => {
    it('carries subagents\' events and the agent\'s own turns, and keeps them for the next browser', async () => {
        const session: { options?: AgentSessionOptions } = {};
        const harness: AgentHarness = {
            id: 'remote',
            openSession: options => {
                session.options = options;
                return {
                    async *run() {
                        yield { kind: 'tool_start', id: 'a1', name: 'Agent', arguments: {} };
                        yield { kind: 'agent_start', agentId: 'b1', parentToolCallId: 'a1', name: 'Bg',
                            background: true };
                        yield { kind: 'tool_end', id: 'a1', result: { ok: true, text: 'Launched' } };
                    },
                };
            },
        };
        const host = makeHarnessHost([harness]);
        const store = makeMemoryStore();
        const connectBrowser = async () => {
            const [client, server] = makeSocketPair();
            host.serve(server);
            const harnesses = makeRemoteHarnesses({ connect: async () => client, harnesses: [{ id: 'remote' }] });
            return { client, thread: await startChat({ harnesses, store, autoTitle: false }) };
        };
        const wakeWith = (notice: string) => session.options!.onWake!({
            notice,
            async *run(_context, ids) {
                yield { kind: 'content', text: `Woke with ${ids.length} turns` };
            },
        });

        const first = await connectBrowser();
        await first.thread.send('go');
        session.options!.onEvent!({ kind: 'agent_end', status: 'done', agentId: 'b1' });
        wakeWith('Bg done');
        await vi.waitFor(() => expect(summarizeTurns(first.thread.turns)).toEqual([
            'go', 'A:', 'Bg done', 'A:Woke with 2 turns',
        ]));
        await vi.waitFor(() => expect(first.thread.turns[1].toolCalls![0].agent?.status).toBe('done'));

        // A turn while no browser is connected waits for the conversation's next run
        first.client.close();
        wakeWith('Done while away');
        const second = await connectBrowser();
        await second.thread.send('back');
        await vi.waitFor(() => expect(summarizeTurns(second.thread.turns).slice(4)).toEqual([
            'back', 'A:', 'Done while away', 'A:Woke with 2 turns',
        ]));
    });
});

describe('remote harness robustness', () => {
    const probeTool = (execute: ToolDefinition['execute']): ToolPlugin => ({
        id: 'probe', tools: [{ name: 'probe', description: 'Probes', parameters: { type: 'object' }, execute }],
    });
    /** A provider that calls `probe` once per user message, then replies with its result. */
    const probingProvider = () => makeScriptedProvider(async function* (request) {
        const last = request.messages.at(-1)!;
        if (last.role === 'user') {
            yield { kind: 'tool_call', id: `c${request.messages.length}`, name: 'probe', arguments: {} };
            yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
        } else {
            yield { kind: 'content', text: last.content };
            yield { kind: 'done', metrics: {}, finish: 'stop' };
        }
    });

    it('Bug_2026_12_sessionToolRouting runs the tools of every run of a reused session', async () => {
        let count = 0;
        const thread = await startRemoteChat(probingProvider().provider, [probeTool(async () => {
            count += 1;
            return { ok: true, text: `probe ${count}` };
        })]);
        await thread.send('one');
        await thread.send('two');
        expect(summarizeTurns(thread.turns)).toEqual(['one', 'A:probe 1', 'two', 'A:probe 2']);
    });

    it('Bug_2026_12_staleHostReply drops a reply meant for a closed connection', async () => {
        const host = makeHarnessHost([makeApiHarness({ ...probingProvider().provider, id: 'remote' })]);
        const sockets: HarnessSocket[] = [];
        const harnesses = makeRemoteHarnesses({
            harnesses: [{ id: 'remote' }],
            connect: async () => {
                const [client, server] = makeSocketPair();
                host.serve(server);
                sockets.push(client);
                return client;
            },
        });
        const gate = makeGate();
        let calls = 0;
        const thread = await startChat({
            harnesses, store: makeMemoryStore(), autoTitle: false,
            plugins: [probeTool(async () => {
                calls += 1;
                if (calls === 1) {
                    await gate.promise;
                }
                return { ok: true, text: `probe ${calls}` };
            })],
        });
        const first = thread.send('one');
        await vi.waitFor(() => expect(calls).toBe(1));
        sockets[0].close();
        await first;
        expect(thread.turns[1].error).toBe('Lost the connection to the harness host.');

        const second = thread.send('two');
        await vi.waitFor(() => expect(calls).toBe(2));
        gate.open();
        await second;
        expect(thread.turns.at(-1)?.content).toBe('probe 2');
    });

    it('Bug_2026_12_overlappingRuns refuses a second run of a conversation that is running', async () => {
        const gate = makeGate();
        const { provider } = makeScriptedProvider(async function* () {
            await gate.promise;
            yield { kind: 'done', metrics: {}, finish: 'stop' };
        });
        const host = makeHarnessHost([makeApiHarness({ ...provider, id: 'remote' })]);
        const openSession = () => makeRemoteHarnesses({
            harnesses: [{ id: 'remote' }],
            connect: async () => {
                const [client, server] = makeSocketPair();
                host.serve(server);
                return client;
            },
        })[0].openSession({ threadId: 'same', systemPrompt: '', tools: [] });
        const first = drain(openSession().run(makeRunRequest()));
        await expect(drain(openSession().run(makeRunRequest())))
            .rejects.toThrow('This conversation is already running on the harness host.');
        gate.open();
        await first;
    });

    it('Bug_2026_12_preAbortedRemoteRun doesn\'t start a run that was stopped first', async () => {
        const connect = vi.fn(async () => makeSocketPair()[0]);
        const [harness] = makeRemoteHarnesses({ harnesses: [{ id: 'remote' }], connect });
        const request = makeRunRequest();
        const abort = new AbortController();
        abort.abort(new Error('the user stopped the agent'));
        await drain(harness.openSession({ threadId: 't', systemPrompt: '', tools: [] })
            .run({ ...request, context: { ...request.context, signal: abort.signal } }));
        expect(connect).not.toHaveBeenCalled();
    });

    it('Bug_2026_12_remoteChildCancel aborts a remote subagent\'s browser tool when it is stopped', async () => {
        const { provider } = makeScriptedProvider(async function* (request, call) {
            if (call === 1) {
                yield { kind: 'tool_call', id: 's1', name: 'spawn_agent', arguments: { task: 'Wait' } };
                yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
            } else if (request.messages.at(-1)?.content === 'Wait') {
                yield { kind: 'tool_call', id: 'w1', name: 'probe', arguments: {} };
                yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
            } else {
                yield { kind: 'content', text: 'Main done' };
                yield { kind: 'done', metrics: {}, finish: 'stop' };
            }
        });
        const seen: { turnId: string; reason?: unknown }[] = [];
        const [client, server] = makeSocketPair();
        makeHarnessHost([makeApiHarness({ ...provider, id: 'remote' }, { subagents: true })]).serve(server);
        const thread = await startChat({
            harnesses: makeRemoteHarnesses({ connect: async () => client, harnesses: [{ id: 'remote' }] }),
            store: makeMemoryStore(), autoTitle: false,
            plugins: [probeTool(async (_args, ctx) => {
                const entry: { turnId: string; reason?: unknown } = { turnId: ctx.turnId };
                seen.push(entry);
                await new Promise(resolve => ctx.signal.addEventListener('abort', resolve, { once: true }));
                entry.reason = ctx.signal.reason;
                return { ok: false, text: 'cancelled' };
            })],
        });
        const run = thread.send('go');
        await vi.waitFor(() => expect(seen).toHaveLength(1));
        thread.stopAgent('s1');
        await run;
        expect(seen).toEqual([{ turnId: 's1', reason: new Error('the user stopped this subagent') }]);
        expect(thread.turns[1]).toMatchObject({ content: 'Main done', toolCalls: [{ agent: { status: 'stopped' } }] });
    });

    it('Bug_2026_12_malformedHostMessage closes the connection instead of throwing', async () => {
        const [client, server] = makeSocketPair();
        const closed = vi.fn();
        server.addEventListener('close', closed);
        makeHarnessHost([]).serve(server);
        client.send('not json');
        client.send(JSON.stringify({ type: 'mystery' }));
        await vi.waitFor(() => expect(closed).toHaveBeenCalled());
    });
});

describe('makeClaudeCodeHarness', () => {
    it('streams Claude Code\'s turn, serves the chat\'s tools and asks permission in a question', async () => {
        const fake = makeFakeClaude(async function* (userMessage, options) {
            expect(userMessage.message.content).toEqual([{ type: 'text', text: 'List files' }]);
            yield sdk({ type: 'stream_event', parent_tool_use_id: null, event: {
                type: 'content_block_start', index: 0, content_block: { type: 'thinking', thinking: '' } } });
            yield sdk({ type: 'stream_event', parent_tool_use_id: null, event: {
                type: 'content_block_delta', index: 0, delta: { type: 'thinking_delta', thinking: 'Hmm' } } });
            yield sdk({ type: 'stream_event', parent_tool_use_id: null, event: {
                type: 'content_block_stop', index: 0 } });
            yield sdk({ type: 'assistant', parent_tool_use_id: null, message: {
                content: [{ type: 'tool_use', id: 't1', name: 'mcp__arc__probe', input: { x: 1 } }],
                usage: { input_tokens: 10, output_tokens: 5, cache_read_input_tokens: 100 } } });
            const toolResult = await callMcpTool(options, 'probe', { x: 1 });
            const permission = await options.canUseTool!('Bash', { command: 'ls' }, {
                signal: new AbortController().signal, toolUseID: 't2', requestId: 'r2', title: 'Claude wants to run ls',
            });
            yield sdk({ type: 'user', parent_tool_use_id: null, message: { role: 'user', content: [
                { type: 'tool_result', tool_use_id: 't1', content: toolResult } ] } });
            yield sdk({ type: 'stream_event', parent_tool_use_id: 't9', event: {
                type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'subagent text' } } });
            yield sdk({ type: 'stream_event', parent_tool_use_id: null, event: {
                type: 'content_block_delta', index: 1,
                delta: { type: 'text_delta', text: `Allowed: ${permission?.behavior}` } } });
            yield sdk({ type: 'result', subtype: 'success', errors: [], usage: { output_tokens: 25 } });
        });
        const probe: ToolPlugin = {
            id: 'probe',
            tools: [{
                name: 'probe',
                description: 'Probes',
                parameters: { type: 'object', properties: { x: { type: 'number' } } },
                execute: async args => ({ ok: true, text: `probed ${args.x}` }),
            }],
        };
        const thread = await startChat({
            harnesses: [makeClaudeCodeHarness({ query: fake.query, cwd: '/repo' })],
            store: makeMemoryStore(), autoTitle: false, plugins: [probe],
        });
        const run = thread.send('List files');
        await vi.waitFor(() => expect(thread.turns.at(-1)?.questions).toHaveLength(1));
        const question = thread.turns.at(-1)!.questions![0];
        expect(question).toMatchObject({ source: 'harness', question: 'Claude wants to run ls', status: 'pending' });
        await thread.answerQuestion(question.id, '', ['Allow']);
        await run;

        expect(fake.sessions[0]).toMatchObject({ cwd: '/repo', permissionMode: 'default' });
        expect(thread.turns[1]).toMatchObject({
            reasoning: 'Hmm',
            content: 'Allowed: allow',
            toolCalls: [{ id: 't1', name: 'probe', running: false, result: { ok: true, text: 'probed 1' } }],
            metrics: { promptTokens: 110, outputTokens: 25, contextTokens: 115 },
        });
    });

    it('Bug_2026_12_claudeRestart reseeds a new process with the history, and replaces a failed one', async () => {
        let fail = true;
        const fake = makeFakeClaude(async function* () {
            if (fail) {
                fail = false;
                throw new Error('Claude Code crashed');
            }
            yield sdk({ type: 'result', subtype: 'success', errors: [] });
        });
        const thread = await startChat({
            harnesses: [makeClaudeCodeHarness({ query: fake.query, cwd: '/a' })], store: makeMemoryStore(),
            autoTitle: false,
        });
        await thread.send('one');
        expect(thread.turns[1].error).toBe('Claude Code crashed');
        await thread.send('two');
        expect(fake.sessions.map(options => options.cwd)).toEqual(['/a', '/a']);
        const text = (fake.received.at(-1)!.message.content as { text: string }[])[0].text;
        expect(text).toMatch(/User: one\n\nAssistant: [\s\S]*new message:\n\ntwo$/);
    });

    it('keeps its session when the folder changes, letting it work there and telling the agent', async () => {
        const fake = makeFakeClaude(async function* () {
            yield sdk({ type: 'result', subtype: 'success', errors: [] });
        });
        const thread = await startChat({
            harnesses: [makeClaudeCodeHarness({
                query: fake.query, cwd: '/a',
                sdkOptions: { settings: { permissions: { allow: ['Read'], additionalDirectories: ['/x'] } } },
            })],
            store: makeMemoryStore(), autoTitle: false,
        });
        await thread.send('one');
        thread.setWorkingFolder('/b');
        await thread.send('two');
        await thread.send('three');
        expect(fake.sessions).toHaveLength(1);
        expect(fake.applyFlagSettings.mock.calls).toEqual([
            [{ permissions: { allow: ['Read'], additionalDirectories: ['/x', '/b'] } }],
        ]);
        expect(fake.received.map(message => message.message.content)).toEqual([
            [{ type: 'text', text: 'one' }],
            [{ type: 'text', text: 'Please start working in this folder instead: /b\n\ntwo' }],
            [{ type: 'text', text: 'three' }],
        ]);
    });

    it('keeps its session for the next message and changes model in place', async () => {
        const fake = makeFakeClaude(async function* () {
            yield sdk({ type: 'result', subtype: 'success', errors: [] });
        });
        const thread = await startChat({
            harnesses: [makeClaudeCodeHarness({ query: fake.query })], store: makeMemoryStore(), autoTitle: false,
        });
        await thread.send('one');
        thread.setModel('haiku', 'claude-code');
        await thread.send('two');
        expect(fake.sessions).toHaveLength(1);
        expect(fake.setModel).toHaveBeenCalledWith('haiku');
        expect(fake.received.map(message => message.message.content)).toEqual([
            [{ type: 'text', text: 'one' }], [{ type: 'text', text: 'two' }],
        ]);
    });
});

describe('Claude Code billing', () => {
    it('Bug_2026_12_billingProbe uses the configured folder and shares the model probe', async () => {
        const fake = makeFakeClaude(async function* () {}, { subscriptionType: 'max' });
        const harness = makeClaudeCodeHarness({ query: fake.query, cwd: '/repo' });
        const [, billing] = await Promise.all([harness.listModels!(), harness.getBilling!()]);
        expect(billing).toMatchObject({ kind: 'subscription', label: 'Claude Max' });
        expect(fake.options).toHaveLength(1);
        expect(fake.options[0].cwd).toBe('/repo');
    });

    it('tells a subscription from an API key, a cloud and signing out', () => {
        expect(toClaudeBilling({ subscriptionType: 'max', tokenSource: 'claude.ai', email: 'me@example.com' }))
            .toEqual({ kind: 'subscription', label: 'Claude Max', account: 'me@example.com' });
        expect(toClaudeBilling({ subscriptionType: 'claude_max_subscription' }).label).toBe('Claude Max');
        expect(toClaudeBilling({ apiKeySource: 'ANTHROPIC_API_KEY', subscriptionType: 'max' }))
            .toMatchObject({ kind: 'metered', label: 'API key (ANTHROPIC_API_KEY)' });
        expect(toClaudeBilling({ apiProvider: 'bedrock' })).toEqual({ kind: 'metered', label: 'Amazon Bedrock' });
        expect(toClaudeBilling({ tokenSource: 'none', apiKeySource: 'none' }).kind).toBe('signedOut');
        expect(toClaudeBilling({}).kind).toBe('unknown');
    });

    it('with requireSubscription, hides API keys and refuses to bill one', async () => {
        vi.stubEnv('ANTHROPIC_API_KEY', 'sk-test');
        try {
            const fake = makeFakeClaude(async function* () {
                yield sdk({ type: 'result', subtype: 'success', errors: [], usage: {} });
            }, { apiKeySource: 'apiKeyHelper' });
            const harness = makeClaudeCodeHarness({ query: fake.query, requireSubscription: true });
            const thread = await startChat({ harnesses: [harness], store: makeMemoryStore(), autoTitle: false });
            await thread.send('Hi');
            expect(thread.turns[1].error).toMatch(/billed through API key \(apiKeyHelper\).*claude auth login/);
            expect(fake.received).toEqual([]);
            expect(fake.options.every(options => options.env && !('ANTHROPIC_API_KEY' in options.env))).toBe(true);
            expect(await harness.getBilling!()).toMatchObject({ kind: 'metered' });
        } finally {
            vi.unstubAllEnvs();
        }
    });
});

describe('Claude Code subagents', () => {
    it('puts a Task subagent\'s messages in its own conversation and stops it through stopTask', async () => {
        let release!: () => void;
        const gate = new Promise<void>(resolve => {
            release = resolve;
        });
        const fake = makeFakeClaude(async function* () {
            yield sdk({ type: 'assistant', parent_tool_use_id: null, message: {
                content: [{ type: 'tool_use', id: 'task1', name: 'Agent', input: { description: 'Search' } }],
                usage: { input_tokens: 1, output_tokens: 1 } } });
            yield sdk({ type: 'system', subtype: 'task_started', task_id: 'tk1', tool_use_id: 'task1',
                description: 'Search', subagent_type: 'Explore' });
            yield sdk({ type: 'stream_event', parent_tool_use_id: 'task1', event: {
                type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'sub text' } } });
            yield sdk({ type: 'assistant', parent_tool_use_id: 'task1', message: {
                content: [{ type: 'tool_use', id: 'g1', name: 'Grep', input: { pattern: 'x' } }],
                usage: { input_tokens: 5, output_tokens: 3, cache_read_input_tokens: 700 } } });
            yield sdk({ type: 'user', parent_tool_use_id: 'task1', message: { role: 'user', content: [
                { type: 'tool_result', tool_use_id: 'g1', content: 'found' } ] } });
            await gate;
            yield sdk({ type: 'system', subtype: 'task_notification', task_id: 'tk1', tool_use_id: 'task1',
                status: 'stopped' });
            yield sdk({ type: 'user', parent_tool_use_id: null, message: { role: 'user', content: [
                { type: 'tool_result', tool_use_id: 'task1', content: 'Stopped' } ] } });
            yield sdk({ type: 'result', subtype: 'success', errors: [], usage: { output_tokens: 1 } });
        });
        const thread = await startChat({
            harnesses: [makeClaudeCodeHarness({ query: fake.query })], store: makeMemoryStore(), autoTitle: false,
        });
        const run = thread.send('Search');
        await vi.waitFor(() => expect(thread.runningSubagents).toBe(1));
        thread.stopAgent('tk1');
        expect(fake.stopTask).toHaveBeenCalledWith('tk1');
        release();
        await run;

        expect(thread.turns[1].toolCalls).toMatchObject([{
            id: 'task1', result: { text: 'Stopped' }, agent: { id: 'tk1', name: 'Search', status: 'stopped' },
        }]);
        const { threadId } = thread.turns[1].toolCalls![0].agent!;
        expect(thread.subagents[0].contextTokens).toBe(708);
        expect(await loadTurns(thread.vm, threadId)).toMatchObject([{ role: 'assistant', content: 'sub text',
            toolCalls: [{ id: 'g1', name: 'Grep', result: { text: 'found' } }] }]);
    });
});

describe('Claude Code background subagents', () => {
    it('Bug_2026_12_idleClaudeExit fails promptly after an idle process exits and then starts over', async () => {
        const fake = makeFakeClaude(async function* () {
            yield sdk({ type: 'result', subtype: 'success', errors: [] });
        });
        const exited = vi.fn();
        const thread = await startChat({
            harnesses: [makeClaudeCodeHarness({
                query: params => {
                    const query = fake.query(params);
                    return {
                        ...query,
                        async *[Symbol.asyncIterator]() {
                            for await (const message of query) {
                                yield message;
                                if (message.type === 'result') {
                                    exited();
                                    return;
                                }
                            }
                        },
                    };
                },
            })],
            store: makeMemoryStore(), autoTitle: false,
        });
        await thread.send('first');
        await vi.waitFor(() => expect(exited).toHaveBeenCalledOnce());
        const next = thread.send('second');
        await vi.waitFor(() => expect(thread.isBusy).toBe(false));
        await next;
        expect(thread.turns.at(-1)?.error).toBe('Claude Code stopped unexpectedly.');
        await thread.send('third');
        expect(fake.sessions).toHaveLength(2);
        expect(thread.turns.at(-1)?.error).toBeUndefined();
    });

    it('Bug_2026_12_claudeLateReply shows a reply made between runs, not as the reply to the next message', async () => {
        let call = 0;
        const fake = makeFakeClaude(async function* () {
            call += 1;
            if (call > 1) {
                yield sdk({ type: 'stream_event', parent_tool_use_id: null, event: {
                    type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'Reply to next' } } });
                yield sdk({ type: 'result', subtype: 'success', errors: [] });
                return;
            }
            yield sdk({ type: 'assistant', parent_tool_use_id: null, message: {
                content: [{ type: 'tool_use', id: 'a1', name: 'Agent', input: { prompt: 'Color?' } }] } });
            yield sdk({ type: 'system', subtype: 'task_started', task_id: 'k1', tool_use_id: 'a1',
                description: 'Ask color', is_backgrounded: true });
            yield sdk({ type: 'user', parent_tool_use_id: null, message: { role: 'user', content: [
                { type: 'tool_result', tool_use_id: 'a1', content: 'Async agent launched' } ] } });
            yield sdk({ type: 'stream_event', parent_tool_use_id: null, event: {
                type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'launched' } } });
            yield sdk({ type: 'result', subtype: 'success', errors: [] });
            // What Claude Code does on its own once the background subagent finishes (subagents' text
            // isn't streamed)
            yield sdk({ type: 'assistant', parent_tool_use_id: 'a1', message: {
                content: [{ type: 'thinking', thinking: 'Hmm' }, { type: 'text', text: 'Blue' }],
                usage: { input_tokens: 1, output_tokens: 1 } } });
            yield sdk({ type: 'system', subtype: 'task_notification', task_id: 'k1', tool_use_id: 'a1',
                status: 'completed', summary: 'Blue it is' });
            yield sdk({ type: 'stream_event', parent_tool_use_id: null, event: {
                type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'It said blue.' } } });
            yield sdk({ type: 'result', subtype: 'success', errors: [] });
        });
        const thread = await startChat({
            harnesses: [makeClaudeCodeHarness({ query: fake.query })], store: makeMemoryStore(), autoTitle: false,
        });
        await thread.send('Start it');
        await vi.waitFor(() => expect(thread.turns).toHaveLength(4));
        await vi.waitFor(() => expect(thread.isBusy).toBe(false));
        await thread.send('next');

        expect(summarizeTurns(thread.turns)).toEqual([
            'Start it', 'A:launched', 'Background agent "Ask color" completed: Blue it is', 'A:It said blue.',
            'next', 'A:Reply to next',
        ]);
        expect(thread.turns[2].sender).toBe('harness');
        // The session saw the turns of the wake, so it continues rather than starting over
        expect(fake.sessions).toHaveLength(1);
        expect(fake.received.at(-1)!.message.content).toEqual([{ type: 'text', text: 'next' }]);
        const agent = thread.turns[1].toolCalls![0].agent!;
        expect(agent).toMatchObject({ id: 'k1', status: 'done', background: true });
        const subagentTurns = await loadTurns(thread.vm, agent.threadId);
        expect(summarizeTurns(subagentTurns)).toEqual(['Color?', 'A:Blue']);
        expect(subagentTurns[1].reasoning).toBe('Hmm');
    });

    it('adds a SendMessage resume to the subagent\'s conversation', async () => {
        const fake = makeFakeClaude(async function* (message) {
            const text = (message.message.content as { text: string }[])[0].text;
            const id = text === 'first' ? 'a1' : 'm1';
            const input = text === 'first' ? { prompt: 'Hello' } : { to: 'k1', message: 'Again' };
            yield sdk({ type: 'assistant', parent_tool_use_id: null, message: {
                content: [{ type: 'tool_use', id, name: text === 'first' ? 'Agent' : 'SendMessage', input }] } });
            yield sdk({ type: 'system', subtype: 'task_started', task_id: 'k1', tool_use_id: id,
                description: 'Helper', task_type: 'local_agent' });
            yield sdk({ type: 'assistant', parent_tool_use_id: id, message: {
                content: [{ type: 'tool_use', id: `${id}-g`, name: 'Grep', input: {} }],
                usage: { input_tokens: 1, output_tokens: 1 } } });
            yield sdk({ type: 'user', parent_tool_use_id: null, message: { role: 'user', content: [
                { type: 'tool_result', tool_use_id: id, content: 'ok' } ] } });
            yield sdk({ type: 'result', subtype: 'success', errors: [] });
        });
        const thread = await startChat({
            harnesses: [makeClaudeCodeHarness({ query: fake.query })], store: makeMemoryStore(), autoTitle: false,
        });
        await thread.send('first');
        await thread.send('second');
        const [first, second] = [thread.turns[1], thread.turns[3]].map(turn => turn.toolCalls![0].agent!);
        expect(second).toMatchObject({ id: 'k1', threadId: first.threadId, status: 'done' });
        expect(await loadTurns(thread.vm, first.threadId)).toMatchObject([
            { content: 'Hello' }, { toolCalls: [{ id: 'a1-g' }] }, { content: 'Again' }, { toolCalls: [{ id: 'm1-g' }] },
        ]);
    });

    it('Bug_2026_12_claudeSetterFailure replaces a query whose model change failed', async () => {
        const fake = makeFakeClaude(async function* () {
            yield sdk({ type: 'result', subtype: 'success', errors: [] });
        });
        fake.setModel.mockRejectedValueOnce(new Error('No such model'));
        const thread = await startChat({
            harnesses: [makeClaudeCodeHarness({ query: fake.query })], store: makeMemoryStore(), autoTitle: false,
        });
        await thread.send('one');
        thread.setModel('nonsense', 'claude-code');
        await thread.send('two');
        expect(thread.turns[3].error).toBe('No such model');
        thread.setModel('haiku', 'claude-code');
        await thread.send('three');
        expect(fake.sessions.map(options => options.model)).toEqual([undefined, 'haiku']);
    });
});

describe('makeCodexHarness', () => {
    it('Bug_2026_12_codexMissing reports that Codex failed to start', async () => {
        await expect(makeCodexHarness({ command: 'no-such-codex-command' }).listModels!())
            .rejects.toThrow(/Codex failed to start/);
    });

    it('runs a Codex turn with its own and the chat\'s tools, asking approval in a question', async () => {
        const codex = makeFakeCodex();
        const probe: ToolPlugin = {
            id: 'probe',
            tools: [{
                name: 'probe', description: 'Probes', parameters: { type: 'object' },
                execute: async () => ({ ok: true, text: 'probed' }),
            }],
        };
        const thread = await startChat({
            harnesses: [makeCodexHarness({ connect: () => codex.transport, cwd: '/repo' })],
            store: makeMemoryStore(), autoTitle: false, plugins: [probe],
        });
        expect(thread.vm.models.models).toEqual([
            { id: 'gpt-luna', name: 'Luna', isDefault: true, efforts: ['low', 'high'], harnessId: 'codex' },
        ]);
        codex.onTurn = async () => {
            codex.notify('item/agentMessage/delta', { delta: 'Running.' });
            codex.notify('item/started', { item: { type: 'commandExecution', id: 'i1', command: 'ls', cwd: '/repo' } });
            const approval = await codex.ask('item/commandExecution/requestApproval', { itemId: 'i1', command: 'ls' });
            codex.notify('item/completed', { item: {
                type: 'commandExecution', id: 'i1', status: 'completed', aggregatedOutput: 'a.ts', exitCode: 0 } });
            const toolReply = await codex.ask('item/tool/call', { callId: 'c', tool: 'probe', arguments: {} });
            codex.notify('item/agentMessage/delta', { delta: JSON.stringify([approval, toolReply]) });
            codex.notify('thread/tokenUsage/updated', { tokenUsage: { last: { inputTokens: 20, outputTokens: 7 } } });
            codex.notify('turn/completed', { turn: { id: 'turn1', status: 'completed' } });
        };
        const run = thread.send('List');
        await vi.waitFor(() => expect(thread.turns.at(-1)?.questions).toHaveLength(1));
        const question = thread.turns.at(-1)!.questions![0];
        expect(question).toMatchObject({ source: 'harness', detail: 'ls' });
        await thread.answerQuestion(question.id, '', ['Allow for this session']);
        await run;

        expect(codex.requests.find(request => request.method === 'thread/start')?.params).toMatchObject({
            cwd: '/repo', dynamicTools: [{ type: 'function', name: 'probe' }],
        });
        expect(thread.turns[1]).toMatchObject({
            content: 'Running.\n\n[{"decision":"acceptForSession"},'
                + '{"success":true,"contentItems":[{"type":"inputText","text":"probed"}]}]',
            toolCalls: [{ id: 'i1', name: 'shell', arguments: { command: 'ls', cwd: '/repo' },
                result: { ok: true, text: 'a.ts\n(exit code 0)' } }],
            metrics: { promptTokens: 20, outputTokens: 7 },
        });
    });

    it('keeps its thread when the folder changes, and moves the next turn there', async () => {
        const codex = makeFakeCodex();
        codex.onTurn = async () => {
            codex.notify('turn/completed', { turn: { id: 'turn1', status: 'completed' } });
        };
        const thread = await startChat({
            harnesses: [makeCodexHarness({ connect: () => codex.transport, cwd: '/repo' })],
            store: makeMemoryStore(), autoTitle: false,
        });
        await thread.send('one');
        thread.setWorkingFolder('/other');
        await thread.send('two');

        expect(codex.requests.filter(request => request.method === 'thread/start')).toHaveLength(1);
        expect(codex.requests.filter(request => request.method === 'turn/start').map(request => request.params))
            .toMatchObject([
                { cwd: '/repo', input: [{ text: 'one' }] },
                { cwd: '/other', input: [{ text: 'Please start working in this folder instead: /other\n\ntwo' }] },
            ]);
    });
});

describe('Codex billing', () => {
    it('Bug_2026_12_subscriptionGuard checks billing again before continuing a thread', async () => {
        const codex = makeFakeCodex();
        codex.onTurn = async () => {
            codex.notify('turn/completed', { turn: { id: 'turn1', status: 'completed' } });
        };
        const thread = await startChat({
            harnesses: [makeCodexHarness({ connect: () => codex.transport, requireSubscription: true })],
            store: makeMemoryStore(), autoTitle: false,
        });
        await thread.send('Hi');
        codex.account = { account: { type: 'apiKey' }, requiresOpenaiAuth: true };
        await thread.send('Continue');
        expect(thread.turns.at(-1)?.error).toMatch(/Codex would be billed through OpenAI API key/);
        expect(codex.requests.filter(request => request.method === 'turn/start')).toHaveLength(1);
    });

    it('tells a ChatGPT plan from an API key and signing out', async () => {
        const codex = makeFakeCodex();
        const harness = makeCodexHarness({ connect: () => codex.transport });
        expect(await harness.getBilling!())
            .toEqual({ kind: 'subscription', label: 'ChatGPT Plus', account: 'me@example.com' });
        codex.account = { account: { type: 'apiKey' }, requiresOpenaiAuth: true };
        expect(await harness.getBilling!()).toEqual({ kind: 'metered', label: 'OpenAI API key' });
        codex.account = { account: null, requiresOpenaiAuth: true };
        expect(await harness.getBilling!()).toEqual({ kind: 'signedOut' });
    });

    it('with requireSubscription, refuses to start a thread billed to an API key', async () => {
        const codex = makeFakeCodex();
        codex.account = { account: { type: 'apiKey' }, requiresOpenaiAuth: true };
        const thread = await startChat({
            harnesses: [makeCodexHarness({ connect: () => codex.transport, requireSubscription: true })],
            store: makeMemoryStore(), autoTitle: false,
        });
        await thread.send('Hi');
        expect(thread.turns[1].error).toMatch(/Codex would be billed through OpenAI API key.*codex login/);
        expect(codex.requests.some(request => request.method === 'thread/start')).toBe(false);
    });
});

describe('Codex subagents', () => {
    it.each(['close', 'replace'] as const)('Bug_2026_12_codexSubagentClose cleans up on %s', async action => {
        const codex = makeFakeCodex();
        const onEvent = vi.fn();
        const session = makeCodexHarness({ connect: () => codex.transport, cwd: '/repo' }).openSession({
            threadId: 't', systemPrompt: '', tools: [], onEvent,
        });
        codex.onTurn = async () => {
            codex.notify('item/started', { item: spawnItem('started', 'call1') });
            codex.notify('item/completed', { item: spawnItem('started', 'call1') });
            codex.notify('turn/started', { threadId: 'child1', turn: { id: 'ct1', status: 'inProgress' } });
            codex.notify('turn/completed', { turn: { id: 'turn1', status: 'completed' } });
        };
        await drain(session.run(makeRunRequest()));
        if (action === 'close') {
            await session.close?.();
        } else {
            codex.onTurn = async () => {
                codex.notify('turn/completed', { turn: { id: 'turn1', status: 'completed' } });
            };
            // Its history doesn't continue the thread's
            await drain(session.run(makeRunRequest()));
        }

        expect(codex.requests.find(request => request.method === 'turn/interrupt')).toMatchObject({
            method: 'turn/interrupt', params: { threadId: 'child1', turnId: 'ct1' } });
        expect(onEvent).toHaveBeenCalledWith({ kind: 'agent_end', agentId: 'child1', status: 'stopped' });
        onEvent.mockClear();
        codex.notify('item/agentMessage/delta', { threadId: 'child1', delta: 'PONG' });
        codex.notify('turn/completed', { threadId: 'child1', turn: { id: 'ct1', status: 'completed' } });
        await Promise.resolve();
        expect(onEvent).not.toHaveBeenCalled();
    });

    it('Bug_2026_12_codexSubagentCompletion keeps child events ordered when the parent ends', async () => {
        const codex = makeFakeCodex();
        const thread = await startCodexChat(codex);
        codex.onTurn = async () => {
            codex.notify('item/started', { item: spawnItem('started', 'call1') });
            codex.notify('item/completed', { item: spawnItem('started', 'call1') });
            codex.notify('turn/started', { threadId: 'child1', turn: { id: 'ct1', status: 'inProgress' } });
            codex.notify('turn/completed', { turn: { id: 'turn1', status: 'completed' } });
            codex.notify('item/agentMessage/delta', { threadId: 'child1', delta: 'PONG' });
            codex.notify('turn/completed', { threadId: 'child1', turn: { id: 'ct1', status: 'completed' } });
        };
        await thread.send('Start it');

        const agent = thread.turns[1].toolCalls![0].agent!;
        expect(agent.status).toBe('done');
        expect(summarizeTurns(await loadTurns(thread.vm, agent.threadId))).toEqual(['A:PONG']);
    });

    it('puts a spawned subagent\'s thread in its own conversation and asks its approvals in the chat', async () => {
        const codex = makeFakeCodex();
        const thread = await startCodexChat(codex);
        codex.onTurn = async () => {
            codex.notify('item/started', { item: spawnItem('started', 'call1') });
            codex.notify('item/completed', { item: spawnItem('started', 'call1') });
            codex.notify('turn/started', { threadId: 'child1', turn: { id: 'ct1', status: 'inProgress' } });
            codex.notify('item/started', { item: { type: 'collabAgentToolCall', id: 'w1', tool: 'wait',
                status: 'inProgress', receiverThreadIds: [], agentsStates: {} } });
            codex.notify('item/started', { threadId: 'child1', item: {
                type: 'commandExecution', id: 'c1', command: 'ls', cwd: '/repo' } });
            const approval = await codex.ask('item/commandExecution/requestApproval', {
                threadId: 'child1', itemId: 'c1', command: 'ls' });
            codex.notify('item/completed', { threadId: 'child1', item: {
                type: 'commandExecution', id: 'c1', status: 'completed', aggregatedOutput: 'a.ts', exitCode: 0 } });
            codex.notify('item/agentMessage/delta', { threadId: 'child1', delta: JSON.stringify(approval) });
            codex.notify('thread/tokenUsage/updated', { threadId: 'child1',
                tokenUsage: { last: { inputTokens: 5, outputTokens: 1 } } });
            codex.notify('turn/completed', { threadId: 'child1', turn: { id: 'ct1', status: 'completed' } });
            codex.notify('item/completed', { item: { type: 'collabAgentToolCall', id: 'w1', tool: 'wait',
                status: 'completed', receiverThreadIds: ['child1'],
                agentsStates: { child1: { status: 'completed', message: 'PONG' } } } });
            codex.notify('item/agentMessage/delta', { delta: 'It said PONG.' });
            codex.notify('turn/completed', { turn: { id: 'turn1', status: 'completed' } });
        };
        const run = thread.send('Spawn');
        await vi.waitFor(() => expect(thread.turns.at(-1)?.questions).toHaveLength(1));
        await thread.answerQuestion(thread.turns.at(-1)!.questions![0].id, '', ['Allow']);
        await run;

        expect(thread.turns[1]).toMatchObject({
            content: 'It said PONG.',
            toolCalls: [
                { id: 'call1', name: 'spawn_agent', arguments: { agent: '/root/pong', model: 'gpt-luna' },
                    result: { ok: true }, agent: { id: 'child1', name: 'pong', status: 'done', background: true } },
                { id: 'w1', name: 'wait', result: { ok: true, text: 'child1: completed: PONG' } },
            ],
        });
        const { threadId } = thread.turns[1].toolCalls![0].agent!;
        expect(thread.vm.catalog.getMeta(threadId)?.contextTokens).toBe(6);
        expect(await loadTurns(thread.vm, threadId)).toMatchObject([{
            role: 'assistant', content: '{"decision":"accept"}',
            toolCalls: [{ id: 'c1', name: 'shell', result: { text: 'a.ts\n(exit code 0)' } }],
        }]);
    });

    it('records a subagent that works between runs, adds follow-ups to it and stops it', async () => {
        const codex = makeFakeCodex();
        const thread = await startCodexChat(codex);
        codex.onTurn = async () => {
            codex.notify('item/started', { item: spawnItem('started', 'call1') });
            codex.notify('item/completed', { item: spawnItem('started', 'call1') });
            codex.notify('turn/started', { threadId: 'child1', turn: { id: 'ct1', status: 'inProgress' } });
            codex.notify('turn/completed', { turn: { id: 'turn1', status: 'completed' } });
        };
        await thread.send('Start it');
        await vi.waitFor(() => expect(thread.isBusy).toBe(false));
        codex.notify('item/agentMessage/delta', { threadId: 'child1', delta: 'PONG' });
        codex.notify('turn/completed', { threadId: 'child1', turn: { id: 'ct1', status: 'completed' } });
        const agent = () => thread.turns[1].toolCalls![0].agent!;
        await vi.waitFor(() => expect(agent().status).toBe('done'));

        codex.onTurn = async () => {
            codex.notify('item/started', { item: spawnItem('interacted', 'call2') });
            codex.notify('item/completed', { item: spawnItem('interacted', 'call2') });
            codex.notify('turn/started', { threadId: 'child1', turn: { id: 'ct2', status: 'inProgress' } });
            codex.notify('item/agentMessage/delta', { threadId: 'child1', delta: 'PING' });
            codex.notify('turn/completed', { turn: { id: 'turn1', status: 'completed' } });
        };
        await thread.send('Again');
        const resumed = thread.turns[3].toolCalls![0];
        expect(resumed).toMatchObject({ id: 'call2', name: 'send_input',
            agent: { id: 'child1', threadId: agent().threadId, status: 'running' } });
        thread.stopAgent('child1');
        expect(codex.requests.at(-1)).toMatchObject({
            method: 'turn/interrupt', params: { threadId: 'child1', turnId: 'ct2' } });
        codex.notify('turn/completed', { threadId: 'child1', turn: { id: 'ct2', status: 'interrupted' } });
        await vi.waitFor(() => expect(thread.turns[3].toolCalls![0].agent!.status).toBe('stopped'));
        expect(summarizeTurns(await loadTurns(thread.vm, agent().threadId))).toEqual(['A:PONG', 'A:PING']);
    });

    function startCodexChat(codex: ReturnType<typeof makeFakeCodex>): Promise<ThreadViewModel> {
        return startChat({
            harnesses: [makeCodexHarness({ connect: () => codex.transport, cwd: '/repo' })],
            store: makeMemoryStore(), autoTitle: false,
        });
    }

    function spawnItem(kind: 'started' | 'interacted', id: string) {
        return { type: 'subAgentActivity', id, kind, agentThreadId: 'child1', agentPath: '/root/pong',
            model: kind === 'started' ? 'gpt-luna' : null };
    }
});

function makeRunRequest(): AgentRunRequest {
    const context: ToolExecutionContext = {
        threadId: 't', turnId: 'a1', signal: new AbortController().signal,
        askUser: async () => { throw new Error('unused'); },
        openPane() {}, emitHtmlLink: () => { throw new Error('unused'); },
        emitInlineHtml: () => { throw new Error('unused'); },
    };
    return { history: [{ id: 'u1', role: 'user', content: 'Hi', createdAt: 0 }], context };
}

async function drain(events: AsyncIterable<unknown>): Promise<void> {
    for await (const _event of events) {
        // Ignore
    }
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

/** Makes a view model with settings in memory, initializes it, and returns its selected (new)
 *  conversation. */
async function startChat(options: ArcViewModelOptions): Promise<ThreadViewModel> {
    const vm = new ArcViewModel({ settingsStorage: makeMemorySettingsStorage(), ...options });
    await vm.init();
    return vm.active!;
}

function startRemoteChat(
    provider: InferenceProvider,
    plugins: ToolPlugin[] = [],
    billing?: HarnessBilling,
): Promise<ThreadViewModel> {
    const [client, server] = makeSocketPair();
    makeHarnessHost([makeApiHarness({ ...provider, id: 'remote' }, { billing })]).serve(server);
    const harnesses = makeRemoteHarnesses({ connect: async () => client, harnesses: [{ id: 'remote' }] });
    return startChat({ harnesses, store: makeMemoryStore(), autoTitle: false, plugins });
}

/** Loads the turns of conversation `threadId`, e.g. a subagent's. */
async function loadTurns(vm: ArcViewModel, threadId: string): Promise<readonly ChatTurn[]> {
    const thread = vm.getThread(threadId);
    await thread.load();
    return thread.turns;
}

/** Two connected in-memory sockets. */
function makeSocketPair(): [HarnessSocket, HarnessSocket] {
    const a = new FakeSocket();
    const b = new FakeSocket();
    a.peer = b;
    b.peer = a;
    return [a, b];
}

class FakeSocket implements HarnessSocket {
    peer: FakeSocket | undefined;
    private readonly listeners: { message: ((event: { data: unknown }) => void)[]; close: (() => void)[] } = {
        message: [],
        close: [],
    };

    send(data: string): void {
        queueMicrotask(() => this.peer?.listeners.message.forEach(listener => listener({ data })));
    }

    close(): void {
        for (const end of [this, this.peer]) {
            end?.listeners.close.forEach(listener => listener());
        }
    }

    addEventListener(type: 'message', listener: (event: { data: unknown }) => void): void;
    addEventListener(type: 'close', listener: () => void): void;
    addEventListener(type: 'message' | 'close', listener: (event: { data: unknown }) => void): void {
        if (type === 'message') {
            this.listeners.message.push(listener);
        } else {
            this.listeners.close.push(() => listener({ data: undefined }));
        }
    }
}

function makeScriptedProvider(
    script: (request: InferenceRequest, call: number) => AsyncGenerator<InferenceEvent>,
): { provider: InferenceProvider; calls: InferenceRequest[] } {
    const calls: InferenceRequest[] = [];
    const provider: InferenceProvider = {
        id: 'scripted',
        streamChat(request) {
            calls.push(request);
            return script(request, calls.length);
        },
    };
    return { provider, calls };
}

/** A stand-in for the Agent SDK's `query` that answers each user message with `turn`. */
function makeFakeClaude(
    turn: (message: SDKUserMessage, options: Options) => AsyncGenerator<SDKMessage>,
    account?: AccountInfo,
) {
    const options: Options[] = [];
    const received: SDKUserMessage[] = [];
    const setModel = vi.fn(async () => {});
    const applyFlagSettings = vi.fn(async (_settings: object) => {});
    const stopTask = vi.fn(async () => {});
    /** The options of the queries that ran turns, unlike the probes for models and billing. */
    const sessions: Options[] = [];
    return {
        options,
        sessions,
        received,
        setModel,
        applyFlagSettings,
        stopTask,
        query(params: { prompt: AsyncIterable<SDKUserMessage>; options?: Options }): ClaudeQuery {
            options.push(params.options ?? {});
            return {
                async *[Symbol.asyncIterator]() {
                    sessions.push(params.options ?? {});
                    for await (const message of params.prompt) {
                        received.push(message);
                        yield* turn(message, params.options ?? {});
                    }
                },
                interrupt: async () => undefined,
                setModel,
                applyFlagSettings,
                initializationResult: async () => {
                    if (!account) {
                        throw new Error('not used');
                    }
                    const reply: Partial<SDKControlInitializeResponse> = { models: [], account };
                    return reply as SDKControlInitializeResponse;
                },
                stopTask,
                close: () => {},
            };
        },
    };
}

async function callMcpTool(options: Options, name: string, args: Record<string, unknown>): Promise<string> {
    const config = options.mcpServers?.arc;
    const server = config && 'instance' in config ? config.instance as McpServer : undefined;
    const [clientEnd, serverEnd] = InMemoryTransport.createLinkedPair();
    await server!.connect(serverEnd);
    const client = new Client({ name: 'test', version: '1' });
    await client.connect(clientEnd);
    const { tools } = await client.listTools();
    expect(tools.map(tool => tool.name)).toEqual([name]);
    const result = await client.callTool({ name, arguments: args });
    await client.close();
    return (result.content as { text: string }[])[0].text;
}

function sdk(message: object): SDKMessage {
    return message as SDKMessage;
}

/** A stand-in for `codex app-server`. Set `onTurn` to script each turn. */
function makeFakeCodex() {
    let lineListener: (line: string) => void = () => {};
    let nextId = 1000;
    const replies = new Map<number, (result: unknown) => void>();
    const requests: { method: string; params: Record<string, unknown> }[] = [];
    const fake = {
        requests,
        onTurn: async () => {},
        /** The reply to `account/read`. */
        account: {
            account: { type: 'chatgpt', email: 'me@example.com', planType: 'plus' } as object | null,
            requiresOpenaiAuth: true,
        },
        transport: {
            send(line: string) {
                const message = JSON.parse(line);
                if (message.method) {
                    requests.push(message);
                    if (message.id !== undefined) {
                        queueMicrotask(() => respond(message.id, message.method));
                    }
                } else {
                    replies.get(message.id)?.(message.result);
                }
            },
            onLine(listener: (line: string) => void) {
                lineListener = listener;
            },
            onClose() {},
            close() {},
        } satisfies CodexTransport,
        notify(method: string, params: Record<string, unknown>) {
            emit({ method, params: { threadId: 'thread1', turnId: 'turn1', ...params } });
        },
        ask(method: string, params: Record<string, unknown>): Promise<unknown> {
            const id = nextId++;
            emit({ id, method, params: { threadId: 'thread1', turnId: 'turn1', ...params } });
            return new Promise(resolve => replies.set(id, resolve));
        },
    };
    return fake;

    function respond(id: number, method: string): void {
        const results: Record<string, unknown> = {
            'initialize': {},
            'model/list': { data: [{
                model: 'gpt-luna', displayName: 'Luna', hidden: false, isDefault: true,
                supportedReasoningEfforts: [{ reasoningEffort: 'low' }, { reasoningEffort: 'high' }],
            }] },
            'account/read': fake.account,
            'thread/start': { thread: { id: 'thread1' } },
            'turn/start': { turn: { id: 'turn1' } },
        };
        emit({ id, result: results[method] ?? {} });
        if (method === 'turn/start') {
            void fake.onTurn();
        }
    }

    function emit(message: object): void {
        queueMicrotask(() => lineListener(JSON.stringify(message)));
    }
}

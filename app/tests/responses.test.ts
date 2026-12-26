import { createServer, type Server } from 'node:http';
import { type AddressInfo } from 'node:net';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';

import { type ResponsesRequest } from '../src/base/dialects.ts';
import { type Conversation, encodeReasoning, fromResponses } from '../src/chat/messages.ts';
import { ApiMonitor } from '../src/server/api-monitor.ts';
import { type ChatHost } from '../src/server/chat-api.ts';
import { sendHttpError } from '../src/server/http.ts';
import { type ChatEvent, type LoadedModel } from '../src/server/model.ts';
import { handleResponses } from '../src/server/responses.ts';

describe('fromResponses', () => {
    it("turns Codex's items into the template's messages", () => {
        const { conversation } = fromResponses({
            instructions: 'Be brief.',
            input: [
                { type: 'message', role: 'developer', content: [{ type: 'input_text', text: 'Sandbox: on.' }] },
                { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'List files.' }] },
                { type: 'reasoning', encrypted_content: encodeReasoning('I should run ls.') },
                { type: 'function_call', name: 'shell', arguments: '{"cmd":"ls"}', call_id: 'a' },
                { type: 'function_call', namespace: 'mcp', name: 'search', arguments: '{"q":"x"}', call_id: 'b' },
                // results in the order they finished, not the order of the calls
                { type: 'function_call_output', call_id: 'b', output: 'found' },
                { type: 'function_call_output', call_id: 'a', output: 'a.txt' },
                { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'a.txt' }] },
            ],
        }, 'qwen');
        expect(conversation.messages).toEqual([
            { role: 'system', content: 'Be brief.\n\nSandbox: on.' },
            { role: 'user', content: 'List files.' },
            { role: 'assistant', content: '', reasoning_content: 'I should run ls.', tool_calls: [
                { function: { name: 'shell', arguments: { cmd: 'ls' } } },
                { function: { name: 'mcp.search', arguments: { q: 'x' } } }] },
            { role: 'tool', tool_name: 'shell', content: 'a.txt' },
            { role: 'tool', tool_name: 'mcp.search', content: 'found' },
            { role: 'assistant', content: 'a.txt' },
        ]);
    });

    it('lists functions, custom tools and namespaces, and leaves out hosted tools', () => {
        const { conversation, toolNames } = fromResponses({
            input: 'Hi',
            tools: [
                { type: 'function', name: 'shell', parameters: { type: 'object' } },
                { type: 'custom', name: 'apply_patch', description: 'Edit files.',
                    format: { type: 'grammar', syntax: 'lark', definition: 'start: "x"' } },
                { type: 'namespace', name: 'mcp', description: 'An MCP server.', tools: [{ name: 'search' }] },
                { type: 'web_search' },
            ],
            reasoning: { effort: 'low' },
        }, 'qwen');
        expect(conversation.tools?.map(t => t.name)).toEqual(['shell', 'apply_patch', 'mcp.search']);
        expect(conversation.tools?.[1].description).toContain('lark grammar');
        expect(conversation.tools?.[2].description).toBe('An MCP server.');
        expect(toolNames.get('mcp.search')).toEqual({ namespace: 'mcp', name: 'search', kind: 'function' });
        expect(toolNames.get('apply_patch')?.kind).toBe('custom');
        expect(conversation.kwargs).toEqual({ reasoning_effort: 'low' });
    });

    it('refuses what needs stored responses', () => {
        expect(() => fromResponses({ input: 'Hi', previous_response_id: 'resp_1' }, 'qwen'))
            .toThrow(/whole conversation/);
        expect(() => fromResponses({ input: 'Hi', prompt: { id: 'pmpt_1' } }, 'qwen')).toThrow(/whole conversation/);
    });

    it('refuses missing input and damaged reasoning instead of inserting invented text', () => {
        expect(() => fromResponses({}, 'qwen')).toThrow(/input is required/);
        for (const value of [{}, { text: 42 }, null]) {
            const encrypted_content = 'strata.r1:' + Buffer.from(JSON.stringify(value)).toString('base64');
            expect(() => fromResponses({ input: [{ type: 'reasoning', encrypted_content }] }, 'qwen'))
                .toThrow(/damaged/);
        }
    });
});

describe('POST /v1/responses', () => {
    let server: Server, url = '', events: ChatEvent[] = [];
    let failure: { after: number; error: Error } | undefined;
    const conversations: Conversation[] = [];
    const host: ChatHost = {
        monitor: new ApiMonitor(),
        requireModel: () => ({
            family: 'qwen', modelName: 'm',
            async *chat(conversation: Conversation) {
                conversations.push(conversation);
                for (let i = 0; i <= events.length; i++) {
                    if (failure?.after === i)
                        throw failure.error;
                    if (i < events.length)
                        yield events[i];
                }
            },
        }) as Pick<LoadedModel, 'family' | 'modelName' | 'chat'> as LoadedModel,
    };
    beforeAll(async () => {
        server = createServer((req, res) => void handleResponses(host, req, res).catch(e => sendHttpError(res, e)));
        await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
        url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1/responses`;
    });
    afterAll(() => server.close());
    const post = (body: ResponsesRequest) =>
        fetch(url, { method: 'POST', body: JSON.stringify(body), headers: { 'Content-Type': 'application/json' } });
    const done = (finish: 'stop' | 'length' | 'tool_calls'): ChatEvent => ({ kind: 'done', finish, promptTokens: 10,
        stats: { promptTokens: 10, produced: 5, reused: 4, promptMs: 1, decodeMs: 1,
            finish: finish === 'length' ? 'length' : 'stop' } });

    it('streams reasoning, text and a tool call as typed events', async () => {
        events = [{ kind: 'reasoning', text: 'Hmm' }, { kind: 'content', text: 'Running.' },
            { kind: 'tool_call', call: { id: 'call_1', name: 'mcp.search', arguments: { q: 'x' } } },
            done('tool_calls')];
        const res = await post({ input: 'Hi', stream: true, include: ['reasoning.encrypted_content'],
            tools: [{ type: 'namespace', name: 'mcp', tools: [{ name: 'search' }] }] });
        const sent = (await res.text()).split('\n').filter(l => l.startsWith('data: '))
            .map(l => JSON.parse(l.slice(6)) as { type: string; sequence_number: number; [k: string]: unknown });
        expect(sent.map(e => e.type)).toEqual(['response.created', 'response.in_progress',
            'response.output_item.added', 'response.reasoning_text.delta', 'response.reasoning_text.done',
            'response.output_item.done',
            'response.output_item.added', 'response.content_part.added', 'response.output_text.delta',
            'response.output_text.done', 'response.content_part.done', 'response.output_item.done',
            'response.output_item.added', 'response.function_call_arguments.delta',
            'response.function_call_arguments.done', 'response.output_item.done', 'response.completed']);
        expect(sent.map(e => e.sequence_number)).toEqual(sent.map((_, i) => i));
        expect(sent.find(e => e.type === 'response.output_item.added'
            && (e.item as { type: string }).type === 'function_call')?.item).toMatchObject({ arguments: '' });
        expect(sent.find(e => e.type === 'response.output_item.added'
            && (e.item as { type: string }).type === 'message')?.item).toMatchObject({ content: [] });
        const final = sent.at(-1)!.response as { output: Record<string, unknown>[]; usage: object };
        expect(final.output.map(o => o.type)).toEqual(['reasoning', 'message', 'function_call']);
        expect(final.output[0].encrypted_content).toBe(encodeReasoning('Hmm'));
        expect(final.output[2]).toMatchObject({ name: 'search', namespace: 'mcp', call_id: 'call_1',
            arguments: '{"q":"x"}', status: 'completed' });
        expect(final.usage).toMatchObject({ input_tokens: 10, output_tokens: 5,
            input_tokens_details: { cached_tokens: 4 } });
    });

    it('answers without streaming with the final response, incomplete when out of tokens', async () => {
        events = [{ kind: 'content', text: 'Par' }, { kind: 'content', text: 'is' }, done('length')];
        const response = await (await post({ input: 'Capital of France?', max_output_tokens: 2 })).json();
        expect(response).toMatchObject({ object: 'response', status: 'incomplete',
            incomplete_details: { reason: 'max_output_tokens' },
            output: [{ type: 'message', status: 'incomplete', content: [{ type: 'output_text', text: 'Paris' }] }] });
        expect(conversations.at(-1)?.messages).toEqual([{ role: 'user', content: 'Capital of France?' }]);
    });

    it('streams custom tool input once and preserves it in the final response', async () => {
        events = [{ kind: 'tool_call', call: { id: 'call_patch', name: 'apply_patch',
            arguments: { input: '*** patch ***' } } }, done('tool_calls')];
        const res = await post({ input: 'Edit', stream: true, tools: [{ type: 'custom', name: 'apply_patch' }] });
        const sent = (await res.text()).split('\n').filter(l => l.startsWith('data: '))
            .map(l => JSON.parse(l.slice(6)) as { type: string; item?: object; delta?: string; response?: object });
        expect(sent.find(e => e.type === 'response.output_item.added')?.item).toMatchObject({ input: '' });
        expect(sent.find(e => e.type === 'response.custom_tool_call_input.delta')?.delta).toBe('*** patch ***');
        expect(sent.at(-1)?.response).toMatchObject({ status: 'completed',
            output: [{ type: 'custom_tool_call', input: '*** patch ***', status: 'completed' }] });
    });

    it('refuses invalid limits and unsupported structured output before generation', async () => {
        const before = conversations.length;
        for (const body of [{}, { input: 'Hi', max_output_tokens: -2 }, { input: 'Hi', max_output_tokens: 1.5 },
            { input: 'Hi', text: { format: { type: 'json_schema', schema: {} } } }]) {
            const res = await post(body);
            expect(res.status).toBe(400);
            expect(res.headers.get('content-type')).toContain('application/json');
            await res.text();
        }
        expect(conversations.length).toBe(before);
    });

    it('reports errors as HTTP errors before streaming and response.failed after streaming starts', async () => {
        try {
            failure = { after: 0, error: new RangeError('Prompt too long') };
            const before = await post({ input: 'Hi', stream: true });
            expect(before.status).toBe(400);
            expect(await before.json()).toMatchObject({ error: { message: 'Prompt too long' } });

            events = [{ kind: 'content', text: 'Partial' }];
            failure = { after: 1, error: new RangeError('Generation failed') };
            const after = await post({ input: 'Hi', stream: true });
            expect(after.status).toBe(200);
            const sent = (await after.text()).split('\n').filter(l => l.startsWith('data: '))
                .map(l => JSON.parse(l.slice(6)) as { type: string; response?: object });
            expect(sent.at(-1)).toMatchObject({ type: 'response.failed', response: { status: 'failed',
                error: { message: 'Generation failed' }, output: [{ status: 'incomplete' }] } });

            const whole = await post({ input: 'Hi' });
            expect(whole.status).toBe(400);
            expect(await whole.json()).toMatchObject({ error: { message: 'Generation failed' } });
        } finally {
            failure = undefined;
        }
    });
});

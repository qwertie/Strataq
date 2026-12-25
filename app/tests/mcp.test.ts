import { EventEmitter } from 'node:events';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { request } from 'node:http';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';

import { type ToolActivity } from '../src/base/mcp-types.ts';
import { TYPESCRIPT_NODE_FLAGS } from '../src/base/node-flags.ts';
import { readEventData } from '../src/base/server-events.ts';
import { type Conversation } from '../src/chat/messages.ts';
import { type OutputEvent } from '../src/chat/output-parser.ts';
import { McpHub, parseMcpConfig } from '../src/mcp/hub.ts';
import { AppServer } from '../src/server/app.ts';
import { LoadedModel, type ChatEvent } from '../src/server/model.ts';
import { chatWithTools } from '../src/server/tool-loop.ts';
import { getFolders } from '../src/server/user-folders.ts';
import { FAKE_TOOLS, PNG_BASE64, startHttpServer } from './fixtures/mcp-fake-server.ts';

/** Node's arguments that run the fake MCP server program. */
const FAKE = [...TYPESCRIPT_NODE_FLAGS, path.join(import.meta.dirname, 'fixtures', 'mcp-fake-server.ts')];

describe('McpHub with a program as the server', () => {
    let folder: string, hub: McpHub;
    /** Gets what the fake servers logged: their arguments, calls and cancellations. */
    const readLog = async () => (await readFile(path.join(folder, 'log.jsonl'), 'utf8')).trim().split('\n')
        .map(line => JSON.parse(line));
    beforeAll(async () => {
        folder = await mkdtemp(path.join(tmpdir(), 'strataq-mcp-'));
        const env = { FAKE_MCP_LOG: path.join(folder, 'log.jsonl') };
        const servers: Record<string, object> = {
            fake: { command: process.execPath, args: FAKE, env },
            broken: { command: process.execPath, args: [...FAKE, '--crash-at-start'], env },
            off: { command: 'nothing', disabled: true },
        };
        if (process.platform === 'win32') {
            // npx and uvx are batch files on Windows, which only cmd.exe runs
            const batch = path.join(folder, 'fake server.cmd');
            await writeFile(batch, `@"${process.execPath}" ${FAKE.map(arg => `"${arg}"`).join(' ')} %*\r\n`);
            servers.batch = { command: batch, args: ['two words & more', 'quote " and 100%'], env };
        }
        await writeFile(path.join(folder, 'mcp.json'), JSON.stringify({ mcpServers: servers,
            settings: { timeout_s: 1, max_result_chars: 1000 } }));
        hub = new McpHub(path.join(folder, 'mcp.json'));
        await hub.reload();
        await hub.getTools(['fake', 'broken', 'batch']);
    });
    afterAll(async () => {
        await hub.close();
        await rm(folder, { recursive: true, force: true });
    });

    it('lists every page of tools, named by their server', async () => {
        const tools = await hub.getTools(['fake']);
        expect(tools.map(t => t.name)).toEqual(FAKE_TOOLS.map(t => `fake__${t}`));
        expect(tools.find(t => t.name === 'fake__add')?.parameters.properties).toHaveProperty('a');
    });

    it('leaves out a server that does not start, saying why', () => {
        const servers = hub.getOverview().servers;
        expect(servers.map(s => s.name)).not.toContain('off');
        const broken = servers.find(s => s.name === 'broken')!;
        expect(broken.state).toBe('failed');
        expect(broken.error).toContain('missing configuration');
        expect(broken.tools).toEqual([]);
    });

    it.runIf(process.platform === 'win32')('starts a batch file with its arguments intact', async () => {
        expect(await hub.call('batch__echo', { text: 'via cmd' })).toMatchObject({ ok: true, text: 'via cmd' });
        expect(await readLog()).toContainEqual({ argv: ['two words & more', 'quote " and 100%'] });
    });

    it('calls tools', async () => {
        expect(await hub.call('fake__echo', { text: 'héllo' })).toMatchObject({ ok: true, text: 'héllo', chars: 5,
            truncated: false });
        expect((await hub.call('fake__add', { a: 2, b: 3 })).text).toBe('5');
    });

    it('turns failures into results that start with "error:"', async () => {
        expect(await hub.call('fake__fail', {})).toMatchObject({ ok: false, text: 'error: it failed on purpose' });
        expect(await hub.call('fake__nothing', {})).toMatchObject({ ok: false,
            text: 'error: there is no tool called "fake__nothing"' });
        const late = await hub.call('fake__sleep', { seconds: 3 });
        expect(late).toMatchObject({ ok: false, text: 'error: tools/call timed out after 1 s' });
        await vi.waitFor(async () => expect((await readLog()).some(e => 'cancelled' in e)).toBe(true));
    });

    it('cuts long results for the model', async () => {
        const r = await hub.call('fake__big', { n: 5000 });
        expect(r).toMatchObject({ ok: true, chars: 5000, truncated: true });
        expect(r.text).toBe(`${'y'.repeat(1000)}\n\n[... truncated: the tool returned 5,000 characters; only the `
            + 'first 1,000 are shown]');
    });

    it('passes pictures on as data: URLs', async () => {
        const r = await hub.call('fake__picture', {});
        expect(r.pictures).toEqual([`data:image/png;base64,${PNG_BASE64}`]);
        expect(r.text).toBe('a dot\n[picture (image/png, 68 B)]');
    });

    it('starts a server that stopped again on its next call', async () => {
        const r = await hub.call('fake__die', {});
        expect(r.ok).toBe(false);
        expect(r.text).toMatch(/the server stopped \(exit code 3\): dying on purpose/);
        expect(hub.getOverview().servers.find(s => s.name === 'fake')?.state).toBe('stopped');
        expect(await hub.call('fake__echo', { text: 'back' })).toMatchObject({ ok: true, text: 'back' });
        expect(hub.getOverview().servers.find(s => s.name === 'fake')?.state).toBe('ready');
    });

    it('stops a call when the chat stops', async () => {
        const stop = new AbortController();
        setTimeout(() => stop.abort(), 100);
        await expect(hub.call('fake__sleep', { seconds: 3 }, stop.signal)).rejects.toThrow(/aborted/);
    });
});

describe('McpHub with a server at an address', () => {
    let folder: string, hub: McpHub, server: Awaited<ReturnType<typeof startHttpServer>>;
    beforeAll(async () => {
        folder = await mkdtemp(path.join(tmpdir(), 'strataq-mcp-'));
        server = await startHttpServer();
        await writeFile(path.join(folder, 'mcp.json'), JSON.stringify({ mcpServers: {
            web: { url: server.url }, gone: { url: 'http://127.0.0.1:9/mcp' } } }));
        hub = new McpHub(path.join(folder, 'mcp.json'));
        await hub.reload();
        await hub.getTools(['web', 'gone']);
    });
    afterAll(async () => {
        await hub.close();
        await server.close();
        await rm(folder, { recursive: true, force: true });
    });

    it('lists and calls tools, reading answers sent as JSON or as an event stream', async () => {
        expect((await hub.getTools(['web'])).map(t => t.name)).toEqual(FAKE_TOOLS.map(t => `web__${t}`));
        expect(await hub.call('web__echo', { text: 'over http' })).toMatchObject({ ok: true, text: 'over http' });
    });

    it('starts a new session after the server ended the last one', async () => {
        server.endSessions();
        expect((await hub.call('web__echo', { text: 'a' })).text).toMatch(/^error: HTTP 404/);
        expect(await hub.call('web__echo', { text: 'b' })).toMatchObject({ ok: true, text: 'b' });
    });

    it('reports a server it cannot reach', () => {
        const gone = hub.getOverview().servers.find(s => s.name === 'gone')!;
        expect(gone).toMatchObject({ transport: 'http', state: 'failed' });
        expect(gone.error).toContain('could not reach http://127.0.0.1:9/mcp');
    });

    it('returns a tool error when the HTTP response body is interrupted', async () => {
        const response = new Response(new ReadableStream<Uint8Array>({ start(controller) {
            controller.error(new TypeError('response interrupted'));
        } }), { headers: { 'Content-Type': 'text/event-stream' } });
        const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(response);
        try {
            expect(await hub.call('web__echo', { text: 'x' })).toMatchObject({ ok: false,
                text: 'error: response interrupted' });
        } finally {
            fetch.mockRestore();
        }
    });
});

describe('McpHub lifecycle', () => {
    it('keeps offered names bound to their server when a colliding server finishes starting', async () => {
        await withHub(async hub => {
            const log = path.join(path.dirname(hub.file), 'fast.jsonl');
            await hub.save(JSON.stringify({ mcpServers: {
                'a.b': { command: process.execPath, args: [...FAKE, '--slow-start'] },
                a_b: { command: process.execPath, args: FAKE, env: { FAKE_MCP_LOG: log } },
            } }));
            const offered = (await hub.getTools(['a_b'])).find(t => t.name.endsWith('__echo'))!;
            await hub.getTools(['a.b']);
            expect(await hub.call(offered.name, { text: 'selected' })).toMatchObject({ ok: true });
            expect(await readFile(log, 'utf8')).toContain('"call":"echo"');
        });
    });

    it('reports a command that throws during process creation as a failed server', async () => {
        await withHub(async hub => {
            await hub.save(JSON.stringify({ mcpServers: { invalid: { command: '\0' } } }));
            expect(await hub.getTools(['invalid'])).toEqual([]);
            expect(hub.getOverview().servers[0]).toMatchObject({ state: 'failed' });
        });
    });

    it('can close while initialization is waiting for a server', async () => {
        await withHub(async hub => {
            await hub.save(JSON.stringify({ mcpServers: {
                waiting: { command: process.execPath, args: [...FAKE, '--hang-at-start'] } } }));
            await hub.close();
            expect(hub.getOverview().servers).toEqual([]);
        });
    });

    it('serializes overlapping saves and reloads', async () => {
        await withHub(async hub => {
            const config = JSON.stringify({ mcpServers: { last: { command: process.execPath, args: FAKE } } });
            await Promise.all([hub.reload(), hub.save('{}'), hub.save(config)]);
            expect(await readFile(hub.file, 'utf8')).toBe(config);
            expect((await hub.getTools(['last'])).map(t => t.name)).toEqual(FAKE_TOOLS.map(t => `last__${t}`));
            expect(hub.getOverview().servers.map(s => s.name)).toEqual(['last']);
        });
    });

    /** Gives a lifecycle test an isolated configuration and releases its processes even on failure. */
    async function withHub(run: (hub: McpHub) => Promise<void>) {
        const folder = await mkdtemp(path.join(tmpdir(), 'strataq-mcp-'));
        const hub = new McpHub(path.join(folder, 'mcp.json'));
        try {
            await run(hub);
        } finally {
            await hub.close();
            await rm(folder, { recursive: true, force: true });
        }
    }
});

describe('parseMcpConfig', () => {
    it('reads Claude Desktop\'s and VS Code\'s formats', () => {
        expect([...parseMcpConfig('{"mcpServers": {"a": {"command": "npx"}}}').servers.keys()]).toEqual(['a']);
        expect([...parseMcpConfig('﻿{"servers": {"b": {"url": "http://x/mcp"}}}').servers.keys()]).toEqual(['b']);
        expect(parseMcpConfig('').servers.size).toBe(0);
    });

    it.each([
        ['{"mcpServers": []}', 'must look like'],
        ['{"mcpServers": {"a": {}}}', '"a" needs "command"'],
        ['{"mcpServers": {"a": {"command": "x", "args": "y"}}}', '"args" that are not a list'],
        ['{"mcpServers": {"a": {"url": "http://x", "type": "sse"}}}', 'old SSE transport'],
        ['{"settings": {"max_rounds": 1.5}}', 'settings.max_rounds must be a whole number'],
        ['{"settings": {"rounds": 2}}', '"settings" has no "rounds"'],
        ['{"settings": {"toString": 2}}', '"settings" has no "toString"'],
        ['{"settings": {"timeout_s": 1e309}}', 'settings.timeout_s must be a number'],
        ['{', 'not valid JSON'],
    ])('refuses %s', (text, message) => {
        expect(() => parseMcpConfig(text)).toThrow(message);
    });
});

describe('chatWithTools', () => {
    let folder: string, hub: McpHub;
    beforeAll(async () => {
        folder = await mkdtemp(path.join(tmpdir(), 'strataq-mcp-'));
        await writeFile(path.join(folder, 'mcp.json'), JSON.stringify({
            mcpServers: { fake: { command: process.execPath, args: FAKE } }, settings: { max_rounds: 2 } }));
        hub = new McpHub(path.join(folder, 'mcp.json'));
        await hub.reload();
    });
    afterAll(async () => {
        await hub.close();
        await rm(folder, { recursive: true, force: true });
    });

    it('runs the model\'s calls and lets it answer with their results', async () => {
        const model = scriptModel(c => (c.messages.at(-1)?.role === 'tool'
            ? [{ kind: 'content', text: 'It said hi.' }] : [callEvent('fake__echo', { text: 'hi' })]));
        const events = await collect(chatWithTools(model, ask('Echo hi'), {}, hub, ['fake']));
        expect(getActivity(events)).toMatchObject([{ event: 'call', name: 'fake__echo', arguments: { text: 'hi' } },
            { event: 'result', ok: true, text: 'hi' }]);
        expect(events.filter(e => e.kind === 'content')).toEqual([{ kind: 'content', text: 'It said hi.' }]);
        expect(events.at(-1)).toMatchObject({ kind: 'done', finish: 'stop', stats: { produced: 20, decodeMs: 100 } });
        expect(model.seen[0].tools?.map(t => t.name)).toEqual(FAKE_TOOLS.map(t => `fake__${t}`));
        expect(model.seen[1].messages.slice(2)).toEqual([
            { role: 'assistant', content: '',
                tool_calls: [{ function: { name: 'fake__echo', arguments: { text: 'hi' } } }] },
            { role: 'tool', tool_name: 'fake__echo', content: 'hi' }]);
    });

    it('puts a tool\'s pictures before its text', async () => {
        const model = scriptModel(c => (c.messages.at(-1)?.role === 'tool' ? [] : [callEvent('fake__picture', {})]));
        await collect(chatWithTools(model, ask('Draw'), {}, hub, ['fake']));
        expect(model.seen[1].messages.at(-1)?.content).toEqual([
            { type: 'image', source: `data:image/png;base64,${PNG_BASE64}` },
            { type: 'text', text: 'a dot\n[picture (image/png, 68 B)]' }]);
    });

    it('answers with no tools offered after the last round', async () => {
        const model = scriptModel(c => (c.tools ? [callEvent('fake__add', { a: 1, b: 1 })]
            : [{ kind: 'content', text: 'Done.' }]));
        const events = await collect(chatWithTools(model, ask('Add forever'), {}, hub, ['fake']));
        expect(getActivity(events).map(a => a.event)).toEqual(['call', 'result', 'call', 'result', 'limit']);
        expect(model.seen).toHaveLength(3);
        expect(model.seen[2].messages[0]).toMatchObject({ role: 'system', content: 'Be brief.\n\nThe tool-use limit '
            + 'of 2 rounds has been reached. No tools are available for this final reply. Answer the user\'s original '
            + 'request in their language using the results already obtained. Explain any gaps in the available '
            + 'evidence. Do not request or emit further tool calls.' });
        expect(events.at(-1)).toMatchObject({ kind: 'done', finish: 'stop' });
    });

    it('leaves the request\'s own tool calls, and MCP calls beside them, to the client', async () => {
        const model = scriptModel(() => [callEvent('mine', {}), callEvent('fake__echo', { text: 'x' })]);
        const conversation: Conversation = { ...ask('Both'), tools: [{ name: 'mine' }] };
        const events = await collect(chatWithTools(model, conversation, {}, hub, ['fake']));
        expect(getActivity(events)).toEqual([]);
        expect(events.filter(e => e.kind === 'tool_call').map(e => e.call.name)).toEqual(['mine', 'fake__echo']);
        expect(events.at(-1)).toMatchObject({ kind: 'done', finish: 'tool_calls' });
    });

    it('ends with "cancel" when the chat stops during a tool', async () => {
        const stop = new AbortController();
        const model = scriptModel(() => [callEvent('fake__sleep', { seconds: 3 })]);
        setTimeout(() => stop.abort(), 200);
        const events = await collect(chatWithTools(model, ask('Wait'), { signal: stop.signal }, hub, ['fake']));
        expect(getActivity(events).map(a => a.event)).toEqual(['call']);
        expect(events.at(-1)).toMatchObject({ kind: 'done', finish: 'cancel' });
    });
});

describe('POST /api/chat', () => {
    let folder: string, app: AppServer, url: string;
    beforeAll(async () => {
        folder = await mkdtemp(path.join(tmpdir(), 'strataq-mcp-'));
        await writeFile(path.join(folder, 'mcp.json'), JSON.stringify({
            mcpServers: { fake: { command: process.execPath, args: FAKE } } }));
        app = new AppServer({ host: '127.0.0.1', port: 0, folders: getFolders({ userData: folder, appData: folder }),
            webRoot: folder });
        await app.configs.save('m', {});
        const model = scriptModel(c => (!c.tools ? [{ kind: 'content', text: 'No tools.' }]
            : c.messages.at(-1)?.role === 'tool' ? [{ kind: 'content', text: 'Echoed.' }]
            : [callEvent('fake__echo', { text: 'hi' })]));
        const engine = Object.assign(new EventEmitter(), { isRunning: true, maxContext: 8192, info: {}, caps: [] });
        vi.spyOn(LoadedModel, 'load').mockImplementation(async entry => Object.assign(
            Object.create(LoadedModel.prototype), { entry, engine, family: 'qwen38', chat: model.chat }));
        url = await app.listen();
        await app.load('m');
        await vi.waitFor(() => expect(app.mcp.getOverview().servers).toHaveLength(1));
    });
    afterAll(async () => {
        vi.restoreAllMocks();
        await app.mcp.close();
        await rm(folder, { recursive: true, force: true });
    });

    it('runs the tools of the servers the Chat page names, and shows the steps', async () => {
        const chunks = await post('/api/chat', { stream: true, messages: [{ role: 'user', content: 'Echo hi' }],
            mcp_servers: ['fake'] });
        expect(chunks.flatMap(c => c.strataq_tool ?? []).map(a => a.event)).toEqual(['call', 'result']);
        expect(chunks.map(c => c.choices?.[0]?.delta?.content ?? '').join('')).toBe('Echoed.');
        const overview = await (await fetch(`${url}/api/mcp`)).json();
        expect(overview.servers[0]).toMatchObject({ name: 'fake', state: 'ready' });
    });

    it('offers no MCP tools to the public API', async () => {
        const chunks = await post('/v1/chat/completions', { stream: true,
            messages: [{ role: 'user', content: 'Echo hi' }], mcp_servers: ['fake'] });
        expect(chunks.map(c => c.choices?.[0]?.delta?.content ?? '').join('')).toBe('No tools.');
    });

    it('refuses MCP access to requests from this computer that name a foreign host (DNS rebinding)', async () => {
        const status = await new Promise<number | undefined>((resolve, reject) => {
            request(`${url}/api/mcp`, { headers: { Host: 'attacker.example' } }, res => {
                res.resume();
                resolve(res.statusCode);
            }).on('error', reject).end();
        });
        expect(status).toBe(403);
    });

    /** Posts a streamed chat request and gets its chunks. */
    async function post(route: string, body: object) {
        const res = await fetch(url + route, { method: 'POST', body: JSON.stringify(body),
            headers: { 'Content-Type': 'application/json' } });
        const chunks: { strataq_tool?: ToolActivity; choices?: { delta?: { content?: string } }[] }[] = [];
        for await (const data of readEventData(res.body!)) {
            if (data !== '[DONE]')
                chunks.push(JSON.parse(data));
        }
        return chunks;
    }
});

describe('readEventData', () => {
    it('reads events split anywhere, with either line ending, skipping comments', async () => {
        const text = ': keep-alive\n\ndata: {"a":1}\r\n\r\nevent: x\ndata: two\ndata: lines\n\n';
        const body = new ReadableStream<Uint8Array>({ start(c) {
            for (const piece of text.match(/.{1,3}/gs)!)
                c.enqueue(new TextEncoder().encode(piece));
            c.close();
        } });
        expect(await collect(readEventData(body))).toEqual(['{"a":1}', 'two\nlines']);
    });
});

/** Gets a model stand-in that answers each conversation with the events `answer` gives (and an end with fixed
 *  statistics), recording the conversations in `seen`. */
function scriptModel(answer: (c: Conversation) => OutputEvent[]) {
    const seen: Conversation[] = [];
    return {
        seen,
        async *chat(c: Conversation): AsyncGenerator<ChatEvent> {
            seen.push(structuredClone(c));
            const events = answer(c);
            yield* events;
            yield { kind: 'done', promptTokens: 100, finish: events.some(e => e.kind === 'tool_call') ? 'tool_calls'
                : 'stop', stats: { produced: 10, promptTokens: 100, promptMs: 5, decodeMs: 50, finish: 'stop' } };
        },
    };
}

function callEvent(name: string, args: Record<string, unknown>): OutputEvent {
    return { kind: 'tool_call', call: { id: `call_${name}`, name, arguments: args } };
}

/** Gets a conversation of a system prompt and one user message. */
function ask(text: string): Conversation {
    return { messages: [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: text }], kwargs: {} };
}

function getActivity(events: ChatEvent[]): ToolActivity[] {
    return events.flatMap(e => (e.kind === 'tool' ? [e.activity] : []));
}

async function collect<T>(items: AsyncIterable<T>): Promise<T[]> {
    const out: T[] = [];
    for await (const item of items)
        out.push(item);
    return out;
}

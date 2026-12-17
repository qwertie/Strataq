import { execFile } from 'node:child_process';
import { mkdtemp, rm } from 'node:fs/promises';
import { request as httpRequest } from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';

import { makeRemoteHarnesses, makeRemoteStore, type AgentHarness, type ThreadMeta } from 'agentic-react-chat';
import { afterEach, describe, expect, it } from 'vitest';
import { WebSocket } from 'ws';

import { API_PATHS } from '../shared/api.js';
import { makeDemoServer, type DemoServer } from './demo-server.js';

const cleanups: (() => Promise<unknown>)[] = [];
afterEach(async () => {
    await Promise.all(cleanups.splice(0).map(cleanup => cleanup()));
});

describe('demo server', () => {
    it('keeps conversations in its data folder across restarts', async () => {
        const dataDir = await makeTempDir();
        const first = await startServer({ dataDir });
        const meta: ThreadMeta = { id: 't1', title: 'Hello', createdAt: 1, updatedAt: 1, turnCount: 0 };
        await makeRemoteStore({ url: first.url(API_PATHS.threads) }).saveThreadMeta(meta);
        await first.demo.close();

        const second = await startServer({ dataDir });
        const threads = await makeRemoteStore({ url: second.url(API_PATHS.threads) }).listThreads();
        expect(threads.map(thread => thread.title)).toEqual(['Hello']);
    });

    it('saves settings and refuses settings that are not an object', async () => {
        const server = await startServer();
        expect(await server.send('GET', API_PATHS.settings)).toEqual({ status: 200, body: {} });
        await server.send('PUT', API_PATHS.settings, { body: { apiKind: 'openai' } });
        expect(await server.send('GET', API_PATHS.settings)).toEqual({ status: 200, body: { apiKind: 'openai' } });
        expect((await server.send('PUT', API_PATHS.settings, { body: [1] })).status).toBe(400);
    });

    it('refuses API requests from other sites and other host names', async () => {
        const server = await startServer();
        const settings = (headers: Record<string, string>) => server.send('GET', API_PATHS.settings, { headers });
        expect((await settings({ origin: 'https://evil.example' })).status).toBe(403);
        expect((await settings({ host: 'evil.example' })).status).toBe(403);
        expect((await settings({ origin: `http://127.0.0.1:${server.port}` })).status).toBe(200);
    });

    it('Regression_2026_12_2: completes overlapping settings saves', async () => {
        const server = await startServer();
        const replies = await Promise.all(Array.from({ length: 8 }, (_, revision) =>
            server.send('PUT', API_PATHS.settings, { body: { revision } })));
        expect(replies.map(reply => reply.status)).toEqual(Array(8).fill(200));
        expect((await server.send('GET', API_PATHS.settings)).body).toEqual({ revision: expect.any(Number) });
    });

    it('serves a working folder through the remote workspace routes', async () => {
        const server = await startServer();
        const route = (name: string) => `${API_PATHS.workspace}/${name}`;
        const write = await server.send('POST', route('write-files'), {
            body: { files: [{ path: 'notes/a.txt', content: 'alpha\nbeta' }, { path: 'b.md', content: '# Beta' }] },
        });
        expect(write.body).toEqual({ 'notes/a.txt': { ok: true }, 'b.md': { ok: true } });

        const list = await server.send('POST', route('list-files'), { body: { prefix: 'notes/' } });
        expect((list.body as { path: string }[]).map(file => file.path)).toEqual(['notes/a.txt']);
        const read = await server.send('POST', route('read-files'), { body: { paths: ['notes/a.txt', 'nope'] } });
        expect(read.body).toMatchObject({
            'notes/a.txt': { content: 'alpha\nbeta', encoding: 'utf8' },
            nope: { error: expect.any(String) },
        });
        const search = await server.send('POST', route('search'), { body: { query: 'BETA' } });
        expect(search.body).toEqual([
            { path: 'b.md', line: 1, column: 3, preview: '# Beta' },
            { path: 'notes/a.txt', line: 2, column: 1, preview: 'beta' },
        ]);
        const pathSearch = await server.send('POST', route('search'), { body: { query: 'notes/' } });
        expect(pathSearch.body).toEqual([{ path: 'notes/a.txt', line: 1, preview: 'notes/a.txt' }]);
        expect(await server.send('GET', `${route('file')}?path=b.md`)).toEqual({ status: 200, body: '# Beta' });

        await server.send('POST', route('delete-file'), { body: { path: 'b.md' } });
        expect((await server.send('GET', `${route('file')}?path=b.md`)).status).toBe(404);
    });

    it('runs scripts in the working folder', async () => {
        const server = await startServer();
        const folder = await makeTempDir();
        const run = await server.send('POST', `${API_PATHS.workspace}/run-script`, {
            body: { code: 'const n: number = 6 * 7; console.log(n, process.cwd());', language: 'ts',
                workingFolder: folder },
        });
        expect(run.body).toMatchObject({ ok: true, stdout: `42 ${folder}` });
    });

    it('tells the git branch of a working folder, if it has one', async () => {
        const server = await startServer();
        const repo = await makeTempDir();
        await promisify(execFile)('git', ['init', '--initial-branch', 'feature/tips'], { cwd: repo });
        const branch = (workingFolder: string) =>
            server.send('POST', `${API_PATHS.workspace}/branch`, { body: { workingFolder } });
        expect(await branch(repo)).toEqual({ status: 200, body: { branch: 'feature/tips' } });
        expect(await branch(await makeTempDir())).toEqual({ status: 200, body: {} });
    });

    it('hosts its harnesses over a WebSocket, for its own pages only', async () => {
        const server = await startServer({ harnesses: [makeFakeHarness('claude-code')] });
        const wsUrl = server.url(API_PATHS.harnesses).replace(/^http/, 'ws');
        const [harness] = makeRemoteHarnesses({ url: wsUrl, harnesses: [{ id: 'claude-code' }] });
        expect(await harness.listModels?.()).toEqual([{ id: 'fake-model' }]);

        const foreign = new WebSocket(wsUrl, { origin: 'https://evil.example' });
        await expect(new Promise((resolve, reject) => {
            foreign.on('open', resolve);
            foreign.on('error', reject);
        })).rejects.toThrow();
    });
});

interface TestServer {
    demo: DemoServer;
    port: number;
    url(pathname: string): string;
    /** Sends a request with exact headers (which `fetch` won't let us set) and parses JSON replies. */
    send(method: string, pathname: string, options?: { body?: unknown; headers?: Record<string, string> })
        : Promise<{ status: number; body: unknown }>;
}

async function startServer(options: { dataDir?: string; harnesses?: AgentHarness[] } = {}): Promise<TestServer> {
    const demo = makeDemoServer({
        dataDir: options.dataDir ?? await makeTempDir(),
        defaultFolder: await makeTempDir(),
        harnesses: options.harnesses ?? [],
    });
    await new Promise<void>(resolve => demo.server.listen(0, '127.0.0.1', resolve));
    cleanups.push(() => demo.server.listening ? demo.close() : Promise.resolve());
    const port = (demo.server.address() as AddressInfo).port;
    return { demo, port, url: pathname => `http://127.0.0.1:${port}${pathname}`, send };

    function send(method: string, pathname: string, sendOptions: { body?: unknown; headers?: Record<string, string> } = {})
        : Promise<{ status: number; body: unknown }> {
        return new Promise((resolve, reject) => {
            const req = httpRequest({ host: '127.0.0.1', port, method, path: pathname, headers: sendOptions.headers },
                res => {
                    const chunks: Buffer[] = [];
                    res.on('data', chunk => chunks.push(chunk));
                    res.on('end', () => {
                        const text = Buffer.concat(chunks).toString('utf8');
                        const isJson = res.headers['content-type']?.startsWith('application/json');
                        resolve({ status: res.statusCode ?? 0, body: isJson ? JSON.parse(text) : text });
                    });
                });
            req.on('error', reject);
            req.end(sendOptions.body === undefined ? undefined : JSON.stringify(sendOptions.body));
        });
    }
}

async function makeTempDir(): Promise<string> {
    const dir = await mkdtemp(path.join(os.tmpdir(), 'arc-demo-test-'));
    cleanups.push(() => rm(dir, { recursive: true, force: true }));
    return dir;
}

function makeFakeHarness(id: string): AgentHarness {
    return {
        id,
        listModels: async () => [{ id: 'fake-model' }],
        openSession: () => ({ run: async function* () {} }),
    };
}

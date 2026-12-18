import { mkdtemp, readFile, realpath, rm } from 'node:fs/promises';
import { createServer, type IncomingMessage, type Server } from 'node:http';
import { type AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';

import { addAgentRoutes, type AgentMcpHost, isBlockedIp, validateProxyUrl } from './agent-routes.ts';
import { HttpError, Router, sendHttpError } from './http.ts';

let server: Server | undefined;
let tmpDir: string | undefined;

afterEach(async () => {
    if (server) {
        await new Promise<void>(r => server!.close(() => r()));
        server = undefined;
    }
    if (tmpDir) {
        await rm(tmpDir, { recursive: true, force: true });
        tmpDir = undefined;
    }
});

describe('agent-routes', () => {
    it('blocks private, loopback, link-local, ULA, and IPv4-mapped IPv6 URLs in validateProxyUrl', () => {
        const blocked = [
            'http://127.0.0.1:8080/api/status',
            'http://localhost/secret',
            'http://localhost./secret',
            'http://sub.localhost/secret',
            'http://printer.local/admin',
            'http://192.168.1.5/admin',
            'http://10.0.0.1/',
            'http://172.16.0.1/',
            'http://169.254.169.254/latest/meta-data',
            'http://100.64.0.1/',
            'http://0.0.0.0/',
            'http://[::1]:8080/',
            'http://[::]/',
            'http://[::ffff:127.0.0.1]/',
            'http://[::ffff:169.254.169.254]/',
            'http://[fc00::1]/',
            'http://[fd12:3456::1]/',
            'http://[fe80::1]/',
        ];
        for (const url of blocked)
            expect(() => validateProxyUrl(url), url).toThrow(HttpError);

        expect(() => validateProxyUrl('file:///etc/passwd')).toThrow(RangeError);
        expect(validateProxyUrl('https://example.com/page').hostname).toBe('example.com');
        expect(isBlockedIp('8.8.8.8')).toBe(false);
        expect(isBlockedIp('2606:4700:4700::1111')).toBe(false);
        expect(isBlockedIp('::ffff:8.8.8.8')).toBe(false);
        expect(isBlockedIp('::ffff:127.0.0.1')).toBe(true);
    });

    it('rejects App-mode routes with 403 when --grant-agent-access is off', async () => {
        const base = await startTestServer(false);
        const res = await fetch(`${base}/api/agent/run-script`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ code: 'console.log(1)' }),
        });
        expect(res.status).toBe(403);
    });

    it('enforces the local-host guard on agent and MCP routes', async () => {
        const base = await startTestServer(true, (_req, message) => {
            throw new HttpError(403, message);
        });
        const res = await fetch(`${base}/api/mcp/tools`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ servers: ['demo'] }),
        });
        expect(res.status).toBe(403);
    });

    it('matches RemoteWorkspacePlugin wire shapes for files, search, and JS/TS scripts', async () => {
        tmpDir = await mkdtemp(path.join(os.tmpdir(), 'strataq-agent-test-'));
        const base = await startTestServer(true);

        const writeRes = await fetch(`${base}/api/agent/write-files`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                workingFolder: tmpDir,
                files: [
                    { path: 'src/hello.txt', content: 'Hello Strataq\nFindMeSymbol here\n' },
                    { path: 'page.html', content: '<h1>Report</h1>' },
                ],
            }),
        });
        expect(writeRes.status).toBe(200);
        const writeJson = await writeRes.json() as Record<string, { ok: boolean }>;
        expect(writeJson['src/hello.txt'].ok).toBe(true);

        const listRes = await fetch(`${base}/api/agent/list-files`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ workingFolder: tmpDir, prefix: 'src/hel' }),
        });
        const listJson = await listRes.json() as { path: string; size: number }[];
        expect(listJson.map(e => e.path)).toEqual(['src/hello.txt']);

        const readRes = await fetch(`${base}/api/agent/read-files`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ workingFolder: tmpDir, paths: ['src/hello.txt'] }),
        });
        const readJson = await readRes.json() as Record<string, { content: string }>;
        expect(readJson['src/hello.txt'].content).toContain('FindMeSymbol');

        const searchRes = await fetch(`${base}/api/agent/search`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ workingFolder: tmpDir, query: 'FindMeSymbol' }),
        });
        const searchJson = await searchRes.json() as { path: string; line: number }[];
        expect(searchJson[0]).toMatchObject({ path: 'src/hello.txt', line: 2 });

        // GET /api/agent/file serves regular files and returns 404 for directories
        const fileRes = await fetch(
            `${base}/api/agent/file?folder=${encodeURIComponent(tmpDir)}&path=page.html`,
        );
        expect(fileRes.status).toBe(200);
        expect(await fileRes.text()).toContain('<h1>Report</h1>');

        const dirRes = await fetch(
            `${base}/api/agent/file?folder=${encodeURIComponent(tmpDir)}&path=src`,
        );
        expect(dirRes.status).toBe(404);

        // Run a real TypeScript snippet in Node reading a file from workingFolder
        const tsCode = [
            "import { readFileSync } from 'node:fs';",
            'enum Line { First }',
            'class TextFile { constructor(public file: string) {}',
            "read(): string { return readFileSync(this.file, 'utf8'); } }",
            "console.log(new TextFile('src/hello.txt').read().trim().split('\\n')[Line.First]);",
        ].join(' ');
        const runRes = await fetch(`${base}/api/agent/run-script`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ workingFolder: tmpDir, language: 'ts', code: tsCode }),
        });
        const runJson = await runRes.json() as { ok: boolean; stdout?: string };
        expect(runJson.ok).toBe(true);
        expect(runJson.stdout).toContain('Hello Strataq');
    });

    it('caps runaway script stdout and reports truncation', async () => {
        tmpDir = await mkdtemp(path.join(os.tmpdir(), 'strataq-agent-test-'));
        const base = await startTestServer(true);

        const runRes = await fetch(`${base}/api/agent/run-script`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                workingFolder: tmpDir,
                language: 'js',
                code: "const chunk = 'a'.repeat(65536); for (let i = 0; i < 40; i++) process.stdout.write(chunk);",
            }),
        });
        const runJson = await runRes.json() as { ok: boolean; stdout?: string };
        expect(runJson.ok).toBe(true);
        expect(runJson.stdout).toContain('[output truncated after 2 MiB]');
        expect(runJson.stdout!.length).toBeLessThan(2 * 1024 * 1024 + 128);
    });

    it('runs scripts sent without a working folder in the server\'s work folder', async () => {
        tmpDir = await mkdtemp(path.join(os.tmpdir(), 'strataq-agent-test-'));
        const base = await startTestServer(true);

        const runRes = await fetch(`${base}/api/agent/run-script`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ language: 'js', code: 'console.log(process.cwd())' }),
        });
        const runJson = await runRes.json() as { ok: boolean; stdout?: string };
        expect(runJson.ok).toBe(true);
        expect(await realpath(runJson.stdout!.trim())).toBe(await realpath(tmpDir));
    });

    it('saves and previews files sent without a working folder in the server\'s work folder', async () => {
        tmpDir = await mkdtemp(path.join(os.tmpdir(), 'strataq-agent-test-'));
        const base = await startTestServer(true);

        const writeRes = await fetch(`${base}/api/agent/write-files`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ files: [{ path: 'page.html', content: '<h1>Saved</h1>' }] }),
        });
        expect(await writeRes.json()).toEqual({ 'page.html': { ok: true } });
        expect(await readFile(path.join(tmpDir, 'page.html'), 'utf8')).toBe('<h1>Saved</h1>');

        const fileRes = await fetch(`${base}/api/agent/file?path=page.html`);
        expect(fileRes.status).toBe(200);
        expect(await fileRes.text()).toContain('<h1>Saved</h1>');
    });

    it('rejects quotes and control characters in external launcher paths and serves MCP routes', async () => {
        tmpDir = await mkdtemp(path.join(os.tmpdir(), 'strataq-agent-test-'));
        const base = await startTestServer(true);

        const badReveal = await fetch(`${base}/api/agent/reveal-file`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ workingFolder: tmpDir, path: 'evil"&calc.txt' }),
        });
        expect(badReveal.status).toBe(400);

        const toolsRes = await fetch(`${base}/api/mcp/tools`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ servers: ['demo'] }),
        });
        const toolsJson = await toolsRes.json() as { tools: { name: string }[] };
        expect(toolsJson.tools.map(t => t.name)).toEqual(['demo__ping']);

        const callRes = await fetch(`${base}/api/mcp/call`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name: 'demo__ping', arguments: {} }),
        });
        const callJson = await callRes.json() as { ok: boolean; text: string };
        expect(callJson).toMatchObject({ ok: true, text: 'called demo__ping' });
    });
});

async function startTestServer(
    grantAgentAccess: boolean,
    requireLocalHost: (req: IncomingMessage, message: string) => void = () => {},
): Promise<string> {
    const router = new Router();
    const fakeMcp: AgentMcpHost = {
        getTools: async () => [{ name: 'demo__ping', description: 'Ping', parameters: { type: 'object' } }],
        call: async (name: string) => ({ ok: true, text: `called ${name}`, chars: 10, ms: 1, truncated: false }),
    };
    addAgentRoutes(router, fakeMcp, grantAgentAccess, requireLocalHost, tmpDir ?? os.tmpdir());
    server = createServer((req, res) => {
        void router.handle(req, res).catch(e => sendHttpError(res, e));
    });
    await new Promise<void>(r => server!.listen(0, '127.0.0.1', r));
    const { port } = server.address() as AddressInfo;
    return `http://127.0.0.1:${port}`;
}

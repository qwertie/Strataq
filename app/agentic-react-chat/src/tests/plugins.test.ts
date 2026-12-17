import { IDBFactory } from 'fake-indexeddb';
import { afterEach, describe, expect, it, vi } from 'vitest';

import {
    BrowserWorkspaceAdapter,
    makeBrowserWorkspacePlugin,
} from '../plugins/browser-workspace.js';
import { makeHtmlPreviewPlugin } from '../plugins/html-preview-plugin.js';
import { formatIdleTime, getNextIdleChange } from '../plugins/idle-time-plugin.js';
import { makeMcpToolPlugin, makeMcpToolPluginSync, type McpClientLike } from '../plugins/mcp-plugin.js';
import { makeQuestionPlugin } from '../plugins/question-plugin.js';
import {
    makeRemoteWorkspacePlugin,
    type RemoteScriptInput,
    type RemoteWorkspaceTransport,
} from '../plugins/remote-workspace.js';
import type {
    HtmlFileLink,
    InlineHtmlBlock,
    Pane,
    ProviderToolSpec,
    QuestionRecord,
    ToolDefinition,
    ToolExecutionContext,
    WorkspaceAdapter,
} from '../types.js';

const MINUTE = 60_000;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;

describe('makeQuestionPlugin', () => {
    it('blocks until user answers and returns answer & selectedOptions', async () => {
        const plugin = makeQuestionPlugin({ defaultTimeoutMs: 60_000 });
        const askTool = findTool(plugin.tools, 'ask_user');
        const received: Omit<QuestionRecord, 'id' | 'createdAt' | 'status'>[] = [];
        const ctx = makeToolContext({
            askUser: async (input) => {
                received.push(input);
                return {
                    ...input,
                    id: 'q-1',
                    createdAt: Date.now(),
                    status: 'answered',
                    answer: 'Blue',
                    selectedOptions: ['Blue'],
                };
            },
        });

        const before = Date.now();
        const result = await askTool.execute({
            question: 'Favorite color?',
            options: ['Red', 'Blue'],
            allow_free_text: false,
            allow_multiple: false,
            timeout_seconds: 30,
        }, ctx);

        expect(result.ok).toBe(true);
        expect(JSON.parse(result.text)).toEqual({
            status: 'answered',
            answer: 'Blue',
            selectedOptions: ['Blue'],
        });
        expect(received).toHaveLength(1);
        expect(received[0].question).toBe('Favorite color?');
        expect(received[0].options).toEqual(['Red', 'Blue']);
        expect(received[0].allowFreeText).toBe(false);
        expect(received[0].async).toBeUndefined();
        expect(received[0].expiresAt).toBeGreaterThanOrEqual(before + 29_000);
        expect(received[0].expiresAt).toBeLessThanOrEqual(before + 35_000);
        expect(plugin.systemPromptFragment).toContain('ask_user');
    });

    it('returns pending payload immediately when async is true', async () => {
        const plugin = makeQuestionPlugin();
        const askTool = findTool(plugin.tools, 'ask_user');
        let sawAsync: boolean | undefined;
        const ctx = makeToolContext({
            askUser: async (input) => {
                sawAsync = input.async;
                return {
                    ...input,
                    id: 'q-async-1',
                    createdAt: Date.now(),
                    status: 'pending',
                };
            },
        });

        const result = await askTool.execute({
            question: 'Should I also update docs?',
            async: true,
        }, ctx);

        expect(sawAsync).toBe(true);
        expect(result.ok).toBe(true);
        expect(JSON.parse(result.text)).toEqual({
            questionId: 'q-async-1',
            status: 'pending',
            note: 'You may continue working; the user answer will arrive when ready.',
        });
    });

    it('respects allowAsync: false and rejects empty question', async () => {
        const plugin = makeQuestionPlugin({ allowAsync: false });
        const askTool = findTool(plugin.tools, 'ask_user');
        let sawAsync: boolean | undefined;
        const ctx = makeToolContext({
            askUser: async (input) => {
                sawAsync = input.async;
                return {
                    ...input,
                    id: 'q-sync',
                    createdAt: Date.now(),
                    status: 'answered',
                    answer: 'Yes',
                };
            },
        });

        const emptyRes = await askTool.execute({ question: '   ' }, ctx);
        expect(emptyRes.ok).toBe(false);

        const res = await askTool.execute({ question: 'Proceed?', async: true }, ctx);
        expect(sawAsync).toBeUndefined();
        expect(JSON.parse(res.text).status).toBe('answered');
    });
});

describe('makeHtmlPreviewPlugin', () => {
    it('display_html opens an html pane and emits a durable link', async () => {
        const plugin = makeHtmlPreviewPlugin();
        const tool = findTool(plugin.tools, 'display_html');
        const openedTabs: Pane[] = [];
        const emittedLinks: Omit<HtmlFileLink, 'id'>[] = [];
        const folderWorkspace: WorkspaceAdapter = {
            mode: 'folder',
            listFiles: async () => [],
            readFiles: async () => ({}),
            writeFiles: async () => ({}),
        };

        const ctx = makeToolContext({
            workingFolder: '/projects/demo',
            workspace: folderWorkspace,
            openPane: (tab) => openedTabs.push(tab),
            emitHtmlLink: (link) => {
                emittedLinks.push(link);
                return { ...link, id: 'link-42' };
            },
        });

        const res = await tool.execute({ path: 'charts/report.html', title: 'Sales Report' }, ctx);
        expect(res.ok).toBe(true);
        expect(JSON.parse(res.text)).toEqual({
            ok: true,
            id: 'link-42',
            path: 'charts/report.html',
            title: 'Sales Report',
            workspaceMode: 'folder',
        });
        expect(emittedLinks).toEqual([{
            path: 'charts/report.html',
            title: 'Sales Report',
            workspaceMode: 'folder',
            workingFolder: '/projects/demo',
        }]);
        expect(openedTabs).toEqual([{
            id: 'html:charts/report.html',
            kind: 'html',
            title: 'Sales Report',
            data: { path: 'charts/report.html', workingFolder: '/projects/demo', linkId: 'link-42' },
        }]);
    });

    it('display_inline_html emits an inline block and enforces maxInlineBytes', async () => {
        const plugin = makeHtmlPreviewPlugin({ maxInlineBytes: 64 });
        const tool = findTool(plugin.tools, 'display_inline_html');
        const emitted: InlineHtmlBlock[] = [];
        const ctx = makeToolContext({
            emitInlineHtml: (html, title) => {
                const block: InlineHtmlBlock = { id: 'inline-1', html, title };
                emitted.push(block);
                return block;
            },
        });

        const okRes = await tool.execute({ html: '<b>Hello</b>', title: 'Greeting' }, ctx);
        expect(okRes.ok).toBe(true);
        expect(emitted).toEqual([{ id: 'inline-1', html: '<b>Hello</b>', title: 'Greeting' }]);

        const tooBig = await tool.execute({ html: '<div>' + 'x'.repeat(100) + '</div>' }, ctx);
        expect(tooBig.ok).toBe(false);
    });
});

describe('makeBrowserWorkspacePlugin', () => {
    const originalIndexedDb = globalThis.indexedDB;

    afterEach(() => {
        Object.defineProperty(globalThis, 'indexedDB', {
            value: originalIndexedDb,
            configurable: true,
            writable: true,
        });
        vi.restoreAllMocks();
    });

    it('supports multi-file write/read/list/delete, upload/download, storageInfo, and search', async () => {
        Object.defineProperty(globalThis, 'indexedDB', {
            value: new IDBFactory(),
            configurable: true,
            writable: true,
        });

        const plugin = makeBrowserWorkspacePlugin({ dbName: `test-ws-${Date.now()}` });
        const adapter = plugin.workspace as BrowserWorkspaceAdapter;
        expect(adapter.mode).toBe('browser');
        expect(adapter.supportsFolders).toBe(false);

        const writeTool = findTool(plugin.tools, 'write_files');
        const readTool = findTool(plugin.tools, 'read_files');
        const listTool = findTool(plugin.tools, 'list_files');
        const ctx = makeToolContext({ workspace: adapter });

        const writeRes = await writeTool.execute({
            files: [
                { path: 'src/app.ts', content: 'export const greeting = "hello world";\nconsole.log(greeting);' },
                { path: 'notes/todo.md', content: '# Tasks\n- Say hello to tests' },
            ],
        }, ctx);
        expect(writeRes.ok).toBe(true);
        expect(JSON.parse(writeRes.text)).toEqual({
            'src/app.ts': { ok: true },
            'notes/todo.md': { ok: true },
        });

        const readRes = await readTool.execute({ paths: ['src/app.ts', 'missing.txt'] }, ctx);
        expect(readRes.ok).toBe(true);
        const parsedRead = JSON.parse(readRes.text) as Record<string, { content: string; error?: string }>;
        expect(parsedRead['src/app.ts'].content).toContain('hello world');
        expect(parsedRead['missing.txt'].error).toContain('File not found');

        const listRes = await listTool.execute({ prefix: 'src/' }, ctx);
        const listed = JSON.parse(listRes.text) as { path: string }[];
        expect(listed.map((f) => f.path)).toEqual(['src/app.ts']);

        const textFile = new File(['alpha,beta\n1,2'], 'data.csv', { type: 'text/csv' });
        const binBytes = new Uint8Array([137, 80, 78, 71]);
        const binFile = new File([binBytes], 'pixel.png', { type: 'image/png' });
        const uploaded = await adapter.uploadFiles([textFile, binFile]);
        expect(uploaded.map((f) => f.path)).toEqual(['data.csv', 'pixel.png']);

        const downloadedCsv = await adapter.downloadFile('data.csv');
        expect(await readBlobText(downloadedCsv)).toBe('alpha,beta\n1,2');
        const downloadedPng = await adapter.downloadFile('pixel.png');
        expect(Array.from(new Uint8Array(await readBlobBytes(downloadedPng)))).toEqual([137, 80, 78, 71]);

        const mockEstimate = vi.fn(async () => ({ quota: 1_000_000, usage: 10_000 }));
        Object.defineProperty(navigator, 'storage', {
            value: { estimate: mockEstimate },
            configurable: true,
        });
        const storageInfo = await adapter.getStorageInfo();
        expect(storageInfo.usedBytes).toBeGreaterThan(0);
        expect(storageInfo.quotaBytes).toBe(1_000_000);
        expect(storageInfo.freeBytes).toBe(990_000);
        expect(storageInfo.approximate).toBe(true);

        const hits = await adapter.searchWorkspace('hello');
        expect(hits.some((h) => h.path === 'src/app.ts' && h.line === 1)).toBe(true);
        expect(hits.some((h) => h.path === 'notes/todo.md' && h.line === 2)).toBe(true);

        const filenameHits = await adapter.searchWorkspace('pixel.png');
        expect(filenameHits).toEqual([{ path: 'pixel.png', line: 0, preview: 'pixel.png' }]);

        await adapter.deleteFile('notes/todo.md');
        const remaining = await adapter.listFiles();
        expect(remaining.map((f) => f.path)).not.toContain('notes/todo.md');

        await plugin.dispose?.();
    });

    it('rewrites relative CSS, JS, and image assets in resolveHtmlPreview', async () => {
        Object.defineProperty(globalThis, 'indexedDB', {
            value: undefined,
            configurable: true,
            writable: true,
        });

        const plugin = makeBrowserWorkspacePlugin();
        const adapter = plugin.workspace as BrowserWorkspaceAdapter;

        await adapter.writeFiles([
            {
                path: 'web/index.html',
                content: [
                    '<!doctype html>',
                    '<link rel="stylesheet" href="./style.css">',
                    '<script src="app.js"></script>',
                    '<img src="../assets/logo.svg" alt="logo">',
                    '<script src="https://cdn.example.com/lib.js"></script>',
                ].join('\n'),
            },
            { path: 'web/style.css', content: 'body { color: red; background: url(../assets/logo.svg); }' },
            { path: 'web/app.js', content: 'console.log("loaded");' },
            { path: 'assets/logo.svg', content: '<svg xmlns="http://www.w3.org/2000/svg"></svg>' },
        ]);

        const preview = await adapter.resolveHtmlPreview('web/index.html');
        expect(preview.error).toBeUndefined();
        expect(preview.html).toContain('href="data:text/css;base64,');
        expect(preview.html).toContain('src="data:text/javascript;base64,');
        expect(preview.html).toContain('src="data:image/svg+xml;base64,');
        expect(preview.html).toContain('src="https://cdn.example.com/lib.js"');
    });

    it('runs real QuickJS code with fs, async fetchProxy, and aborts infinite loops on timeout', async () => {
        Object.defineProperty(globalThis, 'indexedDB', {
            value: undefined,
            configurable: true,
            writable: true,
        });

        const fetchProxy = vi.fn(async (url: string) => new Response(`fetched:${url}`, { status: 200 }));
        const plugin = makeBrowserWorkspacePlugin({ fetchProxy, scriptTimeoutMs: 5_000 });
        const adapter = plugin.workspace as BrowserWorkspaceAdapter;
        const runJs = findTool(plugin.tools, 'run_js');
        const ctx = makeToolContext({ workspace: adapter });

        await adapter.writeFiles([{ path: 'input.txt', content: '10,20,30' }]);

        const fsResult = await runJs.execute({
            code: `
                const raw = fs.readFileSync('input.txt');
                const sum = raw.split(',').map(Number).reduce((a, b) => a + b, 0);
                fs.writeFileSync('sum.txt', String(sum));
                console.log('sum =', sum);
                fs.existsSync('sum.txt');
            `,
        }, ctx);

        expect(fsResult.ok).toBe(true);
        expect(fsResult.text).toContain('sum = 60');
        expect(fsResult.text).toContain('=> true');

        const persisted = await adapter.readFiles(['sum.txt']);
        expect(persisted['sum.txt'].content).toBe('60');

        const asyncResult = await runJs.execute({
            code: `
                const remote = await fetchText('https://example.test/data');
                const local = await fs.promises.readFile('sum.txt');
                console.log(remote + '|' + local);
            `,
        }, ctx);

        expect(asyncResult.ok).toBe(true);
        expect(asyncResult.text).toContain('fetched:https://example.test/data|60');
        expect(fetchProxy).toHaveBeenCalledTimes(1);

        const loopResult = await runJs.execute({
            code: 'while (true) {}',
            timeout_ms: 80,
        }, ctx);

        expect(loopResult.ok).toBe(false);
        expect(loopResult.text.toLowerCase()).toContain('interrupted');
    }, 20_000);
});

describe('makeRemoteWorkspacePlugin', () => {
    it('delegates tools and adapter methods with workingFolder to custom transport', async () => {
        const calls: string[] = [];
        const scriptInputs: RemoteScriptInput[] = [];
        const transport: RemoteWorkspaceTransport = {
            listFiles: async (prefix, folder) => {
                calls.push(`list:${folder}:${prefix ?? ''}`);
                return [{ path: 'index.ts', size: 42 }];
            },
            readFiles: async (paths, folder) => {
                calls.push(`read:${folder}:${paths.join(',')}`);
                return { 'index.ts': { content: 'export const x = 1;', encoding: 'utf8' } };
            },
            writeFiles: async (files, folder) => {
                calls.push(`write:${folder}:${files.map((f) => f.path).join(',')}`);
                return { 'out.txt': { ok: true } };
            },
            searchWorkspace: async (query, folder) => {
                calls.push(`search:${folder}:${query}`);
                return [{ path: 'index.ts', line: 1, preview: 'export const x = 1;' }];
            },
            resolveHtmlPreview: async (path, folder) => ({ url: `file://${folder}/${path}` }),
            runScript: async (input) => {
                scriptInputs.push(input);
                return { ok: true, stdout: 'ran ok', result: '42', ms: 12 };
            },
        };
        const pickFolder = vi.fn(async (current?: string) => `${current ?? ''}/picked`);

        const plugin = makeRemoteWorkspacePlugin({ transport, pickFolder });
        const adapter = plugin.workspace!;
        expect(adapter.mode).toBe('folder');
        expect(adapter.supportsFolders).toBe(true);

        const ctx = makeToolContext({ workingFolder: '/repo/app', workspace: adapter });
        const readRes = await findTool(plugin.tools, 'read_files').execute({ paths: ['index.ts'] }, ctx);
        const writeRes = await findTool(plugin.tools, 'write_files').execute({
            files: [{ path: 'out.txt', content: 'done' }],
        }, ctx);
        const listRes = await findTool(plugin.tools, 'list_files').execute({ prefix: 'src' }, ctx);
        const runRes = await findTool(plugin.tools, 'run_js').execute({
            code: 'const n: number = 42; console.log(n);',
            language: 'ts',
            timeout_ms: 5000,
        }, ctx);

        expect(readRes.ok).toBe(true);
        expect(writeRes.ok).toBe(true);
        expect(listRes.ok).toBe(true);
        expect(runRes.ok).toBe(true);
        expect(runRes.text).toContain('ran ok');
        expect(runRes.text).toContain('=> 42');
        expect(scriptInputs[0]).toMatchObject({
            language: 'ts',
            timeoutMs: 5000,
            workingFolder: '/repo/app',
        });

        const searchHits = await adapter.searchWorkspace?.('const x', '/repo/app');
        expect(searchHits).toEqual([{ path: 'index.ts', line: 1, preview: 'export const x = 1;' }]);
        expect(await adapter.pickFolder?.('/repo')).toBe('/repo/picked');
        expect(calls).toEqual([
            'read:/repo/app:index.ts',
            'write:/repo/app:out.txt',
            'list:/repo/app:src',
            'search:/repo/app:const x',
        ]);
    });

    it('delegates over JSON HTTP routes when baseUrl is configured', async () => {
        const requests: { url: string; method?: string; headers?: HeadersInit; body?: string }[] = [];
        const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
            const url = String(input);
            requests.push({
                url,
                method: init?.method,
                headers: init?.headers,
                body: typeof init?.body === 'string' ? init.body : undefined,
            });
            if (url.endsWith('/read-files')) {
                return new Response(JSON.stringify({ 'a.txt': { content: 'hi' } }), { status: 200 });
            }
            if (url.endsWith('/search')) {
                return new Response(JSON.stringify([{ path: 'a.txt', line: 1, preview: 'hi' }]), { status: 200 });
            }
            if (url.endsWith('/run-script')) {
                return new Response(JSON.stringify({ ok: true, stdout: 'hello' }), { status: 200 });
            }
            if (url.endsWith('/branch')) {
                return new Response(JSON.stringify({ branch: 'main' }), { status: 200 });
            }
            return new Response(JSON.stringify({}), { status: 200 });
        });

        const plugin = makeRemoteWorkspacePlugin({
            baseUrl: 'http://127.0.0.1:8080/ws/',
            headers: () => ({ Authorization: 'Bearer secret' }),
            fetch: mockFetch,
        });
        const adapter = plugin.workspace!;
        const ctx = makeToolContext({ workingFolder: '/work/proj', workspace: adapter });

        await findTool(plugin.tools, 'read_files').execute({ paths: ['a.txt'] }, ctx);
        await adapter.searchWorkspace?.('hi', '/work/proj');
        const runRes = await findTool(plugin.tools, 'run_js').execute({ code: 'console.log("hello")' }, ctx);
        const preview = await adapter.resolveHtmlPreview?.('dist/index.html', '/work/proj');
        expect(await adapter.getBranch?.('/work/proj')).toBe('main');

        expect(runRes.ok).toBe(true);
        expect(runRes.text).toBe('hello');
        expect(preview?.url).toBe('http://127.0.0.1:8080/ws/file?folder=%2Fwork%2Fproj&path=dist%2Findex.html');
        expect(requests.map((r) => r.url)).toEqual([
            'http://127.0.0.1:8080/ws/read-files',
            'http://127.0.0.1:8080/ws/search',
            'http://127.0.0.1:8080/ws/run-script',
            'http://127.0.0.1:8080/ws/branch',
        ]);
        expect(requests[3].body).toBe(JSON.stringify({ workingFolder: '/work/proj' }));
        expect((requests[0].headers as Record<string, string>).Authorization).toBe('Bearer secret');
    });
});

describe('makeIdleTimePlugin', () => {
    it('formats idle times in minutes, then hours from 90.5 minutes and days from 36.5 hours', () => {
        const cases: [number, string][] = [
            [0, '1m'], [MINUTE * 1.4, '1m'], [MINUTE * 1.5, '2m'], [MINUTE * 90.4, '90m'], [MINUTE * 90.5, '2h'],
            [HOUR * 2.4, '2h'], [HOUR * 36.4, '36h'], [HOUR * 36.5, '2d'], [DAY * 400, '400d'],
        ];
        expect(cases.map(([ms]) => formatIdleTime(ms))).toEqual(cases.map(([, label]) => label));
    });

    it('finds when the label changes next, at the next half unit', () => {
        expect([0, MINUTE * 1.6, MINUTE * 90.4, MINUTE * 90.5, HOUR * 36.4].map(getNextIdleChange))
            .toEqual([MINUTE * 1.5, MINUTE * 2.5, MINUTE * 90.5, HOUR * 2.5, HOUR * 36.5]);
    });
});

describe('makeMcpToolPlugin', () => {
    it('discovers tools via listTools and forwards callTool with AbortSignal', async () => {
        const specs: ProviderToolSpec[] = [
            {
                name: 'weather_lookup',
                description: 'Look up weather for a city.',
                parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
            },
            {
                name: 'failing_tool',
                description: 'Always throws.',
                parameters: { type: 'object', properties: {} },
            },
        ];
        const callTool = vi.fn<McpClientLike['callTool']>(async (name, args) => {
            if (name === 'failing_tool') {
                throw new Error('MCP backend down');
            }
            return { ok: true, text: `Sunny in ${String(args.city)}` };
        });
        const listTools = vi.fn(async () => specs);

        const plugin = await makeMcpToolPlugin('mcp-weather', { listTools, callTool });
        expect(plugin.id).toBe('mcp-weather');
        expect(listTools).toHaveBeenCalledTimes(1);

        const ctx = makeToolContext();
        const okRes = await findTool(plugin.tools, 'weather_lookup').execute({ city: 'Tokyo' }, ctx);
        expect(okRes.ok).toBe(true);
        expect(okRes.text).toBe('Sunny in Tokyo');
        expect(okRes.ms).toBeTypeOf('number');
        expect(callTool).toHaveBeenCalledWith('weather_lookup', { city: 'Tokyo' }, ctx.signal);

        const errRes = await findTool(plugin.tools, 'failing_tool').execute({}, ctx);
        expect(errRes.ok).toBe(false);
        expect(errRes.text).toBe('MCP backend down');

        const syncPlugin = makeMcpToolPluginSync('mcp-sync', { listTools, callTool }, [specs[0]]);
        expect(syncPlugin.tools.map((t) => t.name)).toEqual(['weather_lookup']);
        expect(listTools).toHaveBeenCalledTimes(1);
    });

    it('Bug_2026_12_workspaceEdgeCases blocks path traversal in listFiles and handles 204 deleteFile', async () => {
        const browserPlugin = makeBrowserWorkspacePlugin();
        const browserAdapter = browserPlugin.workspace as BrowserWorkspaceAdapter;
        await browserAdapter.writeFiles([{ path: 'safe.txt', content: 'hello' }]);
        expect(await browserAdapter.listFiles('../escape')).toEqual([]);

        const remotePlugin = makeRemoteWorkspacePlugin({
            baseUrl: 'http://localhost:8080/ws',
            fetch: vi.fn(async () => new Response(null, { status: 204 })) as typeof fetch,
        });
        await expect(remotePlugin.workspace!.deleteFile!('safe.txt')).resolves.toBeUndefined();
    });
});

function findTool(tools: readonly ToolDefinition[], name: string): ToolDefinition {
    const found = tools.find((tool) => tool.name === name);
    if (!found) {
        throw new Error(`Expected tool "${name}" to be registered`);
    }
    return found;
}

function makeToolContext(overrides: Partial<ToolExecutionContext> = {}): ToolExecutionContext {
    return {
        threadId: 'thread-1',
        turnId: 'turn-1',
        signal: new AbortController().signal,
        openPane: () => undefined,
        emitHtmlLink: (link) => ({ ...link, id: 'link-1' }),
        emitInlineHtml: (html, title) => ({ id: 'inline-1', html, title }),
        askUser: async (input) => ({
            ...input,
            id: 'q-default',
            createdAt: Date.now(),
            status: 'answered',
        }),
        ...overrides,
    };
}

function readBlobText(blob: Blob): Promise<string> {
    if (typeof blob.text === 'function') {
        return blob.text();
    }
    return new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result ?? ''));
        reader.onerror = () => reject(reader.error ?? new Error('Failed to read blob text'));
        reader.readAsText(blob);
    });
}

function readBlobBytes(blob: Blob): Promise<ArrayBuffer> {
    if (typeof blob.arrayBuffer === 'function') {
        return blob.arrayBuffer();
    }
    return new Promise<ArrayBuffer>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result as ArrayBuffer);
        reader.onerror = () => reject(reader.error ?? new Error('Failed to read blob bytes'));
        reader.readAsArrayBuffer(blob);
    });
}

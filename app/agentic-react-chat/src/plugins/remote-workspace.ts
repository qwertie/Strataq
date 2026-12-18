import type {
    FileContextAction,
    ToolCallResult,
    ToolDefinition,
    ToolExecutionContext,
    ToolPlugin,
    WorkspaceAdapter,
    WorkspaceFileEntry,
    WorkspaceSearchHit,
} from '../types.js';

/** Result returned by a remote Node/desktop script execution endpoint. */
export interface RemoteScriptResult {
    ok: boolean;
    stdout?: string;
    stderr?: string;
    result?: string;
    error?: string;
    ms?: number;
}

/** Input passed to `RemoteWorkspaceTransport.runScript`. */
export interface RemoteScriptInput {
    code: string;
    language?: 'js' | 'ts';
    timeoutMs?: number;
    workingFolder?: string;
    signal?: AbortSignal;
}

/** Custom transport callbacks that override the default HTTP JSON routes under `baseUrl`. */
export interface RemoteWorkspaceTransport {
    listFiles(prefix?: string, workingFolder?: string): Promise<WorkspaceFileEntry[]>;
    readFiles(
        paths: readonly string[],
        workingFolder?: string,
    ): Promise<Record<string, { content: string; encoding?: 'utf8' | 'base64'; error?: string }>>;
    writeFiles(
        files: readonly { path: string; content: string; encoding?: 'utf8' | 'base64' }[],
        workingFolder?: string,
    ): Promise<Record<string, { ok: boolean; error?: string }>>;
    deleteFile?(path: string, workingFolder?: string): Promise<void>;
    downloadFile?(path: string, workingFolder?: string): Promise<Blob>;
    searchWorkspace?(query: string, workingFolder?: string): Promise<WorkspaceSearchHit[]>;
    resolveHtmlPreview?(path: string, workingFolder?: string): Promise<{ html?: string; url?: string; error?: string }>;
    getBranch?(workingFolder?: string): Promise<string | undefined>;
    runScript?(input: RemoteScriptInput): Promise<RemoteScriptResult>;
}

/** Configuration options for `makeRemoteWorkspacePlugin`. */
export interface RemoteWorkspaceOptions {
    /** Base URL for default JSON HTTP workspace routes (e.g. `http://127.0.0.1:8080/workspace`). */
    baseUrl?: string;
    /** Dynamic header provider attached to every HTTP request (e.g. API key / auth token). */
    headers?: () => Record<string, string>;
    /** Custom `fetch` implementation (defaults to `globalThis.fetch`). */
    fetch?: typeof fetch;
    /** Optional per-operation callbacks that take precedence over `baseUrl` HTTP calls. */
    transport?: Partial<RemoteWorkspaceTransport>;
    /** Optional OS folder picker callback (e.g. Tauri dialog) for choosing a working folder. */
    pickFolder?: (current?: string) => Promise<string | undefined>;
    /** Host-provided context menu actions for workspace files. */
    fileContextActions?: readonly FileContextAction[];
    /** Whether to register the `run_js` tool (default: true). */
    enableJsRunner?: boolean;
    /** Whether `run_js` accepts TypeScript (`language: 'ts'`, default: true). */
    allowTypeScript?: boolean;
}

/** Creates a folder-backed workspace `ToolPlugin` delegating to custom callbacks or HTTP routes. */
export function makeRemoteWorkspacePlugin(options: RemoteWorkspaceOptions): ToolPlugin {
    const enableJsRunner = options.enableJsRunner ?? true;
    const allowTypeScript = options.allowTypeScript ?? true;
    const adapter = makeRemoteWorkspaceAdapter(options);

    const tools: ToolDefinition[] = [
        makeReadFilesTool(adapter),
        makeWriteFilesTool(adapter),
        makeListFilesTool(adapter),
    ];

    if (enableJsRunner) {
        tools.push(makeRunJsTool(options, allowTypeScript));
    }

    return {
        id: 'remote-workspace',
        tools,
        workspace: adapter,
        systemPromptFragment: makeRemotePrompt(enableJsRunner, allowTypeScript),
    };
}

function makeRemoteWorkspaceAdapter(options: RemoteWorkspaceOptions): WorkspaceAdapter {
    const transport = options.transport;

    return {
        mode: 'folder',
        supportsFolders: true,
        fileContextActions: options.fileContextActions,
        pickFolder: options.pickFolder,

        listFiles: (prefix, workingFolder) => {
            if (transport?.listFiles) {
                return transport.listFiles(prefix, workingFolder);
            }
            return postJson<WorkspaceFileEntry[]>(options, '/list-files', { prefix, workingFolder });
        },

        readFiles: (paths, workingFolder) => {
            if (transport?.readFiles) {
                return transport.readFiles(paths, workingFolder);
            }
            return postJson<Record<string, { content: string; encoding?: 'utf8' | 'base64'; error?: string }>>(
                options,
                '/read-files',
                { paths, workingFolder },
            );
        },

        writeFiles: (files, workingFolder) => {
            if (transport?.writeFiles) {
                return transport.writeFiles(files, workingFolder);
            }
            return postJson<Record<string, { ok: boolean; error?: string }>>(
                options,
                '/write-files',
                { files, workingFolder },
            );
        },

        deleteFile: async (path, workingFolder) => {
            if (transport?.deleteFile) {
                await transport.deleteFile(path, workingFolder);
                return;
            }
            await postRequest(options, '/delete-file', { path, workingFolder });
        },

        downloadFile: async (path, workingFolder) => {
            if (transport?.downloadFile) {
                return transport.downloadFile(path, workingFolder);
            }
            const url = buildFileRouteUrl(options.baseUrl, path, workingFolder);
            const fetchImpl = options.fetch ?? globalThis.fetch;
            const res = await fetchImpl(url, {
                method: 'GET',
                headers: options.headers?.(),
            });
            if (!res.ok) {
                throw new Error(`HTTP ${res.status} downloading ${path}`);
            }
            return res.blob();
        },

        searchWorkspace: (query, workingFolder) => {
            if (transport?.searchWorkspace) {
                return transport.searchWorkspace(query, workingFolder);
            }
            return postJson<WorkspaceSearchHit[]>(options, '/search', { query, workingFolder });
        },

        resolveHtmlPreview: async (path, workingFolder) => {
            if (transport?.resolveHtmlPreview) {
                return transport.resolveHtmlPreview(path, workingFolder);
            }
            return { url: buildFileRouteUrl(options.baseUrl, path, workingFolder) };
        },

        getBranch: async workingFolder => {
            if (transport?.getBranch) {
                return transport.getBranch(workingFolder);
            }
            return (await postJson<{ branch?: string }>(options, '/branch', { workingFolder })).branch;
        },
    };
}

function makeReadFilesTool(adapter: WorkspaceAdapter): ToolDefinition {
    return {
        name: 'read_files',
        description: 'Read one or more files from the active working folder in a single call.',
        parameters: {
            type: 'object',
            properties: {
                paths: {
                    type: 'array',
                    items: { type: 'string' },
                    description: 'List of relative or workspace file paths to read.',
                },
            },
            required: ['paths'],
        },
        execute: async (args, ctx) => {
            const paths = parseStringArray(args.paths);
            if (!paths || paths.length === 0) {
                return { ok: false, text: 'read_files requires a non-empty "paths" array.' };
            }
            const result = await adapter.readFiles(paths, ctx.workingFolder);
            return { ok: true, text: JSON.stringify(result) };
        },
    };
}

function makeWriteFilesTool(adapter: WorkspaceAdapter): ToolDefinition {
    return {
        name: 'write_files',
        description: 'Create or overwrite one or more files in the active working folder in a single call.',
        parameters: {
            type: 'object',
            properties: {
                files: {
                    type: 'array',
                    items: {
                        type: 'object',
                        properties: {
                            path: { type: 'string' },
                            content: { type: 'string' },
                            encoding: { type: 'string', enum: ['utf8', 'base64'] },
                        },
                        required: ['path', 'content'],
                    },
                    description: 'Files to write to the working folder.',
                },
            },
            required: ['files'],
        },
        execute: async (args, ctx) => {
            const files = parseWriteFileItems(args.files);
            if (!files || files.length === 0) {
                return { ok: false, text: 'write_files requires a non-empty "files" array.' };
            }
            const result = await adapter.writeFiles(files, ctx.workingFolder);
            return { ok: true, text: JSON.stringify(result) };
        },
    };
}

function makeListFilesTool(adapter: WorkspaceAdapter): ToolDefinition {
    return {
        name: 'list_files',
        description: 'List files in the active working folder, optionally filtered by a path prefix.',
        parameters: {
            type: 'object',
            properties: {
                prefix: {
                    type: 'string',
                    description: 'Optional subfolder or path prefix to filter results.',
                },
            },
        },
        execute: async (args, ctx) => {
            const prefix = typeof args.prefix === 'string' ? args.prefix : undefined;
            const entries = await adapter.listFiles(prefix, ctx.workingFolder);
            return { ok: true, text: JSON.stringify(entries) };
        },
    };
}

function makeRunJsTool(options: RemoteWorkspaceOptions, allowTypeScript: boolean): ToolDefinition {
    const languageProp = allowTypeScript
        ? {
            type: 'string',
            enum: ['js', 'ts'],
            description: 'Script language: "js" (default) or "ts" for TypeScript.',
        }
        : undefined;

    const properties: Record<string, unknown> = {
        code: {
            type: 'string',
            description: allowTypeScript
                ? 'JavaScript or TypeScript source code to run in Node.'
                : 'JavaScript source code to run in Node.',
        },
        timeout_ms: {
            type: 'number',
            description: 'Optional execution timeout in milliseconds.',
        },
    };
    if (languageProp) {
        properties.language = languageProp;
    }

    return {
        name: 'run_js',
        description: allowTypeScript
            ? 'Run JavaScript or TypeScript in Node inside the working folder with `node:fs` and built-in `fetch`.'
            : 'Run JavaScript in Node inside the working folder with `node:fs` and built-in `fetch`.',
        parameters: {
            type: 'object',
            properties,
            required: ['code'],
        },
        execute: (args, ctx) => executeRemoteScript(args, ctx, options, allowTypeScript),
    };
}

async function executeRemoteScript(
    args: Record<string, unknown>,
    ctx: ToolExecutionContext,
    options: RemoteWorkspaceOptions,
    allowTypeScript: boolean,
): Promise<ToolCallResult> {
    const code = typeof args.code === 'string' ? args.code : '';
    if (!code.trim()) {
        return { ok: false, text: 'run_js requires a non-empty "code" string.' };
    }

    const language: 'js' | 'ts' = allowTypeScript && args.language === 'ts' ? 'ts' : 'js';
    const timeoutMs = typeof args.timeout_ms === 'number' && Number.isFinite(args.timeout_ms) && args.timeout_ms > 0
        ? args.timeout_ms
        : undefined;

    const started = Date.now();
    const input: RemoteScriptInput = {
        code,
        language,
        timeoutMs,
        workingFolder: ctx.workingFolder,
        signal: ctx.signal,
    };

    try {
        const res = options.transport?.runScript
            ? await options.transport.runScript(input)
            : await postJson<RemoteScriptResult>(
                options,
                '/run-script',
                {
                    code,
                    language,
                    timeoutMs,
                    workingFolder: ctx.workingFolder,
                },
                ctx.signal,
            );

        return formatRemoteScriptResult(res, Date.now() - started);
    } catch (err) {
        return {
            ok: false,
            text: `Error: ${formatError(err)}`,
            ms: Date.now() - started,
        };
    }
}

function formatRemoteScriptResult(res: RemoteScriptResult, elapsedMs: number): ToolCallResult {
    const parts: string[] = [];
    if (res.stdout) {
        parts.push(res.stdout);
    }
    if (res.stderr) {
        parts.push(`[stderr]\n${res.stderr}`);
    }
    if (res.result !== undefined && res.result !== '') {
        parts.push(parts.length > 0 ? `=> ${res.result}` : res.result);
    }
    if (res.error) {
        parts.push(`Error: ${res.error}`);
    }
    return {
        ok: res.ok,
        text: parts.join('\n') || (res.ok ? '(no output)' : 'Script failed.'),
        ms: res.ms ?? elapsedMs,
    };
}

function makeRemotePrompt(enableJsRunner: boolean, allowTypeScript: boolean): string {
    const parts = [
        'You have access to the active working folder via `read_files`, `write_files`, and `list_files`.',
        'Batch multiple paths in `read_files` and `write_files` to reduce round-trips.',
    ];
    if (enableJsRunner) {
        parts.push(
            allowTypeScript
                ? 'Use `run_js` to run JavaScript or TypeScript in Node with `node:fs` and built-in `fetch`.'
                : 'Use `run_js` to run JavaScript in Node with `node:fs` and built-in `fetch`.',
        );
    }
    return parts.join(' ');
}

async function postRequest(
    options: RemoteWorkspaceOptions,
    route: string,
    body: Record<string, unknown>,
    signal?: AbortSignal,
): Promise<Response> {
    const url = buildRouteUrl(options.baseUrl, route);
    const fetchImpl = options.fetch ?? globalThis.fetch;
    const headers: Record<string, string> = {
        'Content-Type': 'application/json',
        ...options.headers?.(),
    };
    const res = await fetchImpl(url, {
        method: 'POST',
        headers,
        body: JSON.stringify(body),
        signal,
    });
    if (!res.ok) {
        const errText = await res.text().catch(() => '');
        throw new Error(`HTTP ${res.status} from ${route}${errText ? `: ${errText}` : ''}`);
    }
    return res;
}

async function postJson<T>(
    options: RemoteWorkspaceOptions,
    route: string,
    body: Record<string, unknown>,
    signal?: AbortSignal,
): Promise<T> {
    const res = await postRequest(options, route, body, signal);
    return (await res.json()) as T;
}

function buildRouteUrl(baseUrl: string | undefined, route: string): string {
    if (!baseUrl) {
        throw new Error(`Remote workspace requires either "baseUrl" or a custom transport for ${route}.`);
    }
    return `${baseUrl.replace(/\/+$/, '')}${route}`;
}

function buildFileRouteUrl(baseUrl: string | undefined, path: string, workingFolder?: string): string {
    const base = buildRouteUrl(baseUrl, '/file');
    const params = new URLSearchParams();
    if (workingFolder) {
        params.set('folder', workingFolder);
    }
    params.set('path', path);
    return `${base}?${params.toString()}`;
}

function parseStringArray(value: unknown): string[] | undefined {
    if (!Array.isArray(value)) {
        return undefined;
    }
    const items: string[] = [];
    for (const item of value) {
        if (typeof item === 'string') {
            items.push(item);
        }
    }
    return items;
}

function parseWriteFileItems(
    value: unknown,
): { path: string; content: string; encoding?: 'utf8' | 'base64' }[] | undefined {
    if (!Array.isArray(value)) {
        return undefined;
    }
    const items: { path: string; content: string; encoding?: 'utf8' | 'base64' }[] = [];
    for (const raw of value) {
        if (typeof raw === 'object' && raw !== null) {
            const rec = raw as Record<string, unknown>;
            if (typeof rec.path === 'string' && typeof rec.content === 'string') {
                const encoding = rec.encoding === 'base64' ? 'base64' : 'utf8';
                items.push({ path: rec.path, content: rec.content, encoding });
            }
        }
    }
    return items;
}

function formatError(err: unknown): string {
    if (err instanceof Error) {
        return err.message;
    }
    return String(err);
}

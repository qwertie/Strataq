import type {
    QuickJSContext,
    QuickJSDeferredPromise,
    QuickJSHandle,
    QuickJSWASMModule,
} from 'quickjs-emscripten-core';

import type {
    StorageInfo,
    ToolCallResult,
    ToolDefinition,
    ToolExecutionContext,
    ToolPlugin,
    WorkspaceAdapter,
    WorkspaceFileEntry,
    WorkspaceSearchHit,
} from '../types.js';

/** Configuration options for `makeBrowserWorkspacePlugin` and `BrowserWorkspaceAdapter`. */
export interface BrowserWorkspaceOptions {
    /** IndexedDB database name for persisting workspace files (default: `'arc-workspace'`). */
    dbName?: string;
    /** Optional proxy URL template or custom fetch handler for QuickJS `fetch` / `fetchText`. */
    fetchProxy?: string | ((url: string, init?: RequestInit) => Promise<Response>);
    /** Default QuickJS execution timeout in milliseconds (default: 15_000). */
    scriptTimeoutMs?: number;
    /** QuickJS heap memory limit in bytes (default: 32 MiB). */
    memoryLimitBytes?: number;
    /** Whether to register the QuickJS `run_js` tool (default: true). */
    enableJsRunner?: boolean;
}

interface StoredFile {
    path: string;
    content: string;
    encoding: 'utf8' | 'base64';
    mimeType: string;
    size: number;
    updatedAt: number;
}

interface FileBackend {
    getAll(): Promise<StoredFile[]>;
    get(path: string): Promise<StoredFile | undefined>;
    put(file: StoredFile): Promise<void>;
    delete(path: string): Promise<void>;
    close(): void;
}

const DEFAULT_DB_NAME = 'arc-workspace';
const DEFAULT_SCRIPT_TIMEOUT_MS = 15_000;
const DEFAULT_MEMORY_LIMIT_BYTES = 32 * 1024 * 1024;
const MAX_STACK_SIZE_BYTES = 512 * 1024;
const MAX_SEARCH_HITS = 200;
const STORE_NAME = 'files';

let cachedQuickJsModule: Promise<QuickJSWASMModule> | undefined;

const BROWSER_WORKSPACE_PROMPT = [
    'You have a sandboxed browser workspace with `read_files`, `write_files`, `list_files`,',
    'and (when enabled) `run_js`. Batch multiple paths in `read_files` and `write_files` to',
    'reduce round-trips. In `run_js`, use `fs` (`readFileSync`, `writeFileSync`, `readdirSync`,',
    '`existsSync`, `unlinkSync`, and `fs.promises`) to process workspace files, and `fetch` /',
    '`fetchText` for web requests.',
].join(' ');

/** Browser-backed `WorkspaceAdapter` using IndexedDB with an automatic in-memory fallback. */
export class BrowserWorkspaceAdapter implements WorkspaceAdapter {
    readonly mode = 'browser' as const;
    readonly supportsFolders = false;

    private readonly dbName: string;
    private backendPromise: Promise<FileBackend> | undefined;

    constructor(dbName: string = DEFAULT_DB_NAME) {
        this.dbName = dbName;
    }

    async listFiles(prefix?: string): Promise<WorkspaceFileEntry[]> {
        const backend = await this.getBackend();
        const normPrefix = prefix !== undefined ? normalizePath(prefix) : '';
        if (normPrefix === undefined) {
            return [];
        }
        const all = await backend.getAll();
        const entries: WorkspaceFileEntry[] = [];
        for (const file of all) {
            if (!normPrefix || file.path.startsWith(normPrefix)) {
                entries.push(toFileEntry(file));
            }
        }
        entries.sort((a, b) => a.path.localeCompare(b.path));
        return entries;
    }

    async readFiles(
        paths: readonly string[],
    ): Promise<Record<string, { content: string; encoding?: 'utf8' | 'base64'; error?: string }>> {
        const backend = await this.getBackend();
        const out: Record<string, { content: string; encoding?: 'utf8' | 'base64'; error?: string }> = {};
        for (const rawPath of paths) {
            const norm = normalizePath(rawPath);
            if (!norm) {
                out[rawPath] = { content: '', error: `Invalid path: ${rawPath}` };
                continue;
            }
            const file = await backend.get(norm);
            if (!file) {
                out[rawPath] = { content: '', error: `File not found: ${norm}` };
            } else {
                out[rawPath] = { content: file.content, encoding: file.encoding };
            }
        }
        return out;
    }

    async writeFiles(
        files: readonly { path: string; content: string; encoding?: 'utf8' | 'base64' }[],
    ): Promise<Record<string, { ok: boolean; error?: string }>> {
        const backend = await this.getBackend();
        const out: Record<string, { ok: boolean; error?: string }> = {};
        for (const item of files) {
            const norm = normalizePath(item.path);
            if (!norm) {
                out[item.path] = { ok: false, error: `Invalid path: ${item.path}` };
                continue;
            }
            const encoding = item.encoding === 'base64' ? 'base64' : 'utf8';
            const stored = makeStoredFile(norm, item.content, encoding);
            await backend.put(stored);
            out[item.path] = { ok: true };
        }
        return out;
    }

    async deleteFile(path: string): Promise<void> {
        const norm = normalizePath(path);
        if (!norm) {
            return;
        }
        const backend = await this.getBackend();
        await backend.delete(norm);
    }

    async uploadFiles(files: readonly File[]): Promise<WorkspaceFileEntry[]> {
        const backend = await this.getBackend();
        const entries: WorkspaceFileEntry[] = [];
        for (const file of files) {
            const norm = normalizePath(file.name);
            if (!norm) {
                continue;
            }
            const bytes = await readBrowserFileBytes(file);
            const mimeType = file.type || guessMimeType(norm);
            const stored = makeStoredFileFromBytes(norm, bytes, mimeType);
            await backend.put(stored);
            entries.push(toFileEntry(stored));
        }
        return entries;
    }

    async downloadFile(path: string): Promise<Blob> {
        const norm = normalizePath(path);
        const backend = await this.getBackend();
        const file = norm ? await backend.get(norm) : undefined;
        if (!file) {
            throw new Error(`File not found: ${path}`);
        }
        const bytes = file.encoding === 'base64'
            ? decodeBase64(file.content)
            : encodeUtf8(file.content);
        return new Blob([bytes], { type: file.mimeType });
    }

    async getStorageInfo(): Promise<StorageInfo> {
        const backend = await this.getBackend();
        const all = await backend.getAll();
        let usedBytes = 0;
        for (const file of all) {
            usedBytes += file.size;
        }

        const storage = typeof navigator !== 'undefined' ? navigator.storage : undefined;
        if (storage && typeof storage.estimate === 'function') {
            try {
                const estimate = await storage.estimate();
                const quotaBytes = estimate.quota;
                const envUsed = estimate.usage ?? usedBytes;
                const freeBytes = quotaBytes !== undefined ? Math.max(0, quotaBytes - envUsed) : undefined;
                return { usedBytes, freeBytes, quotaBytes, approximate: true };
            } catch {
                // Fall through to workspace-only stats.
            }
        }
        return { usedBytes, approximate: true };
    }

    async searchWorkspace(query: string): Promise<WorkspaceSearchHit[]> {
        const needle = query.trim().toLowerCase();
        if (!needle) {
            return [];
        }
        const backend = await this.getBackend();
        const all = await backend.getAll();
        all.sort((a, b) => a.path.localeCompare(b.path));

        const hits: WorkspaceSearchHit[] = [];
        for (const file of all) {
            if (file.path.toLowerCase().includes(needle)) {
                hits.push({ path: file.path, line: 0, preview: file.path });
                if (hits.length >= MAX_SEARCH_HITS) {
                    return hits;
                }
            }
            if (file.encoding === 'utf8') {
                const lines = file.content.split(/\r?\n/);
                for (let i = 0; i < lines.length; i++) {
                    const col = lines[i].toLowerCase().indexOf(needle);
                    if (col >= 0) {
                        hits.push({
                            path: file.path,
                            line: i + 1,
                            column: col + 1,
                            preview: lines[i].trim(),
                        });
                        if (hits.length >= MAX_SEARCH_HITS) {
                            return hits;
                        }
                    }
                }
            }
        }
        return hits;
    }

    async resolveHtmlPreview(path: string): Promise<{ html?: string; url?: string; error?: string }> {
        const norm = normalizePath(path);
        if (!norm) {
            return { error: `HTML file not found: ${path}` };
        }
        const backend = await this.getBackend();
        const entry = await backend.get(norm);
        if (!entry) {
            return { error: `HTML file not found: ${path}` };
        }
        if (entry.encoding !== 'utf8') {
            return { error: `File is not UTF-8 HTML: ${norm}` };
        }
        const all = await backend.getAll();
        const fileMap = new Map<string, StoredFile>();
        for (const file of all) {
            fileMap.set(file.path, file);
        }
        const html = rewriteHtmlAssets(entry.content, norm, fileMap);
        return { html };
    }

    /** Returns a mutable snapshot of all workspace files (used by the QuickJS runner). */
    async getAllStoredFiles(): Promise<Map<string, StoredFile>> {
        const backend = await this.getBackend();
        const all = await backend.getAll();
        const map = new Map<string, StoredFile>();
        for (const file of all) {
            map.set(file.path, file);
        }
        return map;
    }

    /** Closes any open IndexedDB handle held by this adapter. */
    dispose(): void {
        if (this.backendPromise) {
            void this.backendPromise.then((b) => b.close()).catch(() => undefined);
            this.backendPromise = undefined;
        }
    }

    private getBackend(): Promise<FileBackend> {
        if (!this.backendPromise) {
            this.backendPromise = openFileBackend(this.dbName);
        }
        return this.backendPromise;
    }
}

/** Creates a browser-sandboxed workspace `ToolPlugin` (IndexedDB storage + lazy QuickJS runner). */
export function makeBrowserWorkspacePlugin(options: BrowserWorkspaceOptions = {}): ToolPlugin {
    const adapter = new BrowserWorkspaceAdapter(options.dbName ?? DEFAULT_DB_NAME);
    const enableJsRunner = options.enableJsRunner ?? true;
    const defaultTimeoutMs = options.scriptTimeoutMs ?? DEFAULT_SCRIPT_TIMEOUT_MS;
    const memoryLimitBytes = options.memoryLimitBytes ?? DEFAULT_MEMORY_LIMIT_BYTES;

    const tools: ToolDefinition[] = [
        makeReadFilesTool(adapter),
        makeWriteFilesTool(adapter),
        makeListFilesTool(adapter),
    ];

    if (enableJsRunner) {
        tools.push(makeRunJsTool(adapter, {
            defaultTimeoutMs,
            memoryLimitBytes,
            fetchProxy: options.fetchProxy,
        }));
    }

    return {
        id: 'browser-workspace',
        tools,
        workspace: adapter,
        systemPromptFragment: BROWSER_WORKSPACE_PROMPT,
        dispose: () => adapter.dispose(),
    };
}

function makeReadFilesTool(adapter: BrowserWorkspaceAdapter): ToolDefinition {
    return {
        name: 'read_files',
        description: 'Read one or more files from the browser workspace in a single call.',
        parameters: {
            type: 'object',
            properties: {
                paths: {
                    type: 'array',
                    items: { type: 'string' },
                    description: 'List of file paths to read.',
                },
            },
            required: ['paths'],
        },
        execute: async (args) => {
            const paths = parseStringArray(args.paths);
            if (!paths || paths.length === 0) {
                return { ok: false, text: 'read_files requires a non-empty "paths" array.' };
            }
            const result = await adapter.readFiles(paths);
            return { ok: true, text: JSON.stringify(result) };
        },
    };
}

function makeWriteFilesTool(adapter: BrowserWorkspaceAdapter): ToolDefinition {
    return {
        name: 'write_files',
        description: 'Create or overwrite one or more files in the browser workspace in a single call.',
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
                    description: 'Files to write to the workspace.',
                },
            },
            required: ['files'],
        },
        execute: async (args) => {
            const files = parseWriteFileItems(args.files);
            if (!files || files.length === 0) {
                return { ok: false, text: 'write_files requires a non-empty "files" array.' };
            }
            const result = await adapter.writeFiles(files);
            return { ok: true, text: JSON.stringify(result) };
        },
    };
}

function makeListFilesTool(adapter: BrowserWorkspaceAdapter): ToolDefinition {
    return {
        name: 'list_files',
        description: 'List files stored in the browser workspace, optionally filtered by a path prefix.',
        parameters: {
            type: 'object',
            properties: {
                prefix: {
                    type: 'string',
                    description: 'Optional directory or path prefix to filter results.',
                },
            },
        },
        execute: async (args) => {
            const prefix = typeof args.prefix === 'string' ? args.prefix : undefined;
            const entries = await adapter.listFiles(prefix);
            return { ok: true, text: JSON.stringify(entries) };
        },
    };
}

interface JsRunnerConfig {
    defaultTimeoutMs: number;
    memoryLimitBytes: number;
    fetchProxy?: BrowserWorkspaceOptions['fetchProxy'];
}

function makeRunJsTool(adapter: BrowserWorkspaceAdapter, config: JsRunnerConfig): ToolDefinition {
    return {
        name: 'run_js',
        description: 'Run sandboxed JavaScript in QuickJS with workspace `fs` and `fetch` / `fetchText`.',
        parameters: {
            type: 'object',
            properties: {
                code: {
                    type: 'string',
                    description: 'JavaScript source code to execute.',
                },
                timeout_ms: {
                    type: 'number',
                    description: 'Optional execution timeout in milliseconds.',
                },
            },
            required: ['code'],
        },
        execute: (args, ctx) => executeQuickJs(args, ctx, adapter, config),
    };
}

async function executeQuickJs(
    args: Record<string, unknown>,
    ctx: ToolExecutionContext,
    adapter: BrowserWorkspaceAdapter,
    config: JsRunnerConfig,
): Promise<ToolCallResult> {
    const code = typeof args.code === 'string' ? args.code : '';
    if (!code.trim()) {
        return { ok: false, text: 'run_js requires a non-empty "code" string.' };
    }

    const started = Date.now();
    const timeoutMs = parsePositiveNumber(args.timeout_ms, config.defaultTimeoutMs);
    const deadline = started + timeoutMs;

    const quickJs = await loadQuickJsModule();
    const filesMap = await adapter.getAllStoredFiles();
    const workingFiles = new Map<string, string>();
    for (const [path, file] of filesMap) {
        workingFiles.set(path, file.content);
    }
    const dirtyPaths = new Set<string>();
    const deletedPaths = new Set<string>();
    const logs: string[] = [];

    const runtime = quickJs.newRuntime({
        memoryLimitBytes: config.memoryLimitBytes,
        maxStackSizeBytes: MAX_STACK_SIZE_BYTES,
    });
    const fetchAbort = new AbortController();
    const onParentAbort = () => fetchAbort.abort();
    ctx.signal.addEventListener('abort', onParentAbort, { once: true });

    let timedOutOrAborted = false;
    runtime.setInterruptHandler(() => {
        if (Date.now() >= deadline || ctx.signal.aborted) {
            timedOutOrAborted = true;
            return true;
        }
        return false;
    });

    const vm = runtime.newContext();
    const activeDeferreds = new Set<QuickJSDeferredPromise>();
    const pendingHostTasks = new Set<Promise<void>>();

    try {
        installConsole(vm, logs);
        installFs(vm, workingFiles, dirtyPaths, deletedPaths);
        installFetch(vm, activeDeferreds, pendingHostTasks, config.fetchProxy, fetchAbort.signal);
        installBootstrap(vm);

        const evalResult = evaluateScript(vm, code);
        if (evalResult.error) {
            const errMsg = extractErrorMessage(vm, evalResult.error, timedOutOrAborted);
            evalResult.error.dispose();
            await flushWorkspaceChanges(adapter, workingFiles, dirtyPaths, deletedPaths);
            return formatScriptResult(false, logs, undefined, errMsg, Date.now() - started);
        }

        const settled = await awaitQuickJsResult(
            vm,
            evalResult.value,
            pendingHostTasks,
            deadline,
            ctx.signal,
            () => { timedOutOrAborted = true; },
        );
        evalResult.value.dispose();

        await flushWorkspaceChanges(adapter, workingFiles, dirtyPaths, deletedPaths);

        if (!settled.ok) {
            return formatScriptResult(false, logs, undefined, settled.error, Date.now() - started);
        }
        return formatScriptResult(true, logs, settled.value, undefined, Date.now() - started);
    } finally {
        fetchAbort.abort();
        ctx.signal.removeEventListener('abort', onParentAbort);
        for (const deferred of activeDeferreds) {
            if (deferred.alive) {
                deferred.resolve(vm.undefined);
            }
        }
        activeDeferreds.clear();
        vm.dispose();
        runtime.dispose();
    }
}

async function loadQuickJsModule(): Promise<QuickJSWASMModule> {
    if (!cachedQuickJsModule) {
        cachedQuickJsModule = (async () => {
            const core = await import('quickjs-emscripten-core');
            return core.newQuickJSWASMModuleFromVariant(import('@jitl/quickjs-wasmfile-release-sync'));
        })().catch((err) => {
            cachedQuickJsModule = undefined;
            throw err;
        });
    }
    return cachedQuickJsModule;
}

function installConsole(vm: QuickJSContext, logs: string[]): void {
    const consoleObj = vm.newObject();
    const methods: readonly ['log' | 'info' | 'warn' | 'error', string][] = [
        ['log', ''],
        ['info', ''],
        ['warn', '[warn] '],
        ['error', '[error] '],
    ];
    for (const [name, prefix] of methods) {
        const fn = vm.newFunction(name, (...fnArgs) => {
            const parts: string[] = [];
            for (const arg of fnArgs) {
                parts.push(formatGuestValue(vm.dump(arg)));
            }
            logs.push(prefix + parts.join(' '));
        });
        vm.setProp(consoleObj, name, fn);
        fn.dispose();
    }
    vm.setProp(vm.global, 'console', consoleObj);
    consoleObj.dispose();
}

function installFs(
    vm: QuickJSContext,
    workingFiles: Map<string, string>,
    dirtyPaths: Set<string>,
    deletedPaths: Set<string>,
): void {
    const fsObj = vm.newObject();

    const readFileSync = vm.newFunction('readFileSync', (pathHandle) => {
        const raw = pathHandle ? vm.getString(pathHandle) : '';
        const norm = normalizePath(raw);
        if (!norm || !workingFiles.has(norm)) {
            throw new Error(`ENOENT: no such file '${raw}'`);
        }
        return vm.newString(workingFiles.get(norm) ?? '');
    });

    const writeFileSync = vm.newFunction('writeFileSync', (pathHandle, contentHandle) => {
        const raw = pathHandle ? vm.getString(pathHandle) : '';
        const norm = normalizePath(raw);
        if (!norm) {
            throw new Error(`EINVAL: invalid path '${raw}'`);
        }
        const content = contentHandle ? vm.getString(contentHandle) : '';
        workingFiles.set(norm, content);
        dirtyPaths.add(norm);
        deletedPaths.delete(norm);
    });

    const readdirSync = vm.newFunction('readdirSync', (dirHandle) => {
        const raw = dirHandle && vm.typeof(dirHandle) === 'string' ? vm.getString(dirHandle) : '';
        const norm = normalizePath(raw);
        if (norm === undefined) {
            throw new Error(`EINVAL: invalid path '${raw}'`);
        }
        const prefix = norm ? `${norm}/` : '';
        const arr = vm.newArray();
        const names = Array.from(workingFiles.keys()).sort();
        let idx = 0;
        for (const name of names) {
            if (!prefix || name.startsWith(prefix)) {
                const str = vm.newString(prefix ? name.slice(prefix.length) : name);
                vm.setProp(arr, idx, str);
                str.dispose();
                idx++;
            }
        }
        return arr;
    });

    const existsSync = vm.newFunction('existsSync', (pathHandle) => {
        const raw = pathHandle ? vm.getString(pathHandle) : '';
        const norm = normalizePath(raw);
        return norm && workingFiles.has(norm) ? vm.true : vm.false;
    });

    const unlinkSync = vm.newFunction('unlinkSync', (pathHandle) => {
        const raw = pathHandle ? vm.getString(pathHandle) : '';
        const norm = normalizePath(raw);
        if (!norm || !workingFiles.has(norm)) {
            throw new Error(`ENOENT: no such file '${raw}'`);
        }
        workingFiles.delete(norm);
        dirtyPaths.delete(norm);
        deletedPaths.add(norm);
    });

    const entries: readonly [string, QuickJSHandle][] = [
        ['readFileSync', readFileSync],
        ['writeFileSync', writeFileSync],
        ['readdirSync', readdirSync],
        ['existsSync', existsSync],
        ['unlinkSync', unlinkSync],
    ];
    for (const [key, handle] of entries) {
        vm.setProp(fsObj, key, handle);
        handle.dispose();
    }

    vm.setProp(vm.global, 'fs', fsObj);
    fsObj.dispose();
}

function installFetch(
    vm: QuickJSContext,
    activeDeferreds: Set<QuickJSDeferredPromise>,
    pendingHostTasks: Set<Promise<void>>,
    fetchProxy: BrowserWorkspaceOptions['fetchProxy'],
    signal: AbortSignal,
): void {
    const rawFetch = vm.newFunction('__hostFetch', (urlHandle, initHandle) => {
        const url = urlHandle ? vm.getString(urlHandle) : '';
        const dumpedInit: unknown = initHandle && vm.typeof(initHandle) === 'object'
            ? vm.dump(initHandle)
            : undefined;
        const init = toHostRequestInit(dumpedInit, signal);
        const deferred = vm.newPromise();
        activeDeferreds.add(deferred);

        const task = runProxiedFetch(url, init, fetchProxy)
            .then(async (res) => {
                const bodyText = await res.text();
                const headersObj: Record<string, string> = {};
                res.headers.forEach((val, key) => {
                    headersObj[key] = val;
                });
                if (!vm.alive || !deferred.alive) {
                    return;
                }
                const payload = JSON.stringify({
                    ok: res.ok,
                    status: res.status,
                    statusText: res.statusText,
                    url: res.url || url,
                    headers: headersObj,
                    bodyText,
                });
                const strHandle = vm.newString(payload);
                deferred.resolve(strHandle);
                strHandle.dispose();
            })
            .catch((err) => {
                if (!vm.alive || !deferred.alive) {
                    return;
                }
                const errHandle = vm.newError(formatError(err));
                deferred.reject(errHandle);
                errHandle.dispose();
            })
            .finally(() => {
                activeDeferreds.delete(deferred);
                pendingHostTasks.delete(task);
            });

        pendingHostTasks.add(task);
        return deferred.handle;
    });

    vm.setProp(vm.global, '__hostFetch', rawFetch);
    rawFetch.dispose();
}

function installBootstrap(vm: QuickJSContext): void {
    const bootstrap = `
        fs.promises = {
            readFile: async (p) => fs.readFileSync(p),
            writeFile: async (p, c) => { fs.writeFileSync(p, c); },
            readdir: async (d) => fs.readdirSync(d),
            rm: async (p) => { fs.unlinkSync(p); },
            unlink: async (p) => { fs.unlinkSync(p); },
        };
        globalThis.fetch = async (url, init) => {
            const raw = JSON.parse(await __hostFetch(String(url), init));
            return {
                ok: raw.ok,
                status: raw.status,
                statusText: raw.statusText,
                url: raw.url,
                headers: raw.headers,
                text: async () => raw.bodyText,
                json: async () => JSON.parse(raw.bodyText),
            };
        };
        globalThis.fetchText = async (url, init) => {
            const res = await fetch(url, init);
            if (!res.ok) {
                throw new Error('HTTP ' + res.status + ' ' + res.statusText);
            }
            return res.text();
        };
    `;
    const res = vm.evalCode(bootstrap, 'bootstrap.js', { type: 'global' });
    if (res.error) {
        const msg = extractErrorMessage(vm, res.error, false);
        res.error.dispose();
        throw new Error(`QuickJS bootstrap failed: ${msg}`);
    }
    res.value.dispose();
}

function evaluateScript(vm: QuickJSContext, code: string) {
    if (/\bawait\b/.test(code)) {
        const check = vm.evalCode(code, 'script.js', { type: 'global', compileOnly: true });
        if (check.error) {
            check.error.dispose();
            return vm.evalCode(`(async () => {\n${code}\n})()`, 'script.js', { type: 'global' });
        }
        check.value.dispose();
    }
    return vm.evalCode(code, 'script.js', { type: 'global' });
}

async function awaitQuickJsResult(
    vm: QuickJSContext,
    handle: QuickJSHandle,
    pendingHostTasks: Set<Promise<void>>,
    deadline: number,
    signal: AbortSignal,
    markAborted: () => void,
): Promise<{ ok: true; value?: string } | { ok: false; error: string }> {
    const drainResult = pumpPendingJobs(vm);
    if (drainResult) {
        return { ok: false, error: drainResult };
    }

    let state = vm.getPromiseState(handle);
    if (state.type === 'fulfilled' && state.notAPromise) {
        const val = formatResultHandle(vm, handle);
        return { ok: true, value: val };
    }

    while (state.type === 'pending') {
        if (Date.now() >= deadline || signal.aborted) {
            markAborted();
            return { ok: false, error: 'Script interrupted (timeout or aborted).' };
        }
        if (pendingHostTasks.size === 0 && !vm.runtime.hasPendingJob()) {
            return { ok: false, error: 'Script returned an unresolved promise.' };
        }
        if (pendingHostTasks.size > 0) {
            const remaining = Math.max(1, deadline - Date.now());
            const timedOut = await waitForAnyTask(pendingHostTasks, remaining, signal);
            if (timedOut) {
                markAborted();
                return { ok: false, error: 'Script interrupted (timeout or aborted).' };
            }
        }
        const jobErr = pumpPendingJobs(vm);
        if (jobErr) {
            return { ok: false, error: jobErr };
        }
        state = vm.getPromiseState(handle);
    }

    if (state.type === 'rejected') {
        const msg = extractErrorMessage(vm, state.error, false);
        state.error.dispose();
        return { ok: false, error: msg };
    }

    const formatted = formatResultHandle(vm, state.value);
    state.value.dispose();
    return { ok: true, value: formatted };
}

function pumpPendingJobs(vm: QuickJSContext): string | undefined {
    while (vm.runtime.hasPendingJob()) {
        const res = vm.runtime.executePendingJobs();
        if (res.error) {
            const msg = extractErrorMessage(res.error.context, res.error, false);
            res.error.dispose();
            return msg;
        }
    }
    return undefined;
}

function waitForAnyTask(
    tasks: Set<Promise<void>>,
    timeoutMs: number,
    signal: AbortSignal,
): Promise<boolean> {
    return new Promise<boolean>((resolve) => {
        let settled = false;
        const finish = (timedOut: boolean) => {
            if (!settled) {
                settled = true;
                clearTimeout(timer);
                signal.removeEventListener('abort', onAbort);
                resolve(timedOut);
            }
        };
        const onAbort = () => finish(true);
        const timer = setTimeout(() => finish(true), timeoutMs);
        signal.addEventListener('abort', onAbort, { once: true });

        Promise.race(Array.from(tasks)).then(
            () => finish(false),
            () => finish(false),
        );
    });
}

async function flushWorkspaceChanges(
    adapter: BrowserWorkspaceAdapter,
    workingFiles: Map<string, string>,
    dirtyPaths: Set<string>,
    deletedPaths: Set<string>,
): Promise<void> {
    if (dirtyPaths.size > 0) {
        const batch: { path: string; content: string; encoding: 'utf8' }[] = [];
        for (const path of dirtyPaths) {
            const content = workingFiles.get(path);
            if (content !== undefined) {
                batch.push({ path, content, encoding: 'utf8' });
            }
        }
        if (batch.length > 0) {
            await adapter.writeFiles(batch);
        }
    }
    for (const path of deletedPaths) {
        await adapter.deleteFile(path);
    }
}

function formatScriptResult(
    ok: boolean,
    logs: string[],
    value: string | undefined,
    error: string | undefined,
    ms: number,
): ToolCallResult {
    const sections: string[] = [];
    if (logs.length > 0) {
        sections.push(logs.join('\n'));
    }
    if (value !== undefined) {
        sections.push(sections.length > 0 ? `=> ${value}` : value);
    }
    if (error) {
        sections.push(`Error: ${error}`);
    }
    const text = sections.join('\n') || (ok ? '(no output)' : 'Script failed.');
    return { ok, text, ms };
}

function formatResultHandle(vm: QuickJSContext, handle: QuickJSHandle): string | undefined {
    if (vm.typeof(handle) === 'undefined') {
        return undefined;
    }
    const dumped: unknown = vm.dump(handle);
    return formatGuestValue(dumped);
}

function formatGuestValue(value: unknown): string {
    if (typeof value === 'string') {
        return value;
    }
    if (value === undefined) {
        return 'undefined';
    }
    try {
        return JSON.stringify(value);
    } catch {
        return String(value);
    }
}

function extractErrorMessage(vm: QuickJSContext, errHandle: QuickJSHandle, timedOut: boolean): string {
    const dumped: unknown = vm.dump(errHandle);
    if (timedOut) {
        return 'Script interrupted (timeout or aborted).';
    }
    if (typeof dumped === 'object' && dumped !== null) {
        const rec = dumped as Record<string, unknown>;
        const name = typeof rec.name === 'string' ? rec.name : 'Error';
        const message = typeof rec.message === 'string' ? rec.message : String(dumped);
        if (name === 'InternalError' && message === 'interrupted') {
            return 'Script interrupted (timeout or aborted).';
        }
        return `${name}: ${message}`;
    }
    return String(dumped);
}

function toHostRequestInit(raw: unknown, signal: AbortSignal): RequestInit {
    const init: RequestInit = { signal };
    if (typeof raw !== 'object' || raw === null) {
        return init;
    }
    const rec = raw as Record<string, unknown>;
    if (typeof rec.method === 'string') {
        init.method = rec.method;
    }
    if (typeof rec.body === 'string') {
        init.body = rec.body;
    }
    if (typeof rec.headers === 'object' && rec.headers !== null) {
        const headers: Record<string, string> = {};
        for (const [k, v] of Object.entries(rec.headers as Record<string, unknown>)) {
            if (typeof v === 'string') {
                headers[k] = v;
            }
        }
        init.headers = headers;
    }
    return init;
}

function runProxiedFetch(
    url: string,
    init: RequestInit,
    fetchProxy: BrowserWorkspaceOptions['fetchProxy'],
): Promise<Response> {
    if (typeof fetchProxy === 'function') {
        return fetchProxy(url, init);
    }
    if (typeof fetchProxy === 'string' && fetchProxy.length > 0) {
        const encoded = encodeURIComponent(url);
        const proxied = fetchProxy.includes('{url}')
            ? fetchProxy.replace('{url}', encoded)
            : `${fetchProxy}${fetchProxy.includes('?') ? '&' : '?'}url=${encoded}`;
        return globalThis.fetch(proxied, init);
    }
    return globalThis.fetch(url, init);
}

function rewriteHtmlAssets(html: string, htmlPath: string, files: Map<string, StoredFile>): string {
    const baseDir = getDirname(htmlPath);
    const resolveAssetUrl = (rawRef: string): string | undefined => {
        if (!isRelativeAssetRef(rawRef)) {
            return undefined;
        }
        const cleanRef = rawRef.split(/[?#]/)[0];
        const resolved = joinNormalizedPath(baseDir, cleanRef);
        const target = resolved ? files.get(resolved) : undefined;
        if (!target) {
            return undefined;
        }
        if (target.mimeType === 'text/css' && target.encoding === 'utf8') {
            const rewrittenCss = rewriteCssUrls(target.content, target.path, files);
            return `data:text/css;base64,${encodeBase64(encodeUtf8(rewrittenCss))}`;
        }
        return toDataUrl(target);
    };

    const withTags = html.replace(
        /(<(?:script|img|link)\b[^>]*?\b(?:src|href)\s*=\s*)(["'])([^"']+)\2/gi,
        (match, prefix: string, quote: string, ref: string) => {
            const dataUrl = resolveAssetUrl(ref);
            return dataUrl ? `${prefix}${quote}${dataUrl}${quote}` : match;
        },
    );

    return withTags.replace(
        /(<style\b[^>]*>)([\s\S]*?)(<\/style>)/gi,
        (_match, open: string, css: string, close: string) => {
            return `${open}${rewriteCssUrls(css, htmlPath, files)}${close}`;
        },
    );
}

function rewriteCssUrls(css: string, cssPath: string, files: Map<string, StoredFile>): string {
    const baseDir = getDirname(cssPath);
    return css.replace(/url\(\s*(["']?)([^"')]+)\1\s*\)/gi, (match, quote: string, ref: string) => {
        if (!isRelativeAssetRef(ref)) {
            return match;
        }
        const cleanRef = ref.split(/[?#]/)[0];
        const resolved = joinNormalizedPath(baseDir, cleanRef);
        const target = resolved ? files.get(resolved) : undefined;
        return target ? `url(${quote}${toDataUrl(target)}${quote})` : match;
    });
}

function toDataUrl(file: StoredFile): string {
    const b64 = file.encoding === 'base64'
        ? file.content
        : encodeBase64(encodeUtf8(file.content));
    return `data:${file.mimeType};base64,${b64}`;
}

function isRelativeAssetRef(ref: string): boolean {
    const trimmed = ref.trim();
    if (!trimmed || trimmed.startsWith('#') || trimmed.startsWith('//')) {
        return false;
    }
    return !/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(trimmed);
}

async function openFileBackend(dbName: string): Promise<FileBackend> {
    if (typeof indexedDB === 'undefined') {
        return makeMemoryBackend();
    }
    try {
        const db = await openIdbDatabase(dbName);
        return makeIdbBackend(db);
    } catch {
        return makeMemoryBackend();
    }
}

function openIdbDatabase(dbName: string): Promise<IDBDatabase> {
    return new Promise((resolve, reject) => {
        const req = indexedDB.open(dbName, 1);
        req.onupgradeneeded = () => {
            const db = req.result;
            if (!db.objectStoreNames.contains(STORE_NAME)) {
                db.createObjectStore(STORE_NAME, { keyPath: 'path' });
            }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB.'));
    });
}

function makeIdbBackend(db: IDBDatabase): FileBackend {
    return {
        getAll: () => runIdbRequest<StoredFile[]>(
            db.transaction(STORE_NAME, 'readonly').objectStore(STORE_NAME).getAll(),
        ),
        get: (path) => runIdbRequest<StoredFile | undefined>(
            db.transaction(STORE_NAME, 'readonly').objectStore(STORE_NAME).get(path),
        ),
        put: async (file) => {
            await runIdbRequest(
                db.transaction(STORE_NAME, 'readwrite').objectStore(STORE_NAME).put(file),
            );
        },
        delete: async (path) => {
            await runIdbRequest(
                db.transaction(STORE_NAME, 'readwrite').objectStore(STORE_NAME).delete(path),
            );
        },
        close: () => db.close(),
    };
}

function runIdbRequest<T>(request: IDBRequest<T>): Promise<T> {
    return new Promise((resolve, reject) => {
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error ?? new Error('IndexedDB request failed.'));
    });
}

function makeMemoryBackend(): FileBackend {
    const store = new Map<string, StoredFile>();
    return {
        getAll: async () => Array.from(store.values()),
        get: async (path) => store.get(path),
        put: async (file) => {
            store.set(file.path, file);
        },
        delete: async (path) => {
            store.delete(path);
        },
        close: () => {
            // No-op for in-memory fallback.
        },
    };
}

function makeStoredFile(path: string, content: string, encoding: 'utf8' | 'base64'): StoredFile {
    const size = encoding === 'base64'
        ? computeBase64ByteLength(content)
        : encodeUtf8(content).byteLength;
    return {
        path,
        content,
        encoding,
        mimeType: guessMimeType(path),
        size,
        updatedAt: Date.now(),
    };
}

function makeStoredFileFromBytes(path: string, bytes: Uint8Array, mimeType: string): StoredFile {
    const isText = isTextMimeType(mimeType);
    return {
        path,
        content: isText ? new TextDecoder().decode(bytes) : encodeBase64(bytes),
        encoding: isText ? 'utf8' : 'base64',
        mimeType,
        size: bytes.byteLength,
        updatedAt: Date.now(),
    };
}

function toFileEntry(file: StoredFile): WorkspaceFileEntry {
    return {
        path: file.path,
        size: file.size,
        mimeType: file.mimeType,
        updatedAt: file.updatedAt,
    };
}

async function readBrowserFileBytes(file: File): Promise<Uint8Array> {
    if (typeof file.arrayBuffer === 'function') {
        return new Uint8Array(await file.arrayBuffer());
    }
    if (typeof FileReader !== 'undefined') {
        return new Promise<Uint8Array>((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => {
                if (reader.result instanceof ArrayBuffer) {
                    resolve(new Uint8Array(reader.result));
                } else {
                    reject(new Error(`Unable to read file "${file.name}" as ArrayBuffer.`));
                }
            };
            reader.onerror = () => reject(reader.error ?? new Error(`Failed to read file "${file.name}".`));
            reader.readAsArrayBuffer(file);
        });
    }
    const buf = await new Response(file).arrayBuffer();
    return new Uint8Array(buf);
}

function normalizePath(raw: string): string | undefined {
    const parts = raw.replace(/\\/g, '/').split('/');
    const stack: string[] = [];
    for (const part of parts) {
        if (!part || part === '.') {
            continue;
        }
        if (part === '..') {
            if (stack.length === 0) {
                return undefined;
            }
            stack.pop();
        } else {
            stack.push(part);
        }
    }
    return stack.join('/');
}

function getDirname(path: string): string {
    const idx = path.lastIndexOf('/');
    return idx >= 0 ? path.slice(0, idx) : '';
}

function joinNormalizedPath(dir: string, rel: string): string | undefined {
    return normalizePath(dir ? `${dir}/${rel}` : rel);
}

function encodeUtf8(text: string): Uint8Array<ArrayBuffer> {
    const encoded = new TextEncoder().encode(text);
    const buf = new ArrayBuffer(encoded.byteLength);
    const out = new Uint8Array(buf);
    out.set(encoded);
    return out;
}

function encodeBase64(bytes: Uint8Array): string {
    let binary = '';
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
        const slice = bytes.subarray(i, i + chunkSize);
        binary += String.fromCharCode(...slice);
    }
    return btoa(binary);
}

function decodeBase64(base64: string): Uint8Array<ArrayBuffer> {
    const binary = atob(base64);
    const buf = new ArrayBuffer(binary.length);
    const bytes = new Uint8Array(buf);
    for (let i = 0; i < binary.length; i++) {
        bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
}

function computeBase64ByteLength(base64: string): number {
    const cleaned = base64.replace(/\s+/g, '');
    const padding = cleaned.endsWith('==') ? 2 : cleaned.endsWith('=') ? 1 : 0;
    return Math.max(0, Math.floor((cleaned.length * 3) / 4) - padding);
}

const MIME_BY_EXT: Record<string, string> = {
    html: 'text/html',
    htm: 'text/html',
    css: 'text/css',
    js: 'text/javascript',
    mjs: 'text/javascript',
    ts: 'text/typescript',
    tsx: 'text/typescript',
    json: 'application/json',
    txt: 'text/plain',
    md: 'text/markdown',
    csv: 'text/csv',
    xml: 'application/xml',
    svg: 'image/svg+xml',
    png: 'image/png',
    jpg: 'image/jpeg',
    jpeg: 'image/jpeg',
    gif: 'image/gif',
    webp: 'image/webp',
    ico: 'image/x-icon',
    wasm: 'application/wasm',
    pdf: 'application/pdf',
};

function guessMimeType(path: string): string {
    const dot = path.lastIndexOf('.');
    const ext = dot >= 0 ? path.slice(dot + 1).toLowerCase() : '';
    return MIME_BY_EXT[ext] ?? 'application/octet-stream';
}

function isTextMimeType(mimeType: string): boolean {
    return mimeType.startsWith('text/')
        || mimeType === 'application/json'
        || mimeType === 'application/xml'
        || mimeType === 'image/svg+xml';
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

function parsePositiveNumber(value: unknown, fallback: number): number {
    if (typeof value === 'number' && Number.isFinite(value) && value > 0) {
        return value;
    }
    return fallback;
}

function formatError(err: unknown): string {
    if (err instanceof Error) {
        return err.message;
    }
    return String(err);
}

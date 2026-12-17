import { execFile, spawn } from 'node:child_process';
import { mkdir, mkdtemp, readdir, readFile, rm, stat, unlink, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';

import type { RemoteScriptResult, WorkspaceFileEntry, WorkspaceSearchHit } from 'agentic-react-chat';

import { getDisconnectSignal, getUrl, readJson, type Router, sendJson, serveFile } from './http.js';

/** Options for `addWorkspaceRoutes`. */
export interface WorkspaceRouteOptions {
    /** Folder of requests that name no working folder. */
    defaultFolder: string;
    /** Path of the routes (default: `/api/agent`, as in Strataq's server). */
    basePath?: string;
}

/** Folders that listings and searches skip. */
const SKIP_DIRS = new Set(['.git', 'node_modules', 'dist', 'build', 'target', '.next', '__pycache__']);
const MAX_LIST_ENTRIES = 2000;
const MAX_SEARCH_HITS = 200;
const MAX_SEARCH_FILE_BYTES = 512 * 1024;
const MAX_READ_FILE_BYTES = 16 * 1024 * 1024;
const MAX_SCRIPT_OUTPUT_BYTES = 2 * 1024 * 1024;

type ReadResult = { content: string; encoding?: 'utf8' | 'base64'; error?: string };
type WriteItem = { path: string; content: string; encoding?: 'utf8' | 'base64' };

/** Adds the routes that `makeRemoteWorkspacePlugin` calls under its `baseUrl`, with the same paths
 *  and bodies as Strataq's server (plus `/branch`, which it lacks), serving real folders of this
 *  computer. Relative paths resolve in the request's working folder; absolute paths are allowed,
 *  since the agents that use these routes can already run any command. So check that requests
 *  come from a trusted page first. */
export function addWorkspaceRoutes(router: Router, options: WorkspaceRouteOptions): void {
    const base = options.basePath ?? '/api/agent';

    router.add('POST', `${base}/list-files`, async (req, res) => {
        const body = await readJson<{ workingFolder?: string; prefix?: string }>(req);
        const root = getFolder(body.workingFolder);
        const prefix = (body.prefix ?? '').replace(/\\/g, '/').replace(/^\/+/, '');
        const files: WorkspaceFileEntry[] = [];
        for await (const file of walkFiles(root)) {
            if (file.path.startsWith(prefix)) {
                files.push({ path: file.path, size: file.size, updatedAt: file.updatedAt });
            }
            if (files.length >= MAX_LIST_ENTRIES) {
                break;
            }
        }
        sendJson(res, 200, files);
    });

    router.add('POST', `${base}/read-files`, async (req, res) => {
        const body = await readJson<{ workingFolder?: string; paths?: unknown }>(req);
        if (!Array.isArray(body.paths) || !body.paths.every(item => typeof item === 'string')) {
            throw new RangeError('paths must be an array of strings.');
        }
        const files: Record<string, ReadResult> = {};
        for (const file of body.paths as string[]) {
            files[file] = await readWorkspaceFile(resolvePath(body.workingFolder, file))
                .catch(error => ({ content: '', error: (error as Error).message }));
        }
        sendJson(res, 200, files);
    });

    router.add('POST', `${base}/write-files`, async (req, res) => {
        const body = await readJson<{ workingFolder?: string; files?: WriteItem[] }>(req);
        if (!Array.isArray(body.files)
            || !body.files.every(file => typeof file?.path === 'string' && typeof file.content === 'string')) {
            throw new RangeError('files must be an array of { path, content }.');
        }
        const results: Record<string, { ok: boolean; error?: string }> = {};
        for (const file of body.files) {
            const full = resolvePath(body.workingFolder, file.path);
            try {
                await mkdir(path.dirname(full), { recursive: true });
                await writeFile(full, file.encoding === 'base64' ? Buffer.from(file.content, 'base64') : file.content);
                results[file.path] = { ok: true };
            } catch (error) {
                results[file.path] = { ok: false, error: (error as Error).message };
            }
        }
        sendJson(res, 200, results);
    });

    router.add('POST', `${base}/delete-file`, async (req, res) => {
        const body = await readJson<{ workingFolder?: string; path?: string }>(req);
        await unlink(resolvePath(body.workingFolder, requireString(body.path, 'path')));
        sendJson(res, 200, { ok: true });
    });

    router.add('POST', `${base}/search`, async (req, res) => {
        const body = await readJson<{ workingFolder?: string; query?: string }>(req);
        const query = (body.query ?? '').trim();
        sendJson(res, 200, query ? await searchFolder(getFolder(body.workingFolder), query) : []);
    });

    router.add('GET', `${base}/file`, async (req, res) => {
        const params = getUrl(req).searchParams;
        const file = requireString(params.get('path'), 'path');
        await serveFile(res, resolvePath(params.get('folder') ?? undefined, file));
    });

    router.add('POST', `${base}/branch`, async (req, res) => {
        const body = await readJson<{ workingFolder?: string }>(req);
        sendJson(res, 200, { branch: await getGitBranch(getFolder(body.workingFolder)) });
    });

    router.add('POST', `${base}/run-script`, async (req, res) => {
        const body = await readJson<{ code?: string; language?: 'js' | 'ts'; workingFolder?: string;
            timeoutMs?: number }>(req);
        const code = requireString(body.code?.trim() && body.code, 'code');
        const timeoutMs = Math.min(Math.max(1000, body.timeoutMs ?? 30_000), 300_000);
        sendJson(res, 200, await runNodeScript(code, body.language === 'ts' ? 'mts' : 'mjs',
            getFolder(body.workingFolder), timeoutMs, getDisconnectSignal(res)));
    });

    // Every route finds its folder the same way, so a file the agent saves is where a preview looks
    function getFolder(folder: string | undefined): string {
        return path.resolve(folder?.trim() ? folder : options.defaultFolder);
    }

    function resolvePath(folder: string | undefined, target: string): string {
        return path.resolve(getFolder(folder), target);
    }
}

/** Gets the git branch checked out in `folder`, or `undefined` if it isn't in a repository or has
 *  no branch checked out. */
async function getGitBranch(folder: string): Promise<string | undefined> {
    const result = await promisify(execFile)('git', ['branch', '--show-current'], { cwd: folder, timeout: 5000 })
        .catch(() => undefined);
    return result?.stdout.trim() || undefined;
}

/** Reads a file as UTF-8, or as base64 if it looks binary (has a zero byte near the start). */
async function readWorkspaceFile(file: string): Promise<ReadResult> {
    const info = await stat(file);
    if (!info.isFile()) {
        throw new Error('Path is not a regular file.');
    }
    if (info.size > MAX_READ_FILE_BYTES) {
        throw new Error(`File exceeds ${MAX_READ_FILE_BYTES >> 20} MiB limit.`);
    }
    const raw = await readFile(file);
    return raw.subarray(0, 8000).includes(0)
        ? { content: raw.toString('base64'), encoding: 'base64' }
        : { content: raw.toString('utf8'), encoding: 'utf8' };
}

/** Finds `query` (ignoring case) in the paths and text files under `root`. */
async function searchFolder(root: string, query: string): Promise<WorkspaceSearchHit[]> {
    const hits: WorkspaceSearchHit[] = [];
    const needle = query.toLowerCase();
    for await (const file of walkFiles(root)) {
        if (file.path.toLowerCase().includes(needle)) {
            hits.push({ path: file.path, line: 1, preview: file.path });
        }
        const raw = file.size <= MAX_SEARCH_FILE_BYTES ? await readFile(file.full).catch(() => undefined) : undefined;
        if (raw && !raw.subarray(0, 4000).includes(0)) {
            const lines = raw.toString('utf8').split(/\r?\n/);
            for (let i = 0; i < lines.length && hits.length < MAX_SEARCH_HITS; i++) {
                const column = lines[i].toLowerCase().indexOf(needle);
                if (column >= 0) {
                    hits.push({ path: file.path, line: i + 1, column: column + 1,
                        preview: lines[i].trim().slice(0, 180) });
                }
            }
        }
        if (hits.length >= MAX_SEARCH_HITS) {
            break;
        }
    }
    return hits;
}

/** Yields the files under `root` (skipping `SKIP_DIRS`), with paths relative to `root` and
 *  separated by `/`. */
async function* walkFiles(root: string, dir = root): AsyncGenerator<{ path: string; full: string; size: number;
    updatedAt: number }> {
    const entries = await readdir(dir, { withFileTypes: true }).catch(() => []);
    for (const entry of entries) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
            if (!SKIP_DIRS.has(entry.name)) {
                yield* walkFiles(root, full);
            }
        } else {
            const info = await stat(full).catch(() => undefined);
            if (info?.isFile()) {
                yield { path: path.relative(root, full).replace(/\\/g, '/'), full, size: info.size,
                    updatedAt: info.mtimeMs };
            }
        }
    }
}

/** Runs `code` with this server's Node in `cwd`, stopping it after `timeoutMs` or when `signal`
 *  aborts. */
async function runNodeScript(code: string, ext: 'mjs' | 'mts', cwd: string, timeoutMs: number,
    signal: AbortSignal): Promise<RemoteScriptResult> {
    const started = Date.now();
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'arc-demo-script-'));
    const scriptPath = path.join(tmpDir, `script.${ext}`);
    await writeFile(scriptPath, code, 'utf8');
    try {
        return await new Promise(resolve => {
            const child = spawn(process.execPath, [scriptPath], { cwd, stdio: ['ignore', 'pipe', 'pipe'] });
            const stdout = makeCappedCollector(MAX_SCRIPT_OUTPUT_BYTES);
            const stderr = makeCappedCollector(MAX_SCRIPT_OUTPUT_BYTES);
            let stopReason: string | undefined;
            const timer = setTimeout(() => stop(`Timed out after ${timeoutMs} ms.`), timeoutMs);
            signal.addEventListener('abort', () => stop('Cancelled.'), { once: true });
            child.stdout.on('data', stdout.push);
            child.stderr.on('data', stderr.push);
            child.on('error', error => finish(null, error.message));
            child.on('close', exitCode => finish(exitCode, stopReason));

            function stop(reason: string) {
                stopReason = reason;
                child.kill();
                setTimeout(() => child.kill('SIGKILL'), 2000).unref();
            }

            function finish(exitCode: number | null, error: string | undefined) {
                clearTimeout(timer);
                const ok = exitCode === 0 && !error;
                const errText = stderr.finish();
                resolve({
                    ok,
                    stdout: stdout.finish() || undefined,
                    stderr: errText || undefined,
                    error: error ?? (!ok && !errText ? `Exited with code ${exitCode}` : undefined),
                    ms: Date.now() - started,
                });
            }
        });
    } finally {
        await rm(tmpDir, { recursive: true, force: true }).catch(() => {});
    }
}

function makeCappedCollector(limitBytes: number) {
    const chunks: Buffer[] = [];
    let bytes = 0;
    let truncated = false;
    return {
        push(chunk: Buffer) {
            const kept = chunk.subarray(0, limitBytes - bytes);
            truncated ||= kept.length < chunk.length;
            bytes += kept.length;
            if (kept.length) {
                chunks.push(kept);
            }
        },
        finish() {
            const text = Buffer.concat(chunks).toString('utf8').trimEnd();
            return truncated ? `${text}\n[output truncated after ${limitBytes >> 20} MiB]` : text;
        },
    };
}

function requireString(value: unknown, name: string): string {
    if (typeof value !== 'string' || !value) {
        throw new RangeError(`${name} is required.`);
    }
    return value;
}

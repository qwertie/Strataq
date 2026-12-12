import { spawn } from 'node:child_process';
import { lookup } from 'node:dns/promises';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readdir, readFile, rm, stat, unlink, writeFile } from 'node:fs/promises';
import { type IncomingMessage } from 'node:http';
import { isIP } from 'node:net';
import os from 'node:os';
import path from 'node:path';

import { type McpHub } from '../mcp/hub.ts';
import { getDisconnectSignal, HttpError, readJson, type Router, sendJson, serveFile } from './http.ts';

/** Subset of `McpHub` required by the agent and MCP HTTP routes. */
export type AgentMcpHost = Pick<McpHub, 'getTools' | 'call'>;

const AGENT_ACCESS_DENIED = 'Server-side agent access is off. Start Strataq with --grant-agent-access (or use '
    + 'Run-on-Windows.cmd / Run-on-Linux.sh) to run scripts and edit folders on this computer.';

const SKIP_DIRS = new Set(['.git', 'node_modules', 'dist', 'build', 'target', '.next', '__pycache__']);
const FORBIDDEN_PROXY_HEADERS = new Set(['host', 'connection', 'content-length', 'transfer-encoding', 'keep-alive',
    'upgrade']);
const MAX_SEARCH_HITS = 200;
const MAX_SEARCH_FILE_BYTES = 512 * 1024;
const MAX_LIST_ENTRIES = 2000;
const MAX_READ_FILE_BYTES = 16 * 1024 * 1024;
const MAX_PROXY_RESPONSE_BYTES = 16 * 1024 * 1024;
const MAX_PROXY_REDIRECTS = 5;
const MAX_SCRIPT_OUTPUT_BYTES = 2 * 1024 * 1024;

/** Registers `/api/agent/*` and `/api/mcp/*` routes for `agentic-react-chat`'s Web and App modes. Scripts sent
 *  without a working folder run in `workFolder`. */
export function addAgentRoutes(router: Router, mcp: AgentMcpHost, grantAgentAccess: boolean,
    requireLocalHost: (req: IncomingMessage, message: string) => void, workFolder: string) {
    const requireAgent = (req: IncomingMessage) => {
        requireLocalHost(req, AGENT_ACCESS_DENIED);
        if (!grantAgentAccess)
            throw new HttpError(403, AGENT_ACCESS_DENIED);
    };

    // Web-mode CORS fetch proxy: safe to allow without --grant-agent-access, with SSRF guard
    router.add('POST', '/api/agent/fetch', async (req, res) => {
        requireLocalHost(req, 'The web fetch proxy can be used only on this computer.');
        const body = await readJson<{ url?: string; method?: string; headers?: Record<string, string>;
            body?: string }>(req);
        if (!body.url || typeof body.url !== 'string')
            throw new RangeError('A target url is required.');
        const target = validateProxyUrl(body.url);
        const method = typeof body.method === 'string' && body.method.trim() ? body.method.trim().toUpperCase() : 'GET';
        const signal = getDisconnectSignal(res);
        const upstream = await fetchPublicUrl(target, method, filterProxyHeaders(body.headers), body.body, signal);
        const buf = await readCappedBody(upstream, MAX_PROXY_RESPONSE_BYTES);
        res.writeHead(upstream.status, {
            'Content-Type': upstream.headers.get('content-type') ?? 'application/octet-stream',
        });
        res.end(buf);
    });

    router.add('POST', '/api/agent/list-files', async (req, res) => {
        requireAgent(req);
        const body = await readJson<{ workingFolder?: string; prefix?: string }>(req);
        const root = requireFolder(body.workingFolder);
        let files: { path: string; size: number; updatedAt: number }[];
        if (body.prefix) {
            const rawPrefix = body.prefix.replace(/\\/g, '/').replace(/^\/+/, '');
            const resolved = path.resolve(root, rawPrefix);
            const rel = path.relative(root, resolved);
            if (rel === '..' || rel.startsWith(`..${path.sep}`) || path.isAbsolute(rel))
                throw new HttpError(403, 'prefix must stay inside workingFolder.');
            const info = await stat(resolved).catch(() => undefined);
            files = info?.isDirectory()
                ? await collectFiles(root, resolved)
                : await collectFiles(root, path.dirname(resolved), rawPrefix);
        } else {
            files = await collectFiles(root, root);
        }
        sendJson(res, 200, files);
    });

    router.add('POST', '/api/agent/read-files', async (req, res) => {
        requireAgent(req);
        const body = await readJson<{ workingFolder?: string; paths?: string[] }>(req);
        if (!Array.isArray(body.paths) || !body.paths.every(p => typeof p === 'string'))
            throw new RangeError('paths must be an array of strings.');
        const root = body.workingFolder ? path.resolve(body.workingFolder) : undefined;
        const files: Record<string, { content: string; encoding?: 'utf8' | 'base64'; error?: string }> = {};
        for (const p of body.paths) {
            const full = resolvePath(root, p);
            try {
                const info = await stat(full);
                if (!info.isFile())
                    throw new Error('Path is not a regular file.');
                if (info.size > MAX_READ_FILE_BYTES)
                    throw new Error(`File exceeds ${MAX_READ_FILE_BYTES >> 20} MiB limit.`);
                const raw = await readFile(full);
                const isBinary = raw.subarray(0, 8000).includes(0);
                files[p] = isBinary
                    ? { content: raw.toString('base64'), encoding: 'base64' }
                    : { content: raw.toString('utf8'), encoding: 'utf8' };
            } catch (e) {
                files[p] = { content: '', error: (e as Error).message };
            }
        }
        sendJson(res, 200, files);
    });

    router.add('POST', '/api/agent/write-files', async (req, res) => {
        requireAgent(req);
        const body = await readJson<{ workingFolder?: string;
            files?: { path: string; content: string; encoding?: 'utf8' | 'base64' }[] }>(req);
        if (!Array.isArray(body.files))
            throw new RangeError('files must be an array.');
        const root = body.workingFolder ? path.resolve(body.workingFolder) : undefined;
        const results: Record<string, { ok: boolean; error?: string }> = {};
        for (const f of body.files) {
            if (!f || typeof f.path !== 'string' || typeof f.content !== 'string')
                throw new RangeError('Each file entry must have string path and content.');
            const full = resolvePath(root, f.path);
            try {
                await mkdir(path.dirname(full), { recursive: true });
                const data = f.encoding === 'base64' ? Buffer.from(f.content, 'base64') : f.content;
                await writeFile(full, data);
                results[f.path] = { ok: true };
            } catch (e) {
                results[f.path] = { ok: false, error: (e as Error).message };
            }
        }
        sendJson(res, 200, results);
    });

    router.add('POST', '/api/agent/delete-file', async (req, res) => {
        requireAgent(req);
        const body = await readJson<{ workingFolder?: string; path?: string }>(req);
        if (!body.path || typeof body.path !== 'string')
            throw new RangeError('path is required.');
        const full = resolvePath(body.workingFolder ? path.resolve(body.workingFolder) : undefined, body.path);
        await unlink(full);
        sendJson(res, 200, { ok: true });
    });

    router.add('POST', '/api/agent/run-script', async (req, res) => {
        requireAgent(req);
        const body = await readJson<{ code?: string; language?: 'js' | 'ts'; workingFolder?: string;
            timeoutMs?: number }>(req);
        if (typeof body.code !== 'string' || !body.code.trim())
            throw new RangeError('code must be a non-empty string.');
        const cwd = path.resolve(body.workingFolder || workFolder);
        const timeoutMs = Math.min(Math.max(1000, body.timeoutMs ?? 30_000), 300_000);
        const signal = getDisconnectSignal(res);
        const result = await runNodeScript(body.code, body.language === 'ts' ? 'mts' : 'mjs', cwd, timeoutMs, signal);
        sendJson(res, 200, result);
    });

    router.add('POST', '/api/agent/search', async (req, res) => {
        requireAgent(req);
        const body = await readJson<{ workingFolder?: string; query?: string }>(req);
        const root = requireFolder(body.workingFolder);
        const query = (body.query ?? '').trim();
        const hits = query ? await searchFolder(root, query) : [];
        sendJson(res, 200, hits);
    });

    router.add('GET', '/api/agent/file', async (req, res) => {
        requireAgent(req);
        const url = new URL(req.url ?? '/', 'http://x');
        const folder = url.searchParams.get('folder') ?? undefined;
        const filePath = url.searchParams.get('path') ?? '';
        if (!filePath)
            throw new RangeError('path query parameter is required.');
        const full = resolvePath(folder ? path.resolve(folder) : undefined, filePath);
        const info = await stat(full).catch(() => undefined);
        if (!info?.isFile() || !serveFile(res, full))
            throw new HttpError(404, `File not found: ${filePath}`);
    });

    router.add('POST', '/api/agent/open-vscode', async (req, res) => {
        requireAgent(req);
        const body = await readJson<{ workingFolder?: string; path?: string; line?: number }>(req);
        if (!body.path || typeof body.path !== 'string')
            throw new RangeError('path is required.');
        const full = validateExternalPath(
            resolvePath(body.workingFolder ? path.resolve(body.workingFolder) : undefined, body.path),
        );
        const line = typeof body.line === 'number' && Number.isInteger(body.line) && body.line > 0
            ? body.line : undefined;
        const target = line ? `${full}:${line}` : full;
        const command = process.platform === 'win32' ? resolveVsCodeCommandWin() : 'code';
        launchDetached(command, ['-g', target]);
        sendJson(res, 200, { ok: true, fullPath: full });
    });

    router.add('POST', '/api/agent/reveal-file', async (req, res) => {
        requireAgent(req);
        const body = await readJson<{ workingFolder?: string; path?: string }>(req);
        if (!body.path || typeof body.path !== 'string')
            throw new RangeError('path is required.');
        const full = validateExternalPath(
            resolvePath(body.workingFolder ? path.resolve(body.workingFolder) : undefined, body.path),
        );
        if (process.platform === 'win32')
            // explorer.exe parses `/select,"<path>"` directly; shell stays off so metacharacters cannot execute
            launchDetached('explorer.exe', [`/select,"${full}"`], true);
        else if (process.platform === 'darwin')
            launchDetached('open', ['-R', full]);
        else
            launchDetached('xdg-open', [path.dirname(full)]);
        sendJson(res, 200, { ok: true, fullPath: full });
    });

    router.add('POST', '/api/mcp/tools', async (req, res) => {
        requireLocalHost(req, 'MCP tools can be listed only on this computer.');
        const body = await readJson<{ servers?: unknown }>(req);
        const servers = Array.isArray(body.servers)
            ? body.servers.filter((s): s is string => typeof s === 'string') : [];
        const tools = await mcp.getTools(servers);
        sendJson(res, 200, { tools });
    });

    router.add('POST', '/api/mcp/call', async (req, res) => {
        requireLocalHost(req, 'MCP tools can be called only on this computer.');
        const body = await readJson<{ name?: string; arguments?: Record<string, unknown> }>(req);
        if (!body.name || typeof body.name !== 'string')
            throw new RangeError('Tool name is required.');
        const outcome = await mcp.call(body.name, body.arguments ?? {}, getDisconnectSignal(res));
        sendJson(res, 200, outcome);
    });
}

/** Validates a URL for the Web-mode fetch proxy, allowing only public http/https URLs. */
export function validateProxyUrl(raw: string): URL {
    const parsed = new URL(raw);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:')
        throw new RangeError('Only http and https URLs are allowed.');
    const host = parsed.hostname.replace(/^\[|\]$/g, '').replace(/\.+$/, '').toLowerCase();
    if (!host || host === 'localhost' || host.endsWith('.localhost') || host.endsWith('.local') || isBlockedIp(host))
        throw new HttpError(403, 'Fetching loopback or private-network addresses is blocked.');
    return parsed;
}

/** Returns true if `ip` is a loopback, private, link-local, unspecified, CGNAT, multicast, or reserved address. */
export function isBlockedIp(ip: string): boolean {
    const kind = isIP(ip);
    if (kind === 4)
        return isBlockedIpv4(ip);
    if (kind === 6)
        return isBlockedIpv6(ip);
    return false;
}

function isBlockedIpv4(ip: string): boolean {
    const [a, b] = ip.split('.').map(Number);
    return a === 0 || a === 10 || a === 127 || (a === 169 && b === 254)
        || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168)
        || (a === 100 && b >= 64 && b <= 127) || a >= 224;
}

function isBlockedIpv6(ip: string): boolean {
    const groups = parseIpv6Groups(ip);
    if (!groups)
        return true;
    const allZero = groups.every(g => g === 0);
    if (allZero)
        return true;
    // ::1 (loopback)
    if (groups.slice(0, 7).every(g => g === 0) && groups[7] === 1)
        return true;
    // ::ffff:0:0/96 (IPv4-mapped) and 64:ff9b::/96 (NAT64)
    const isV4Mapped = groups.slice(0, 5).every(g => g === 0) && groups[5] === 0xffff;
    const isNat64 = groups[0] === 0x0064 && groups[1] === 0xff9b && groups.slice(2, 6).every(g => g === 0);
    if (isV4Mapped || isNat64)
        return isBlockedIpv4(`${groups[6] >> 8}.${groups[6] & 0xff}.${groups[7] >> 8}.${groups[7] & 0xff}`);
    // Deprecated IPv4-compatible ::/96
    if (groups.slice(0, 6).every(g => g === 0))
        return true;
    const first = groups[0];
    // fc00::/7 (ULA), fe80::/10 (link-local), fec0::/10 (site-local), ff00::/8 (multicast), 100::/64 (discard)
    return (first & 0xfe00) === 0xfc00 || (first & 0xffc0) === 0xfe80 || (first & 0xffc0) === 0xfec0
        || (first & 0xff00) === 0xff00 || (first === 0x0100 && groups.slice(1, 4).every(g => g === 0));
}

function parseIpv6Groups(raw: string): number[] | undefined {
    const clean = raw.split('%')[0].toLowerCase();
    // Convert dotted-quad IPv4 suffix (e.g. ::ffff:127.0.0.1) into two hex groups
    let normalized = clean;
    const lastColon = clean.lastIndexOf(':');
    if (lastColon >= 0 && clean.slice(lastColon + 1).includes('.')) {
        const octets = clean.slice(lastColon + 1).split('.').map(Number);
        if (octets.length !== 4 || octets.some(o => !Number.isInteger(o) || o < 0 || o > 255))
            return undefined;
        const hi = ((octets[0] << 8) | octets[1]).toString(16);
        const lo = ((octets[2] << 8) | octets[3]).toString(16);
        normalized = `${clean.slice(0, lastColon + 1)}${hi}:${lo}`;
    }
    const halves = normalized.split('::');
    if (halves.length > 2)
        return undefined;
    const left = halves[0] ? halves[0].split(':').map(h => parseInt(h, 16)) : [];
    const right = halves[1] ? halves[1].split(':').map(h => parseInt(h, 16)) : [];
    const missing = halves.length === 2 ? 8 - (left.length + right.length) : 0;
    if (missing < 0 || (halves.length === 1 && left.length !== 8))
        return undefined;
    const groups = [...left, ...Array<number>(missing).fill(0), ...right];
    return groups.length === 8 && groups.every(g => Number.isInteger(g) && g >= 0 && g <= 0xffff) ? groups : undefined;
}

async function assertPublicDns(url: URL) {
    const host = url.hostname.replace(/^\[|\]$/g, '');
    if (isIP(host) !== 0)
        return;
    const records = await lookup(host, { all: true });
    for (const rec of records) {
        if (isBlockedIp(rec.address))
            throw new HttpError(403, 'Fetching loopback or private-network addresses is blocked.');
    }
}

async function fetchPublicUrl(target: URL, method: string, headers: Record<string, string>,
    body: string | undefined, signal: AbortSignal): Promise<Response> {
    let currentUrl = target;
    let currentMethod = method;
    let currentHeaders = headers;
    let currentBody = body;

    for (let hop = 0; hop <= MAX_PROXY_REDIRECTS; hop++) {
        await assertPublicDns(currentUrl);
        const sendBody = currentMethod !== 'GET' && currentMethod !== 'HEAD' ? currentBody : undefined;
        const res = await fetch(currentUrl, {
            method: currentMethod,
            headers: currentHeaders,
            body: sendBody,
            redirect: 'manual',
            signal,
        });
        const location = res.headers.get('location');
        if (res.status < 300 || res.status >= 400 || !location)
            return res;
        if (hop === MAX_PROXY_REDIRECTS)
            throw new HttpError(502, 'Too many redirects.');
        const nextUrl = validateProxyUrl(new URL(location, currentUrl).toString());
        if (nextUrl.origin !== currentUrl.origin) {
            currentHeaders = { ...currentHeaders };
            delete currentHeaders.authorization;
            delete currentHeaders.cookie;
        }
        if (res.status === 303 || ((res.status === 301 || res.status === 302) && currentMethod === 'POST')) {
            currentMethod = 'GET';
            currentBody = undefined;
        }
        currentUrl = nextUrl;
    }
    throw new HttpError(502, 'Too many redirects.');
}

function filterProxyHeaders(raw?: Record<string, string>): Record<string, string> {
    const out: Record<string, string> = {};
    if (!raw || typeof raw !== 'object')
        return out;
    for (const [k, v] of Object.entries(raw)) {
        if (typeof v === 'string' && !FORBIDDEN_PROXY_HEADERS.has(k.toLowerCase()))
            out[k.toLowerCase()] = v;
    }
    return out;
}

async function readCappedBody(res: Response, limitBytes: number): Promise<Buffer> {
    const contentLength = Number(res.headers.get('content-length'));
    if (Number.isFinite(contentLength) && contentLength > limitBytes) {
        await res.body?.cancel().catch(() => {});
        throw new HttpError(413, `Upstream response exceeds ${limitBytes >> 20} MiB limit.`);
    }
    if (!res.body)
        return Buffer.alloc(0);
    const reader = res.body.getReader();
    const chunks: Buffer[] = [];
    let total = 0;
    for (;;) {
        const { done, value } = await reader.read();
        if (done)
            break;
        total += value.byteLength;
        if (total > limitBytes) {
            await reader.cancel().catch(() => {});
            throw new HttpError(413, `Upstream response exceeds ${limitBytes >> 20} MiB limit.`);
        }
        chunks.push(Buffer.from(value));
    }
    return Buffer.concat(chunks);
}

function requireFolder(folder?: string): string {
    if (!folder || !folder.trim())
        throw new RangeError('A workingFolder is required.');
    return path.resolve(folder);
}

function resolvePath(root: string | undefined, target: string): string {
    if (path.isAbsolute(target))
        return path.normalize(target);
    if (!root)
        throw new RangeError('A workingFolder is required for relative paths.');
    return path.resolve(root, target);
}

function validateExternalPath(full: string): string {
    if (/[\0\r\n"]/.test(full))
        throw new RangeError('File path contains unsupported control or quote characters.');
    return full;
}

function resolveVsCodeCommandWin(): string {
    const pathDirs = (process.env.PATH ?? '').split(path.delimiter).filter(Boolean);
    for (const dir of pathDirs) {
        const direct = path.join(dir, 'code.exe');
        if (existsSync(direct))
            return direct;
        const shim = path.join(dir, 'code.cmd');
        if (existsSync(shim)) {
            const sibling = path.resolve(dir, '..', 'Code.exe');
            if (existsSync(sibling))
                return sibling;
        }
    }
    const candidates = [
        process.env.LOCALAPPDATA && path.join(process.env.LOCALAPPDATA, 'Programs', 'Microsoft VS Code', 'Code.exe'),
        process.env.ProgramFiles && path.join(process.env.ProgramFiles, 'Microsoft VS Code', 'Code.exe'),
    ];
    for (const candidate of candidates) {
        if (candidate && existsSync(candidate))
            return candidate;
    }
    throw new HttpError(404, 'VS Code executable (Code.exe) was not found.');
}

async function runNodeScript(code: string, ext: 'mjs' | 'mts', cwd: string, timeoutMs: number,
    signal: AbortSignal): Promise<{ ok: boolean; stdout?: string; stderr?: string; error?: string;
        exitCode?: number; ms: number }> {
    const started = Date.now();
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'strataq-agent-'));
    const scriptPath = path.join(tmpDir, `script.${ext}`);
    await writeFile(scriptPath, code, 'utf8');
    try {
        return await new Promise(resolve => {
            const child = spawn(process.execPath, [scriptPath], { cwd, stdio: ['ignore', 'pipe', 'pipe'] });
            const out = makeCappedCollector(MAX_SCRIPT_OUTPUT_BYTES);
            const err = makeCappedCollector(MAX_SCRIPT_OUTPUT_BYTES);
            let finished = false;
            let timedOut = false;
            let forceKillTimer: NodeJS.Timeout | undefined;

            const terminateChild = () => {
                child.kill();
                forceKillTimer ??= setTimeout(() => child.kill('SIGKILL'), 2000).unref();
            };

            const done = (ok: boolean, exitCode: number | null, errorMsg?: string) => {
                if (finished)
                    return;
                finished = true;
                clearTimeout(timer);
                if (forceKillTimer)
                    clearTimeout(forceKillTimer);
                signal.removeEventListener('abort', onAbort);
                const stdout = out.finish();
                const stderr = err.finish();
                const error = errorMsg ?? (!ok && !stderr ? `Exited with code ${exitCode}` : undefined);
                resolve({
                    ok,
                    stdout: stdout || undefined,
                    stderr: stderr || undefined,
                    error,
                    exitCode: exitCode ?? undefined,
                    ms: Date.now() - started,
                });
            };

            const onAbort = () => {
                terminateChild();
                done(false, null, 'Cancelled.');
            };
            signal.addEventListener('abort', onAbort, { once: true });

            const timer = setTimeout(() => {
                timedOut = true;
                terminateChild();
            }, timeoutMs);

            child.stdout.on('data', out.push);
            child.stderr.on('data', err.push);
            child.on('error', e => done(false, null, e.message));
            child.on('close', codeExit => {
                done(!timedOut && codeExit === 0, codeExit, timedOut ? `Timed out after ${timeoutMs} ms.` : undefined);
            });
        });
    } finally {
        await rm(tmpDir, { recursive: true, force: true }).catch(() => {});
    }
}

async function collectFiles(root: string, dir: string,
    pathPrefix?: string): Promise<{ path: string; size: number; updatedAt: number }[]> {
    const out: { path: string; size: number; updatedAt: number }[] = [];
    async function walk(current: string) {
        if (out.length >= MAX_LIST_ENTRIES)
            return;
        const entries = await readdir(current, { withFileTypes: true }).catch(() => []);
        for (const entry of entries) {
            if (out.length >= MAX_LIST_ENTRIES)
                break;
            if (entry.isDirectory()) {
                if (!SKIP_DIRS.has(entry.name))
                    await walk(path.join(current, entry.name));
                continue;
            }
            const full = path.join(current, entry.name);
            const rel = path.relative(root, full).replace(/\\/g, '/');
            if (pathPrefix && !rel.startsWith(pathPrefix))
                continue;
            const info = await stat(full).catch(() => undefined);
            if (info?.isFile())
                out.push({ path: rel, size: info.size, updatedAt: info.mtimeMs });
        }
    }
    await walk(dir);
    return out;
}

async function searchFolder(root: string, query: string) {
    const hits: { path: string; line: number; column?: number; preview: string }[] = [];
    const needle = query.toLowerCase();
    async function walk(current: string) {
        if (hits.length >= MAX_SEARCH_HITS)
            return;
        const entries = await readdir(current, { withFileTypes: true }).catch(() => []);
        for (const entry of entries) {
            if (hits.length >= MAX_SEARCH_HITS)
                break;
            const full = path.join(current, entry.name);
            if (entry.isDirectory()) {
                if (!SKIP_DIRS.has(entry.name))
                    await walk(full);
                continue;
            }
            const rel = path.relative(root, full).replace(/\\/g, '/');
            if (rel.toLowerCase().includes(needle))
                hits.push({ path: rel, line: 1, preview: rel });
            const info = await stat(full).catch(() => undefined);
            if (!info?.isFile() || info.size > MAX_SEARCH_FILE_BYTES)
                continue;
            const raw = await readFile(full).catch(() => undefined);
            if (!raw || raw.subarray(0, 4000).includes(0))
                continue;
            const lines = raw.toString('utf8').split(/\r?\n/);
            for (let i = 0; i < lines.length && hits.length < MAX_SEARCH_HITS; i++) {
                const col = lines[i].toLowerCase().indexOf(needle);
                if (col >= 0)
                    hits.push({ path: rel, line: i + 1, column: col + 1, preview: lines[i].trim().slice(0, 180) });
            }
        }
    }
    await walk(root);
    return hits;
}

function makeCappedCollector(limitBytes: number) {
    const chunks: Buffer[] = [];
    let bytes = 0;
    let truncated = false;
    return {
        push(chunk: Buffer) {
            if (bytes >= limitBytes) {
                truncated = true;
                return;
            }
            const remaining = limitBytes - bytes;
            if (chunk.length > remaining) {
                chunks.push(chunk.subarray(0, remaining));
                bytes = limitBytes;
                truncated = true;
            } else {
                chunks.push(chunk);
                bytes += chunk.length;
            }
        },
        finish() {
            const text = Buffer.concat(chunks).toString('utf8').trimEnd();
            return truncated ? `${text}\n[output truncated after ${limitBytes >> 20} MiB]` : text;
        },
    };
}

function launchDetached(command: string, args: string[], windowsVerbatimArguments = false) {
    const child = spawn(command, args, { detached: true, stdio: 'ignore', shell: false, windowsVerbatimArguments });
    // Prevent an ENOENT on a missing external program from crashing the server with an unhandled 'error' event
    child.on('error', () => {});
    child.unref();
}

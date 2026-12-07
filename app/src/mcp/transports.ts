/**
 *  The two ways Strataq talks to an MCP server, both JSON-RPC 2.0 and written with Node only (no MCP SDK): the stdio
 *  transport, for a program Strataq starts (one message per line on its stdin and stdout; its stderr is its log), and
 *  the Streamable HTTP transport, for a server at an address (each message POSTed, answered as JSON or as an event
 *  stream).
 */
import { execFile, spawn, type ChildProcess, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { existsSync, statSync } from 'node:fs';
import path from 'node:path';
import { createInterface } from 'node:readline';

import { readEventData } from '../base/server-events.ts';

/** The MCP revision Strataq asks for; the revision the server answers with is used as given. */
export const PROTOCOL_VERSION = '2025-06-18';

/** An MCP server answered with an error, stopped, could not be reached or did not answer in time. */
export class McpError extends Error {
    /** The JSON-RPC error code, if the server answered with an error. */
    readonly code?: number;

    constructor(message: string, code?: number) {
        super(message);
        this.code = code;
    }
}

/** How to start a program that is an MCP server (the stdio transport). */
export interface StdioServerConfig {
    command: string;
    args?: string[];
    /** Environment variables added to the server's own. */
    env?: Record<string, string>;
    /** Folder the program starts in. */
    cwd?: string;
}

/** Where an MCP server listens (the Streamable HTTP transport). */
export interface HttpServerConfig {
    url: string;
    /** Headers sent with each request, e.g. `Authorization`. */
    headers?: Record<string, string>;
}

/** The connection to one MCP server, which carries JSON-RPC requests and notifications. */
export abstract class McpTransport {
    /** Gets or sets the MCP revision agreed at `initialize`. */
    protocol?: string;
    private nextId = 1;

    /** Gets whether requests can still be sent: false once the program ended or the server ended the session. */
    abstract get isAlive(): boolean;

    /** Sends a request and gets its result. Throws an McpError if the server answers with an error, stops or does
     *  not answer within `timeoutMs`, and `signal`'s reason if it aborts first; a request given up on is then
     *  cancelled on the server too. */
    async request(method: string, params: object, timeoutMs: number, signal?: AbortSignal)
        : Promise<Record<string, unknown>> {
        const id = this.nextId++;
        const deadline = AbortSignal.timeout(Math.ceil(timeoutMs));
        const stop = signal ? AbortSignal.any([signal, deadline]) : deadline;
        let answer: RpcMessage;
        try {
            answer = await this.exchange({ jsonrpc: '2.0', id, method, params }, stop);
        } catch (e) {
            if (!stop.aborted)
                throw e;
            const reason = signal?.aborted ? 'stopped' : 'timed out';
            this.notify('notifications/cancelled', { requestId: id, reason }).catch(() => {});
            if (signal?.aborted)
                throw signal.reason;
            throw new McpError(`${method} timed out after ${timeoutMs / 1000} s`);
        }
        if (answer.error)
            throw new McpError(`${answer.error.message ?? 'error'} (code ${answer.error.code})`, answer.error.code);
        return isObject(answer.result) ? answer.result : {};
    }

    abstract notify(method: string, params?: object): Promise<void>;

    /** Ends the connection: ends the program, or the session on an HTTP server. */
    abstract close(): Promise<void>;

    /** Sends a request and waits for its response; throws `stop`'s reason when it aborts first. */
    protected abstract exchange(request: RpcMessage, stop: AbortSignal): Promise<RpcMessage>;
}

/** A server that Strataq starts as a program and talks to over its stdin and stdout. */
export class StdioTransport extends McpTransport {
    private readonly child: ChildProcessWithoutNullStreams;
    /** The requests waiting for their responses, by id. */
    private readonly pending = new Map<RpcMessage['id'], { resolve(m: RpcMessage): void; reject(e: unknown): void }>();
    /** The last lines of the server's log (its stderr), for error messages. */
    private readonly logTail: string[] = [];
    /** Why the program is not running; undefined while it runs. */
    private ended?: McpError;

    constructor(config: StdioServerConfig) {
        super();
        const env = { ...process.env, ...config.env };
        const { exe, args, verbatim } = getSpawnCommand(config.command, config.args ?? [], env);
        // On Linux the program gets its own process group, so that close() also ends the programs it started
        this.child = spawn(exe, args, { cwd: config.cwd, env, stdio: 'pipe', windowsHide: true,
            windowsVerbatimArguments: verbatim, detached: process.platform !== 'win32' });
        this.child.stdin.on('error', () => {});     // a write after the end is reported through `ended` instead
        createInterface({ input: this.child.stderr, crlfDelay: Infinity }).on('line', line => this.addLog(line));
        createInterface({ input: this.child.stdout, crlfDelay: Infinity }).on('line', line => this.receive(line));
        this.child.on('close', code => this.end(`the server stopped${code === null ? '' : ` (exit code ${code})`}`));
        this.child.on('error', e => this.end(`could not start "${config.command}": ${e.message}`));
    }

    get isAlive() {
        return !this.ended;
    }

    async notify(method: string, params?: object) {
        if (this.ended)
            throw this.ended;
        this.send({ jsonrpc: '2.0', method, ...params && { params } });
    }

    /** Closes the program's stdin and waits for it to end, as the MCP specification asks; ends it and the programs it
     *  started if it is still running after 2 s, and forces that after 4 s. Waits at most 5 s in all. */
    async close() {
        if (this.ended)
            return;
        let timers: NodeJS.Timeout[] = [];
        const closed = new Promise(resolve => {
            this.child.once('close', resolve);
            timers = [setTimeout(() => endTree(this.child, 'SIGTERM'), 2000),
                setTimeout(() => endTree(this.child, 'SIGKILL'), 4000), setTimeout(resolve, 5000)];
        });
        this.child.stdin.end();
        await closed;
        timers.forEach(clearTimeout);
    }

    protected exchange(request: RpcMessage, stop: AbortSignal): Promise<RpcMessage> {
        return new Promise((resolve, reject) => {
            if (this.ended || stop.aborted) {
                reject(this.ended ?? stop.reason);
                return;
            }
            const onAbort = () => {
                this.pending.delete(request.id);
                reject(stop.reason);
            };
            stop.addEventListener('abort', onAbort, { once: true });
            const settle = <T>(finish: (value: T) => void) => (value: T) => {
                stop.removeEventListener('abort', onAbort);
                finish(value);
            };
            this.pending.set(request.id, { resolve: settle(resolve), reject: settle(reject) });
            this.send(request);
        });
    }

    private send(message: RpcMessage) {
        this.child.stdin.write(JSON.stringify(message) + '\n');
    }

    /** Handles a line of the server's stdout: responses go to their requests; of the server's own requests, only
     *  `ping` is answered, since Strataq offers no client features. */
    private receive(line: string) {
        let parsed: unknown;
        try {
            parsed = JSON.parse(line);
        } catch {
            if (line.trim())
                this.addLog(line);  // the specification forbids other output on stdout, but some servers print logs
            return;
        }
        for (const m of Array.isArray(parsed) ? parsed : [parsed]) {
            if (!isObject(m))
                continue;
            const message: RpcMessage = m;
            if (message.method === undefined) {
                this.pending.get(message.id)?.resolve(message);
                this.pending.delete(message.id);
            } else if (message.id !== undefined) {
                this.send(message.method === 'ping' ? { jsonrpc: '2.0', id: message.id, result: {} }
                    : { jsonrpc: '2.0', id: message.id,
                        error: { code: -32601, message: `method not supported: ${message.method}` } });
            }
        }
    }

    private addLog(line: string) {
        this.logTail.push(line);
        if (this.logTail.length > LOG_TAIL_LINES)
            this.logTail.shift();
    }

    /** Records why the program is not running, with its last log line, and fails the waiting requests with it. */
    private end(why: string) {
        if (this.ended)
            return;
        const last = this.logTail.at(-1);
        this.ended = new McpError(why + (last ? `: ${last.slice(0, 300)}` : ''));
        for (const waiting of this.pending.values())
            waiting.reject(this.ended);
        this.pending.clear();
    }
}

/** A server at an address, spoken to with the Streamable HTTP transport. The session id the server hands out at
 *  `initialize` goes with every later request. */
export class HttpTransport extends McpTransport {
    private readonly config: HttpServerConfig;
    private session?: string;
    /** Set once the server has ended the session; the connection must then be started again. */
    private broken?: McpError;

    constructor(config: HttpServerConfig) {
        super();
        this.config = config;
    }

    get isAlive() {
        return !this.broken;
    }

    async notify(method: string, params?: object) {
        const res = await this.post({ jsonrpc: '2.0', method, ...params && { params } }, AbortSignal.timeout(10_000));
        await res.body?.cancel();
    }

    /** Ends the session on the server, which may refuse to. */
    async close() {
        if (this.session)
            await fetch(this.config.url, { method: 'DELETE', headers: this.getHeaders(),
                signal: AbortSignal.timeout(3000) }).then(res => res.body?.cancel(), () => {});
    }

    protected async exchange(request: RpcMessage, stop: AbortSignal): Promise<RpcMessage> {
        if (this.broken)
            throw this.broken;
        // The answer may carry the server's notifications before the response
        for await (const message of readMessages(await this.post(request, stop))) {
            if (message.id === request.id && message.method === undefined)
                return message;
        }
        throw new McpError('the server\'s answer did not contain a response');
    }

    private async post(message: RpcMessage, signal: AbortSignal): Promise<Response> {
        let res: Response;
        try {
            res = await fetch(this.config.url, { method: 'POST', headers: this.getHeaders(),
                body: JSON.stringify(message), signal });
        } catch (e) {
            if (signal.aborted)
                throw e;
            const cause = (e as Error).cause;
            throw new McpError(`could not reach ${this.config.url}: ${
                cause instanceof Error ? cause.message : (e as Error).message}`);
        }
        this.session = res.headers.get('mcp-session-id') ?? this.session;
        if (!res.ok) {
            const detail = (await res.text().catch(() => '')).slice(0, 300);
            if (res.status === 404 && this.session)
                this.broken = new McpError('the server ended the session');
            throw new McpError(`HTTP ${res.status} ${res.statusText}${detail ? `: ${detail}` : ''}`);
        }
        return res;
    }

    private getHeaders(): Record<string, string> {
        return {
            'Content-Type': 'application/json', Accept: 'application/json, text/event-stream', ...this.config.headers,
            ...this.session && { 'Mcp-Session-Id': this.session },
            ...this.protocol && { 'MCP-Protocol-Version': this.protocol },
        };
    }
}

/** Gets whether `value` is a plain object (not an array). */
export function isObject(value: unknown): value is Record<string, unknown> {
    return !!value && typeof value === 'object' && !Array.isArray(value);
}

/** A JSON-RPC 2.0 message: a request (`method` and `id`), a notification (`method` only) or a response (`id` with
 *  `result` or `error`). */
interface RpcMessage {
    jsonrpc?: string;
    id?: number | string | null;
    method?: string;
    params?: unknown;
    result?: unknown;
    error?: { code?: number; message?: string };
}

/** Lines of a server's log kept for error messages. */
const LOG_TAIL_LINES = 40;

/** Characters that cmd.exe treats specially. */
const CMD_SPECIAL = /([()\][%!^"`<>&|;, *?])/g;

/** Reads the JSON-RPC messages of an HTTP answer: a JSON body, or the events of an event stream. */
async function* readMessages(res: Response): AsyncGenerator<RpcMessage> {
    const texts = res.headers.get('content-type')?.includes('text/event-stream') && res.body
        ? readEventData(res.body) : [await res.text()];
    for await (const text of texts) {
        let parsed: unknown;
        try {
            parsed = JSON.parse(text);
        } catch {
            continue;
        }
        for (const m of Array.isArray(parsed) ? parsed : [parsed]) {
            if (isObject(m))
                yield m;
        }
    }
}

/** Gets the program and arguments that start `command` with `args`. On Windows, commands such as `npx` and `uvx`
 *  are batch files (`npx.cmd`), which only cmd.exe runs; they are run through it with each argument escaped for it,
 *  as the cross-spawn package does. */
function getSpawnCommand(command: string, args: string[], env: NodeJS.ProcessEnv)
    : { exe: string; args: string[]; verbatim: boolean } {
    const exe = process.platform === 'win32' ? findOnPath(command, env) ?? command : command;
    if (!/\.(cmd|bat)$/i.test(exe))
        return { exe, args, verbatim: false };
    // npm's shims in node_modules\.bin hand their arguments to cmd.exe once more
    const twice = /node_modules[\\/]\.bin[\\/][^\\/]+\.cmd$/i.test(exe);
    const line = [path.normalize(exe).replace(CMD_SPECIAL, '^$1'), ...args.map(a => escapeForCmd(a, twice))].join(' ');
    return { exe: getEnv(env, 'COMSPEC') ?? 'cmd.exe', args: ['/d', '/s', '/c', `"${line}"`], verbatim: true };
}

/** Quotes an argument for a program that cmd.exe starts, and escapes cmd.exe's special characters (`twice` when
 *  the program is itself a batch file that passes it on). */
function escapeForCmd(arg: string, twice: boolean): string {
    const quoted = `"${arg.replace(/(\\*)"/g, '$1$1\\"').replace(/(\\*)$/, '$1$1')}"`.replace(CMD_SPECIAL, '^$1');
    return twice ? quoted.replace(CMD_SPECIAL, '^$1') : quoted;
}

/** Finds the file that Windows runs for `command`: the first file on PATH (or at the path given) with one of
 *  PATHEXT's extensions, or with the extension given. */
function findOnPath(command: string, env: NodeJS.ProcessEnv): string | undefined {
    const extensions = path.extname(command) ? [''] : (getEnv(env, 'PATHEXT') ?? '.COM;.EXE;.BAT;.CMD').split(';');
    const folders = /[\\/]/.test(command) ? [''] : (getEnv(env, 'PATH') ?? '').split(';').filter(Boolean);
    for (const folder of folders) {
        for (const extension of extensions) {
            const file = path.resolve(folder, command + extension);
            if (existsSync(file) && statSync(file).isFile())
                return file;
        }
    }
    return undefined;
}

/** Gets an environment variable by its name in any case, as Windows reads them (a copy of `process.env` is a plain
 *  object, which is case-sensitive). */
function getEnv(env: NodeJS.ProcessEnv, name: string): string | undefined {
    return Object.entries(env).find(([key]) => key.toUpperCase() === name)?.[1];
}

/** Ends a program and the programs it started (`npx` starts node, for one). */
function endTree(child: ChildProcess, signal: 'SIGTERM' | 'SIGKILL') {
    if (child.pid === undefined)
        return;
    if (process.platform === 'win32') {
        execFile('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true }, () => {});
        return;
    }
    try {
        process.kill(-child.pid, signal);
    } catch {
        child.kill(signal);
    }
}

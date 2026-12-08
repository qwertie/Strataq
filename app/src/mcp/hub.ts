/**
 *  The MCP servers that the tool server file lists (Claude Desktop's format, `mcp.json` beside the model
 *  configurations), and the merged list of their tools that the Chat tab's model is offered.
 */
import { readFile, rename, writeFile } from 'node:fs/promises';

import { type JsonSchema } from '../base/dialects.ts';
import { formatBytesPrecisely, formatInt } from '../base/format.ts';
import { type McpOverview, type McpServerStatus, type ToolOutcome } from '../base/mcp-types.ts';
import {
    HttpTransport, isObject, McpError, PROTOCOL_VERSION, StdioTransport, type HttpServerConfig, type McpTransport,
    type StdioServerConfig,
} from './transports.ts';

/** An MCP server of the tool server file: a program to start, or an address. */
export type McpServerConfig = StdioServerConfig | HttpServerConfig;

/** Limits of tool calls and of the tool loop, from the tool server file's `settings`. */
export interface McpSettings {
    /** Seconds a tool call may take. */
    timeout_s: number;
    /** Seconds a server may take to start and list its tools (`npx` may download a package first). */
    start_timeout_s: number;
    /** Most characters of a tool's result that the model reads (a folder tree or a web page can be megabytes). */
    max_result_chars: number;
    /** Most rounds of tool calls in one answer. */
    max_rounds: number;
}

/** A tool as an MCP server lists it. */
export interface McpTool {
    name: string;
    title?: string;
    description?: string;
    /** JSON Schema of the arguments object. */
    inputSchema?: JsonSchema;
}

/** The checked contents of a tool server file. */
export interface McpConfig {
    servers: Map<string, McpServerConfig>;
    settings: McpSettings;
}

/** The settings of a tool server file that sets none. */
export const DEFAULT_MCP_SETTINGS: Readonly<McpSettings> =
    { timeout_s: 60, start_timeout_s: 120, max_result_chars: 20_000, max_rounds: 8 };

/** Every MCP server of the tool server file, started in the background when the file is read. A server that does
 *  not start is left out (the chat works without its tools); one that stops later is started again by its next
 *  call. Its tools are offered to the model as `<server>__<tool>`, since two servers may both have a `search`. */
export class McpHub {
    /** Gets the full path of the tool server file. */
    readonly file: string;
    settings: McpSettings = DEFAULT_MCP_SETTINGS;
    private text = '';
    /** Why the file cannot be used. */
    private error?: string;
    private connections = new Map<string, McpConnection>();
    /** Keeps an offered name bound to the same server while other servers finish listing their tools. */
    private toolNames = new Map<string, string>();
    /** Keeps file replacement, reload and shutdown from leaving unowned server processes. */
    private updating: Promise<void> = Promise.resolve();

    constructor(file: string) {
        this.file = file;
    }

    /** Reads the tool server file again and starts its servers in the background, after ending those of the last
     *  reading. A file that cannot be used is reported by getOverview, and no server runs. */
    reload() {
        return this.update(() => this.reloadCore());
    }

    /** Writes `text` as the tool server file, replacing the file safely, and reloads it. Throws a RangeError, leaving
     *  the file as it was, if `text` is not a valid tool server file. */
    async save(text: string) {
        parseMcpConfig(text);
        await this.update(async () => {
            const temp = `${this.file}.tmp`;
            await writeFile(temp, text);
            await rename(temp, this.file);
            await this.reloadCore();
        });
    }

    getOverview(): McpOverview {
        const routes = [...this.getRoutes()];
        return {
            file: this.file, text: this.text, error: this.error,
            servers: [...this.connections.values()].map((c): McpServerStatus => ({
                name: c.name, transport: 'url' in c.config ? 'http' : 'stdio', state: c.state, error: c.error,
                tools: routes.filter(([, r]) => r.connection === c)
                    .map(([name, r]) => ({ name, description: r.tool.description ?? r.tool.title ?? '' })),
            })),
        };
    }

    /** Gets the tools of the servers called `names` (unknown names are ignored) as the chat template lists them,
     *  waiting for those servers that are still starting. This wait is shared by chats and does not observe an
     *  individual chat's cancellation. */
    async getTools(names: readonly string[])
        : Promise<{ name: string; description: string; parameters: JsonSchema }[]> {
        await Promise.all(names.map(n => this.connections.get(n)?.waitForStart()));
        return [...this.getRoutes()].filter(([, r]) => names.includes(r.connection.name)).map(([name, { tool }]) => ({
            name, description: tool.description ?? tool.title ?? '',
            parameters: tool.inputSchema ?? { type: 'object', properties: {} },
        }));
    }

    /** Runs the tool that the model knows as `name`. A failure (the tool's own error, a server that stopped or did
     *  not answer in time) becomes an outcome whose text starts with "error:", so that the model can react to it;
     *  only `signal`'s abort is thrown. */
    async call(name: string, args: Record<string, unknown>, signal?: AbortSignal): Promise<ToolOutcome> {
        const start = Date.now();
        const route = this.getRoutes().get(name);
        let ok = false, text: string, pictures: string[] = [];
        try {
            if (!route)
                throw new McpError(`there is no tool called "${name}"`);
            const result = await route.connection.call(route.tool.name, args, signal);
            ({ text, pictures } = getResultContent(result));
            ok = result.isError !== true;
            if (!ok)
                text = `error: ${text || 'the tool reported an error'}`;
        } catch (e) {
            if (signal?.aborted)
                throw signal.reason;
            text = `error: ${e instanceof Error ? e.message : String(e)}`;
        }
        const max = this.settings.max_result_chars, chars = text.length, truncated = chars > max;
        if (truncated)
            text = `${text.slice(0, max)}\n\n[... truncated: the tool returned ${formatInt(chars)} characters; only `
                + `the first ${formatInt(max)} are shown]`;
        return { ok, text, chars, truncated, ms: Date.now() - start, ...ok && pictures.length && { pictures } };
    }

    /** Ends every server. */
    close() {
        return this.update(() => this.closeConnections());
    }

    /** Runs a hub mutation after the earlier one, including when that earlier operation failed. */
    private update(operation: () => Promise<void>): Promise<void> {
        const result = this.updating.then(operation);
        this.updating = result.catch(() => {});
        return result;
    }

    /** Replaces the connections with those of the file; called only within a queued mutation. */
    private async reloadCore() {
        await this.closeConnections();
        try {
            this.text = await readFile(this.file, 'utf8').catch((e: NodeJS.ErrnoException) => {
                if (e.code === 'ENOENT')
                    return '';
                throw e;
            });
            const config = parseMcpConfig(this.text);
            this.error = undefined;
            this.settings = config.settings;
            for (const [name, server] of config.servers) {
                const connection = new McpConnection(name, server, config.settings);
                this.connections.set(name, connection);
                void connection.start();
            }
        } catch (e) {
            this.error = (e as Error).message;
        }
    }

    /** Releases the current connections; called only within a queued mutation. */
    private async closeConnections() {
        const old = [...this.connections.values()];
        this.connections = new Map();
        this.toolNames.clear();
        await Promise.all(old.map(c => c.close()));
    }

    /** Gets each tool by the name the model sees: `<server>__<tool>`, with characters other than letters, digits,
     *  `_` and `-` replaced, cut to 64 characters and made unique. A server that stopped keeps its tools here. */
    private getRoutes(): Map<string, { connection: McpConnection; tool: McpTool }> {
        const routes = new Map<string, { connection: McpConnection; tool: McpTool }>();
        const reserved = new Set(this.toolNames.values());
        const clean = (name: string) => name.replace(/[^A-Za-z0-9_-]/g, '_') || 'x';
        for (const connection of this.connections.values()) {
            for (const tool of connection.tools) {
                const key = JSON.stringify([connection.name, tool.name]);
                let name = this.toolNames.get(key);
                if (!name) {
                    const base = `${clean(connection.name)}__${clean(tool.name)}`.slice(0, 64);
                    name = base;
                    for (let n = 2; reserved.has(name); n++)
                        name = `${base.slice(0, 60)}_${n}`;
                    this.toolNames.set(key, name);
                    reserved.add(name);
                }
                routes.set(name, { connection, tool });
            }
        }
        return routes;
    }
}

/** Reads the text of a tool server file: `{"mcpServers": {"<name>": <server>, ...}, "settings": {...}}`, Claude
 *  Desktop's format (VS Code's `"servers"` is read too). A server is a program to start (`command`, `args`, `env`,
 *  `cwd`) or an address (`url`, `headers`); one with `"disabled": true` is left out. Empty text lists no servers.
 *  Throws a RangeError saying what is wrong. */
export function parseMcpConfig(text: string): McpConfig {
    if (!text.trim())
        return { servers: new Map(), settings: DEFAULT_MCP_SETTINGS };
    let data: unknown;
    try {
        data = JSON.parse(text.replace(/^﻿/, ''));
    } catch (e) {
        throw new RangeError(`The tool server file is not valid JSON: ${(e as Error).message}`);
    }
    const block = isObject(data) ? data.mcpServers ?? data.servers ?? {} : undefined;
    if (!isObject(data) || !isObject(block))
        throw new RangeError('The tool server file must look like {"mcpServers": {"<name>": {...}}}.');
    const servers = new Map<string, McpServerConfig>();
    for (const [name, server] of Object.entries(block)) {
        if (!(isObject(server) && server.disabled === true))
            servers.set(name, checkServer(name, server));
    }
    return { servers, settings: getSettings(data.settings) };
}

/** Gets an MCP tool result as the model reads it: the text of its content blocks, one per line, with other blocks
 *  described, and its first `MAX_PICTURES` pictures as data: URLs. */
export function getResultContent(result: Record<string, unknown>): { text: string; pictures: string[] } {
    const lines: string[] = [], pictures: string[] = [];
    for (const block of Array.isArray(result.content) ? result.content : []) {
        if (!isObject(block))
            continue;
        const mime = typeof block.mimeType === 'string' ? block.mimeType : '?';
        if (block.type === 'text') {
            lines.push(String(block.text ?? ''));
        } else if (block.type === 'resource') {
            const r = isObject(block.resource) ? block.resource : {};
            lines.push(typeof r.text === 'string' ? r.text : `[resource ${r.uri ?? ''} (${r.mimeType ?? 'binary'}), `
                + 'not shown]');
        } else if (block.type === 'resource_link') {
            lines.push(`[resource link: ${[block.name, block.uri].filter(Boolean).join(' ')}]`);
        } else if ((block.type === 'image' || block.type === 'audio') && typeof block.data === 'string') {
            const shown = block.type === 'image' && mime.startsWith('image/') && pictures.length < MAX_PICTURES;
            if (shown)
                pictures.push(`data:${mime};base64,${block.data}`);
            const size = formatBytesPrecisely(Buffer.byteLength(block.data, 'base64'));
            lines.push(`[${block.type === 'image' ? 'picture' : 'audio'} (${mime}, ${size})`
                + `${shown ? '' : ': not shown to the model'}]`);
        } else {
            lines.push(JSON.stringify(block));
        }
    }
    if (!lines.length && result.structuredContent !== undefined)
        lines.push(JSON.stringify(result.structuredContent));
    return { text: lines.join('\n'), pictures };
}

/** Most pictures of one tool result that the model reads. */
const MAX_PICTURES = 4;

/** Milliseconds after a failed start before a call tries to start the server again, so that a broken command does
 *  not run on every call. */
const RETRY_MS = 10_000;

/** One MCP server of the tool server file, with the tools it listed. */
class McpConnection {
    readonly name: string;
    readonly config: McpServerConfig;
    /** Why it failed or stopped, if a call saw it stop. */
    error?: string;
    tools: McpTool[] = [];
    private readonly settings: McpSettings;
    /** The state of the last start; a server that started may have stopped since. */
    private started: 'starting' | 'ready' | 'failed' = 'starting';
    private transport?: McpTransport;
    /** The start under way, if any. */
    private starting?: Promise<boolean>;
    private lastStart = 0;
    /** True once the hub has let go of this server, which must then not start again. */
    private closed = false;
    /** Lets shutdown interrupt initialization instead of waiting for the server's startup deadline. */
    private readonly stopping = new AbortController();

    constructor(name: string, config: McpServerConfig, settings: McpSettings) {
        this.name = name;
        this.config = config;
        this.settings = settings;
    }

    /** Starts the server and lists its tools; gets false, logging why, if that fails. A start already under way is
     *  waited for instead. */
    start(): Promise<boolean> {
        return this.starting ??= this.startCore().finally(() => (this.starting = undefined));
    }

    get state(): McpServerStatus['state'] {
        return this.started === 'ready' && !this.transport?.isAlive ? 'stopped' : this.started;
    }

    /** Waits for a start under way, if any. */
    async waitForStart() {
        await this.starting;
    }

    /** Calls one of the server's tools (by its own name) and gets the raw MCP result, starting the server again
     *  first if it stopped. Throws as McpTransport.request does. */
    async call(tool: string, args: Record<string, unknown>, signal?: AbortSignal): Promise<Record<string, unknown>> {
        const transport = await this.getTransport();
        try {
            return await transport.request('tools/call', { name: tool, arguments: args },
                this.settings.timeout_s * 1000, signal);
        } catch (e) {
            if (!transport.isAlive)
                this.error = (e as Error).message;
            throw e;
        }
    }

    async close() {
        this.closed = true;
        this.stopping.abort();
        await this.starting;
        await this.transport?.close();
    }

    private async startCore(): Promise<boolean> {
        await this.transport?.close();
        this.started = 'starting';
        this.error = undefined;
        this.lastStart = Date.now();
        const timeoutMs = this.settings.start_timeout_s * 1000;
        try {
            this.stopping.signal.throwIfAborted();
            const transport = this.transport = 'url' in this.config
                ? new HttpTransport(this.config) : new StdioTransport(this.config);
            const init = await transport.request('initialize', { protocolVersion: PROTOCOL_VERSION, capabilities: {},
                clientInfo: { name: 'strataq', title: 'Strataq', version: '1' } }, timeoutMs, this.stopping.signal);
            transport.protocol = typeof init.protocolVersion === 'string' ? init.protocolVersion : PROTOCOL_VERSION;
            await transport.notify('notifications/initialized');
            this.tools = await listTools(transport, timeoutMs, this.stopping.signal);
            this.started = 'ready';
            console.log(`[strataq] MCP server "${this.name}": ${this.tools.length} tools`
                + (this.tools.length ? ` (${this.tools.map(t => t.name).join(', ')})` : ''));
            return true;
        } catch (e) {
            this.started = 'failed';
            this.error = (e as Error).message;
            this.tools = [];
            await this.transport?.close();
            if (this.closed)
                return false;
            console.warn(`[strataq] The MCP server "${this.name}" did not start: ${this.error}. Chats can use the `
                + 'tools of the other servers.');
            return false;
        }
    }

    /** Gets the transport of the running server, starting the server again if it stopped since its last call. */
    private async getTransport(): Promise<McpTransport> {
        await this.starting;
        if (this.closed)
            throw new McpError('the tool server file was read again since the call began');
        if (this.state === 'ready')
            return this.transport!;
        if (this.state === 'failed' && Date.now() - this.lastStart < RETRY_MS)
            throw new McpError(`the server is not running (${this.error})`);
        console.log(`[strataq] The MCP server "${this.name}" had stopped; starting it again.`);
        if (!await this.start())
            throw new McpError(`the server could not be started again: ${this.error}`);
        return this.transport!;
    }
}

/** Gets every page of a server's tool list. */
async function listTools(transport: McpTransport, timeoutMs: number, signal?: AbortSignal): Promise<McpTool[]> {
    const tools: McpTool[] = [];
    let cursor: unknown;
    for (let page = 0; page < 100; page++) {   // a server that never stops paging is cut off
        let result;
        try {
            result = await transport.request('tools/list', cursor ? { cursor } : {}, timeoutMs, signal);
        } catch (e) {
            if (e instanceof McpError && e.code === -32601 && !tools.length)
                break;  // a server without tools (one that offers only prompts or resources)
            throw e;
        }
        const listed: unknown[] = Array.isArray(result.tools) ? result.tools : [];
        tools.push(...listed.filter((t): t is McpTool => isObject(t) && typeof t.name === 'string' && !!t.name));
        cursor = result.nextCursor;
        if (!cursor)
            break;
    }
    return tools;
}

/** Checks one server entry of a tool server file. */
function checkServer(name: string, server: unknown): McpServerConfig {
    const fail = (why: string) => new RangeError(`The MCP server "${name}" ${why}.`);
    if (!isObject(server))
        throw fail('must be an object with "command" or "url"');
    if (server.type === 'sse')
        throw fail('uses the old SSE transport ("type": "sse"); Strataq speaks Streamable HTTP, which most servers '
            + 'offer at /mcp');
    const { url, headers = {}, command, args = [], env = {}, cwd } = server;
    if (typeof url === 'string' && url) {
        if (!isStringMap(headers))
            throw fail('has "headers" that are not an object of strings');
        return { url, headers };
    }
    if (typeof command !== 'string' || !command.trim())
        throw fail('needs "command" (a program to start) or "url"');
    if (!Array.isArray(args) || !args.every(a => typeof a === 'string'))
        throw fail('has "args" that are not a list of strings');
    if (!isStringMap(env))
        throw fail('has "env" that is not an object of strings');
    if (cwd !== undefined && typeof cwd !== 'string')
        throw fail('has a "cwd" that is not a string');
    return { command, args, env, cwd };
}

/** Checks a tool server file's `settings`, filling in the defaults of those it leaves out. */
function getSettings(value: unknown): McpSettings {
    if (value === undefined)
        return DEFAULT_MCP_SETTINGS;
    if (!isObject(value))
        throw new RangeError('"settings" must be an object.');
    const settings = { ...DEFAULT_MCP_SETTINGS };
    for (const [key, v] of Object.entries(value)) {
        if (!Object.hasOwn(settings, key))
            throw new RangeError(`"settings" has no "${key}"; it has ${Object.keys(settings).join(', ')}.`);
        if (typeof v !== 'number' || !Number.isFinite(v) || !(v > 0)
            || (!key.endsWith('_s') && !Number.isSafeInteger(v)))
            throw new RangeError(`settings.${key} must be a ${key.endsWith('_s') ? 'number' : 'whole number'} `
                + 'above 0.');
        settings[key as keyof McpSettings] = v;
    }
    return settings;
}

/** Checks whether a configuration field contains only named strings. */
function isStringMap(value: unknown): value is Record<string, string> {
    return isObject(value) && Object.values(value).every(v => typeof v === 'string');
}

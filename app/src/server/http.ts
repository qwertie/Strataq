import { exec, spawn } from 'node:child_process';
import { createReadStream, existsSync, statSync } from 'node:fs';
import { type IncomingMessage, type ServerResponse } from 'node:http';
import path from 'node:path';

import { getProblem } from '../base/problems.ts';

/** An error that the router answers with its status code and message. */
export class HttpError extends Error {
    constructor(readonly status: number, message: string) {
        super(message);
    }
}

/** Handles one request. `params` holds the values of the route's `:name` parts. */
export type Handler = (req: IncomingMessage, res: ServerResponse, params: Record<string, string>) =>
    unknown | Promise<unknown>;

/** Dispatches requests to handlers by method and path pattern (`/api/model-configs/:name`). A handler's thrown
 *  `HttpError` becomes that status; a `RangeError` or `TypeError` becomes 400 (a bad request); anything else
 *  500. */
export class Router {
    private readonly routes: { method: string; parts: string[]; handler: Handler }[] = [];

    add(method: string, pattern: string, handler: Handler) {
        this.routes.push({ method, parts: pattern.split('/'), handler });
        return this;
    }

    /** Handles a request; returns false if no route matches it. */
    async handle(req: IncomingMessage, res: ServerResponse): Promise<boolean> {
        const parts = new URL(req.url ?? '/', 'http://x').pathname.split('/');
        for (const route of this.routes) {
            try {
                const params = route.method === req.method ? matchParts(route.parts, parts) : undefined;
                if (!params)
                    continue;
                await route.handler(req, res, params);
            } catch (e) {
                sendHttpError(res, e);
            }
            return true;
        }
        return false;
    }
}

export function sendJson(res: ServerResponse, status: number, body: unknown) {
    const text = JSON.stringify(body);
    res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' });
    res.end(text);
}

/** Answers failures from both route handlers and the server's request checks. */
export function sendHttpError(res: ServerResponse, error: unknown) {
    const status = error instanceof HttpError ? error.status
        : error instanceof RangeError || error instanceof TypeError || error instanceof SyntaxError
            || error instanceof URIError ? 400 : 500;
    if (status === 500)
        console.error(error);
    if (!res.headersSent)
        sendJson(res, status, { error: { ...getProblem(error), type: errorType(status) } });
    else
        res.end();
}

/** Reads a request's JSON body, refusing bodies over `limit` bytes. */
export async function readJson<T>(req: IncomingMessage, limit = 64 << 20): Promise<T> {
    const chunks: Buffer[] = [];
    let size = 0;
    for await (const chunk of req) {
        size += chunk.length;
        if (size > limit)
            throw new HttpError(413, `The request body is larger than ${limit >> 20} MiB.`);
        chunks.push(chunk);
    }
    const text = Buffer.concat(chunks).toString('utf8');
    try {
        return JSON.parse(text || '{}');
    } catch {
        throw new HttpError(400, 'The request body is not valid JSON.');
    }
}

/** A server-sent-events stream. Comments are sent while it is quiet, so that clients and proxies with idle
 *  timeouts keep waiting. */
export class EventStream {
    private readonly keepAlive: NodeJS.Timeout;

    constructor(private readonly res: ServerResponse) {
        res.writeHead(200, {
            'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', Connection: 'keep-alive',
        });
        res.flushHeaders();
        this.keepAlive = setInterval(() => res.write(': keep-alive\n\n'), 15_000);
        res.once('close', () => clearInterval(this.keepAlive));
    }

    /** Sends one event: `data` as JSON (or as is, if a string), optionally with an event name. */
    send(data: unknown, event?: string) {
        const body = typeof data === 'string' ? data : JSON.stringify(data);
        this.res.write(`${event ? `event: ${event}\n` : ''}data: ${body}\n\n`);
    }

    /** True while the client has not taken what was sent before, which then waits in memory. */
    get isBehind() {
        return this.res.writableNeedDrain;
    }

    end() {
        clearInterval(this.keepAlive);
        this.res.end();
    }
}

/** Gets a signal that aborts when the client of `res` disconnects before the response is finished. */
export function getDisconnectSignal(res: ServerResponse): AbortSignal {
    const abort = new AbortController();
    res.on('close', () => {
        if (!res.writableFinished)
            abort.abort();
    });
    return abort.signal;
}

/** Opens `url` in the default browser, without waiting for it. */
export function openInBrowser(url: string) {
    // (start's first quoted argument is the window title)
    exec(`${process.platform === 'win32' ? 'start ""' : process.platform === 'darwin' ? 'open' : 'xdg-open'} "${url}"`);
}

/** Opens `folder` in the system's file manager, without waiting for it. Throws an HttpError if it is not a folder,
 *  since the file manager would run a program. */
export function openFolder(folder: string | undefined) {
    if (!folder || !statSync(folder, { throwIfNoEntry: false })?.isDirectory())
        throw new HttpError(404, 'The folder is not there yet: it is made when the download starts.');
    spawn(process.platform === 'win32' ? 'explorer.exe' : process.platform === 'darwin' ? 'open' : 'xdg-open',
        [folder], { detached: true, stdio: 'ignore' }).on('error', () => {}).unref();
}

/** Serves a file from `root` (for the web UI); unknown paths get `index.html` so that the page handles them.
 *  Returns false if `root` has no files. */
export function serveStatic(root: string, req: IncomingMessage, res: ServerResponse): boolean {
    return serveFile(res, findFile(root, new URL(req.url ?? '/', 'http://x').pathname)
        ?? path.join(root, 'index.html'));
}

/** Gets the file inside `root` at a percent-encoded URL path, or undefined if there is no such file or the path
 *  leads out of `root`. */
export function findFile(root: string, urlPath: string): string | undefined {
    const file = path.resolve(root, decodeURIComponent(urlPath).replace(/^([/\\])+/, ''));
    const relative = path.relative(root, file);
    return relative === '..' || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative)
        || !existsSync(file) || statSync(file).isDirectory() ? undefined : file;
}

/** Sends a file; returns false, sending nothing, if `file` is undefined or does not exist. */
export function serveFile(res: ServerResponse, file: string | undefined): boolean {
    if (!file || !existsSync(file))
        return false;
    res.writeHead(200, {
        'Content-Type': MIME_TYPES[path.extname(file)] ?? 'application/octet-stream',
        // The page is rebuilt in place, so index.html must not be cached; the hashed assets can be
        'Cache-Control': file.includes(`${path.sep}assets${path.sep}`) ? 'max-age=31536000, immutable' : 'no-cache',
    });
    createReadStream(file).on('error', error => res.destroy(error)).pipe(res);
    return true;
}

const MIME_TYPES: Record<string, string> = {
    '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml',
    '.png': 'image/png', '.ico': 'image/x-icon', '.woff2': 'font/woff2', '.json': 'application/json',
};

function matchParts(pattern: string[], parts: string[]): Record<string, string> | undefined {
    if (pattern.length !== parts.length)
        return undefined;
    const params: Record<string, string> = {};
    for (let i = 0; i < parts.length; i++) {
        if (pattern[i].startsWith(':'))
            params[pattern[i].slice(1)] = decodeURIComponent(parts[i]);
        else if (pattern[i] !== parts[i])
            return undefined;
    }
    return params;
}

function errorType(status: number) {
    return status === 401 ? 'authentication_error' : status === 404 ? 'not_found_error'
        : status < 500 ? 'invalid_request_error' : 'api_error';
}

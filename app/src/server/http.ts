import { createReadStream, existsSync, statSync } from 'node:fs';
import { type IncomingMessage, type ServerResponse } from 'node:http';
import path from 'node:path';

/** An error that the router answers with its status code and message. */
export class HttpError extends Error {
    readonly status: number;

    constructor(status: number, message: string) {
        super(message);
        this.status = status;
    }
}

/** Handles one request. `params` holds the values of the route's `:name` parts. */
export type Handler = (req: IncomingMessage, res: ServerResponse, params: Record<string, string>) =>
    unknown | Promise<unknown>;

/** Dispatches requests to handlers by method and path pattern (`/api/presets/:name`). A handler's thrown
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
            const params = route.method === req.method ? matchParts(route.parts, parts) : undefined;
            if (!params)
                continue;
            try {
                await route.handler(req, res, params);
            } catch (e) {
                const status = e instanceof HttpError ? e.status : e instanceof RangeError || e instanceof TypeError
                    || e instanceof SyntaxError ? 400 : 500;
                if (status === 500)
                    console.error(e);
                if (!res.headersSent)
                    sendJson(res, status, { error: { message: (e as Error).message, type: errorType(status) } });
                else
                    res.end();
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
    private readonly res: ServerResponse;
    private readonly keepAlive: NodeJS.Timeout;

    constructor(res: ServerResponse) {
        this.res = res;
        res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', Connection: 'keep-alive' });
        res.flushHeaders();
        this.keepAlive = setInterval(() => res.write(': keep-alive\n\n'), 15_000);
    }

    /** Sends one event: `data` as JSON (or as is, if a string), optionally with an event name. */
    send(data: unknown, event?: string) {
        this.res.write(`${event ? `event: ${event}\n` : ''}data: ${typeof data === 'string' ? data : JSON.stringify(data)}\n\n`);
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

/** Serves a file from `root` (for the web UI); unknown paths get `index.html` so that the page handles them.
 *  Returns false if `root` has no files. */
export function serveStatic(root: string, req: IncomingMessage, res: ServerResponse): boolean {
    const pathname = decodeURIComponent(new URL(req.url ?? '/', 'http://x').pathname);
    let file = path.join(root, path.normalize(pathname).replace(/^([/\\])+/, ''));
    if (!file.startsWith(root) || !existsSync(file) || statSync(file).isDirectory())
        file = path.join(root, 'index.html');
    if (!existsSync(file))
        return false;
    res.writeHead(200, {
        'Content-Type': MIME_TYPES[path.extname(file)] ?? 'application/octet-stream',
        // The page is rebuilt in place, so index.html must not be cached; the hashed assets can be
        'Cache-Control': file.includes(`${path.sep}assets${path.sep}`) ? 'max-age=31536000, immutable' : 'no-cache',
    });
    createReadStream(file).pipe(res);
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

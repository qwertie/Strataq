import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import path from 'node:path';

import { serveThreadStore, type AgentHarness } from 'agentic-react-chat';
import { makeFileStore, makeHarnessHost, makeTerminalHost } from 'agentic-react-chat/harness-node';
import { WebSocketServer, type WebSocket } from 'ws';

import { API_PATHS } from '../shared/api.js';
import { getUrl, HttpError, readJson, Router, sendHttpError, sendJson } from './http.js';
import { addWorkspaceRoutes } from './workspace-routes.js';

/** Options for `makeDemoServer`. */
export interface DemoServerOptions {
    /** Folder of `settings.json` and of the conversations (`conversations/`). */
    dataDir: string;
    /** Working folder of requests and conversations that name none. */
    defaultFolder: string;
    /** Harnesses to host, with the ids of `HOSTED_HARNESSES`. */
    harnesses: readonly AgentHarness[];
    /** Serves requests outside `/api/`, e.g. Vite's dev middleware for the page. */
    servePage?: (req: IncomingMessage, res: ServerResponse) => void;
}

/** The demo's backend: an HTTP server (not yet listening) for the routes of `API_PATHS`. */
export interface DemoServer {
    server: Server;
    /** Stops the hosted harnesses' sessions and the server. */
    close(): Promise<void>;
}

/** Makes the demo's backend. It answers only requests addressed to this computer by name
 *  (`localhost`, `127.0.0.1`) from its own pages, because its harnesses and workspace routes can
 *  run commands and the library's handlers do no authentication. */
export function makeDemoServer(options: DemoServerOptions): DemoServer {
    const router = new Router();
    const store = makeFileStore(path.join(options.dataDir, 'conversations'));
    const settingsFile = path.join(options.dataDir, 'settings.json');
    let settingsWrite = Promise.resolve();
    router.add('POST', API_PATHS.threads, async (req, res) => {
        const request = await readJson(req);
        sendJson(res, 200, await serveThreadStore(store, request).catch(error => {
            throw new HttpError(400, String(error instanceof Error ? error.message : error));
        }));
    });
    router.add('GET', API_PATHS.settings, async (_req, res) => {
        const text = await readFile(settingsFile, 'utf8').catch(() => '{}');
        res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
        res.end(text);
    });
    router.add('PUT', API_PATHS.settings, async (req, res) => {
        const settings = await readJson(req);
        if (typeof settings !== 'object' || !settings || Array.isArray(settings)) {
            throw new RangeError('Settings must be a JSON object.');
        }
        const write = settingsWrite.then(async () => {
            await mkdir(options.dataDir, { recursive: true });
            await writeFile(`${settingsFile}.tmp`, JSON.stringify(settings, null, 2));
            await rename(`${settingsFile}.tmp`, settingsFile);
        });
        settingsWrite = write.catch(() => {});
        await write;
        sendJson(res, 200, { ok: true });
    });
    addWorkspaceRoutes(router, { defaultFolder: options.defaultFolder, basePath: API_PATHS.workspace });

    const host = makeHarnessHost(options.harnesses);
    const terminals = makeTerminalHost({ cwd: options.defaultFolder });
    const socketHosts: Record<string, { serve(socket: WebSocket): void }> = {
        [API_PATHS.harnesses]: host,
        [API_PATHS.terminals]: terminals,
    };
    const sockets = new WebSocketServer({ noServer: true });
    const server = createServer((req, res) => void handle(req, res));
    // Other upgrades (e.g. Vite's live reload) are left to their own listeners
    server.on('upgrade', (req, socket, head) => {
        const socketHost = socketHosts[getUrl(req).pathname];
        if (socketHost) {
            if (isFromLocalPage(req)) {
                sockets.handleUpgrade(req, socket, head, ws => socketHost.serve(ws));
            } else {
                socket.destroy();
            }
        }
    });

    return {
        server,
        async close() {
            await host.close();
            terminals.close();
            for (const socket of sockets.clients) {
                socket.terminate();
            }
            const closed = new Promise(resolve => server.close(resolve));
            server.closeAllConnections();
            await closed;
        },
    };

    async function handle(req: IncomingMessage, res: ServerResponse) {
        if (getUrl(req).pathname.startsWith('/api/')) {
            if (!isFromLocalPage(req)) {
                sendHttpError(res, new HttpError(403, 'The demo server answers only its own pages on this computer.'));
            } else if (!await router.handle(req, res)) {
                sendHttpError(res, new HttpError(404, 'No such API route.'));
            }
        } else if (options.servePage) {
            options.servePage(req, res);
        } else {
            sendHttpError(res, new HttpError(404, 'Not found.'));
        }
    }
}

const LOCAL_HOSTNAMES = new Set(['localhost', '127.0.0.1', '[::1]']);

/** Checks that `req` names this computer as its host (which defeats DNS rebinding) and, if it
 *  comes from a page, that the page is one of ours. */
function isFromLocalPage(req: IncomingMessage): boolean {
    const host = req.headers.host ?? '';
    const origin = req.headers.origin;
    return LOCAL_HOSTNAMES.has(host.replace(/:\d+$/, '')) && (!origin || origin === `http://${host}`);
}

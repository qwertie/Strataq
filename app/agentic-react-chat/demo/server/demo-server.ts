import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import path from 'node:path';

import {
    makeHousekeepingPlugin, makeHtmlPreviewPlugin, makeQuestionPlugin, type AgentHarness,
} from 'agentic-react-chat';
import { makeBackend, makeFileSettingsStorage, type Backend } from 'agentic-react-chat/backend';
import { WebSocketServer } from 'ws';

import { ENGINE_PATH, type DemoMethods } from '../shared/api.js';
import { listHarnesses, loadDemoSettings, saveDemoSettings } from './demo-settings.js';

/** Options for `makeDemoServer`. */
export interface DemoServerOptions {
    /** Folder of the demo's settings (`settings.json`) and of the backend's data. */
    dataDir: string;
    /** Working folder of conversations that name none. */
    defaultFolder: string;
    /** The harnesses of `CLI_HARNESSES`. */
    cliHarnesses: readonly AgentHarness[];
    /** What this machine is called on others (default: its host name). */
    name?: string;
    /** Serves HTTP requests, e.g. Vite's dev middleware for the page. */
    servePage?: (req: IncomingMessage, res: ServerResponse) => void;
}

/** The demo's server: a backend at `ENGINE_PATH` and the page (not yet listening). */
export interface DemoServer {
    server: Server;
    backend: Backend;
    /** Stops the agents and the server. */
    close(): Promise<void>;
}

/** Makes the demo's server. It trusts its own pages on this computer. Any other device or machine
 *  must be paired. */
export async function makeDemoServer(options: DemoServerOptions): Promise<DemoServer> {
    const { dataDir, defaultFolder, cliHarnesses, name } = options;
    const settingsFile = path.join(dataDir, 'settings.json');
    let settings = await loadDemoSettings(settingsFile);
    let settingsWrite = Promise.resolve();
    const methods: DemoMethods = {
        'demo.getSettings': () => settings,
        async 'demo.setSettings'(next) {
            settings = next;
            void backend.engine.setHarnesses(listHarnesses(next, cliHarnesses)).catch(() => undefined);
            const write = settingsWrite.then(() => saveDemoSettings(settingsFile, next));
            settingsWrite = write.catch(() => {});
            await write;
        },
    };
    const backend = makeBackend({
        dataDir,
        defaultFolder,
        name,
        // `settings.json` is the demo's own
        settingsStorage: makeFileSettingsStorage(path.join(dataDir, 'chat-settings.json')),
        harnesses: listHarnesses(settings, cliHarnesses),
        plugins: [makeQuestionPlugin(), makeHtmlPreviewPlugin(), makeHousekeepingPlugin()],
        methods: { ...methods },
    });

    const sockets = new WebSocketServer({ noServer: true });
    const server = createServer((req, res) => {
        if (options.servePage) {
            options.servePage(req, res);
        } else {
            res.writeHead(404).end();
        }
    });
    // Other upgrades (e.g. Vite's live reload) are left to their own listeners
    server.on('upgrade', (req, socket, head) => {
        if (req.url === ENGINE_PATH) {
            sockets.handleUpgrade(req, socket, head, ws => backend.serve(ws, { isTrusted: isFromLocalPage(req) }));
        }
    });

    return {
        server,
        backend,
        async close() {
            await backend.close();
            for (const socket of sockets.clients) {
                socket.terminate();
            }
            const closed = new Promise(resolve => server.close(resolve));
            server.closeAllConnections();
            await closed;
        },
    };
}

const LOCAL_HOSTNAMES = new Set(['localhost', '127.0.0.1', '[::1]']);

/** Checks that `req` comes from this computer, names it as its host (which defeats DNS rebinding,
 *  and proxies that pass on requests of others) and comes from one of our own pages, if any. */
function isFromLocalPage(req: IncomingMessage): boolean {
    const host = req.headers.host ?? '';
    const origin = req.headers.origin;
    const address = req.socket.remoteAddress?.replace(/^::ffff:/, '') ?? '';
    return (address === '::1' || address.startsWith('127.')) && LOCAL_HOSTNAMES.has(host.replace(/:\d+$/, ''))
        && (!origin || origin === `http://${host}`);
}

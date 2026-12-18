import path from 'node:path';
import { createInterface } from 'node:readline/promises';
import { parseArgs } from 'node:util';

import { isNetworkExposure, NETWORK_EXPOSURES } from '../base/network.ts';
import { STRATAQ_FOLDER } from '../engine/builds.ts';
import { AppServer } from './app.ts';
import { openInBrowser } from './http.ts';
import { getFolders } from './user-folders.ts';

/** Starts the Strataq server from the command line:
 *
 *      npm run ts -- src/server/main.ts [--port 8080] [--network-exposed auto|yes|no] [--auto-expose]
 *          [--host 127.0.0.1] [--checkout DIR] [--user-data DIR] [--mcp FILE] [--load NAME] [--open]
 *
 *  Prints `Strataq is at <url>` once it listens (the desktop shell waits for that line). */
async function main() {
    const appFolder = path.resolve(import.meta.dirname, '../..');
    const { values: o } = parseArgs({
        options: {
            host: { type: 'string' },
            'network-exposed': { type: 'string' },
            'auto-expose': { type: 'boolean', default: false },
            port: { type: 'string', default: process.env.STRATAQ_PORT ?? '8080' },
            checkout: { type: 'string' },
            'user-data': { type: 'string', default: process.env.STRATAQ_USER_DATA },
            logs: { type: 'string' },
            'app-data': { type: 'string' },
            models: { type: 'string' },
            'default-chat-work-folder': { type: 'string' },
            web: { type: 'string', default: path.join(appFolder, 'dist') },
            'api-key': { type: 'string', default: process.env.STRATAQ_API_KEY },
            mcp: { type: 'string' },
            load: { type: 'string' },
            open: { type: 'boolean', default: false },
            'grant-agent-access': { type: 'boolean', default: false },
            help: { type: 'boolean', default: false },
        },
    });
    if (o.help) {
        console.log(HELP);
        return;
    }
    const exposure = o['network-exposed'];
    if (exposure !== undefined && !isNetworkExposure(exposure)) {
        console.error(`--network-exposed must be one of ${NETWORK_EXPOSURES.join(', ')}.`);
        process.exit(1);
    }
    const folders = getFolders({ checkout: o.checkout, userData: o['user-data'], logs: o.logs, appData: o['app-data'],
        models: o.models, work: o['default-chat-work-folder'] });
    const app = new AppServer({
        host: o.host, exposure, autoExpose: o['auto-expose'], port: Number(o.port), folders, apiKey: o['api-key'],
        mcpFile: o.mcp && path.resolve(o.mcp), webRoot: path.resolve(o.web),
        benchmarksFolder: path.join(STRATAQ_FOLDER, 'benchmarks'),
        grantAgentAccess: o['grant-agent-access'],
    });
    const url = await listenOrOfferAnotherPort(app);
    console.log(`Strataq is at ${url}`);
    console.log(`User data: ${folders.userData}`);
    const network = app.getNetworkInfo(true);
    if (network.exposed) {
        console.log(`Other computers on your network can use Strataq at ${network.addresses.join(' or ')
            || 'this computer\'s addresses'}${network.requireApiKey ? ` with the API key ${network.apiKey}` : ''}.`);
        if (!network.requireApiKey)
            console.warn('Warning: other computers can use this server without an API key.');
    }
    if (o.open)
        openInBrowser(url);
    if (o.load) {
        console.log(`Loading ${o.load}...`);
        await app.load(o.load).then(() => console.log(`Loaded ${o.load}.`),
            e => console.error(`Could not load ${o.load}: ${(e as Error).message}`));
    }
    for (const signal of ['SIGINT', 'SIGTERM'] as const) {
        process.on(signal, async () => {
            console.log('Stopping...');
            await app.close().catch(() => {});
            process.exit(0);
        });
    }
}

/** Starts the CLI server, asking console users before choosing another port when the requested one is taken. */
async function listenOrOfferAnotherPort(app: AppServer): Promise<string> {
    const { port } = app.options;
    try {
        return await app.listen();
    } catch (e) {
        if (!isPortInUse(e))
            throw e;
    }
    console.warn(`Port ${port} is in use, perhaps by another copy of Strataq.`);
    console.warn('WARNING: Strataq is not designed to run two instances at the same time.');
    if (!process.stdin.isTTY) {
        console.error('Stop the other program, or choose another port with --port N.');
        process.exit(1);
    }
    const input = createInterface({ input: process.stdin, output: process.stdout });
    const answer = await input.question('Start on another port anyway? [y/N] ').finally(() => input.close());
    if (!/^(y|yes)$/i.test(answer.trim()))
        process.exit(1);
    for (let next = port + 1; next <= 65535; next++) {
        try {
            return await app.listen(next);
        } catch (e) {
            if (!isPortInUse(e))
                throw e;
        }
    }
    // Let the OS choose when no higher port is available.
    return app.listen(0);
}

/** Identifies the bind failure for which the CLI can offer another port. */
function isPortInUse(error: unknown) {
    return error instanceof Error && 'code' in error && error.code === 'EADDRINUSE';
}

const HELP = `Strataq server: the OpenAI- and Anthropic-compatible APIs and the web UI.

  --network-exposed auto|yes|no
                   whether other computers on the network may use Strataq. Without it, the choice saved on the
                   Models tab's Connect section counts, else auto. auto means yes with --auto-expose, else no
  --auto-expose    makes auto mean yes; the "Strataq in browser" launchers pass it
  --host ADDRESS   where to listen, which decides alone (without it: 127.0.0.1, this computer only, or all
                   addresses when other computers may use Strataq)
  --port N         port (default 8080, or $STRATAQ_PORT; 0 picks a free one)
  --checkout DIR   a source checkout of Strataq: its builds are the engines, and the Models tab can build
                   missing ones with its Build-engine script (the checkout's launchers pass it)
  --user-data DIR  folder of the model configuration files, <name>.json, and mcp.json (default:
                   $STRATAQ_USER_DATA, else the checkout's user-data folder, else %APPDATA%\\Strataq on
                   Windows and ~/.config/strataq on Linux)
  --logs DIR       folder for engine logs (default: <checkout>/logs, else <app-data>/logs)
  --app-data DIR   folder for downloaded engines and the downloads' state (default: %LOCALAPPDATA%\\Strataq on
                   Windows, ~/.local/share/strataq on Linux)
  --models DIR     where downloaded models go unless you choose another folder (default: ~/Strataq/models)
  --default-chat-work-folder DIR
                   the Chat tab's starting working folder, with --grant-agent-access (default: ~/Strataq/work)
  --api-key KEY    key that clients on other computers, and web pages of other sites on any computer, must send
                   (or $STRATAQ_API_KEY). Without it, Strataq makes a key when other computers may first use it,
                   saves it in the user-data folder and shows it on the Connect section, where requiring it can be
                   turned off; pages of other sites are then refused
  --mcp FILE       the MCP servers whose tools the Chat tab can use, in Claude Desktop's format
                   (default: <user-data>/mcp.json)
  --load NAME            load the model named by this configuration at start
  --open                 open the page in the browser
  --grant-agent-access   allow the Chat tab's agent to run JS/TS scripts and access folders on this computer`;

void main();

import path from 'node:path';
import { parseArgs } from 'node:util';

import { AppServer } from './app.ts';
import { openInBrowser } from './http.ts';

/** Starts the Strataq server from the command line:
 *
 *      node src/server/main.ts [--port 8080] [--host 127.0.0.1] [--presets DIR] [--mcp FILE] [--load NAME] [--open]
 *
 *  Prints `Strataq is at <url>` once it listens (the desktop shell waits for that line). */
async function main() {
    const appFolder = path.resolve(import.meta.dirname, '../..');
    const { values: o } = parseArgs({
        options: {
            host: { type: 'string', default: '127.0.0.1' },
            port: { type: 'string', default: process.env.STRATAQ_PORT ?? '8080' },
            presets: { type: 'string', default: process.env.STRATAQ_PRESETS ?? path.dirname(appFolder) },
            logs: { type: 'string' },
            web: { type: 'string', default: path.join(appFolder, 'dist') },
            'api-key': { type: 'string', default: process.env.STRATAQ_API_KEY },
            mcp: { type: 'string' },
            load: { type: 'string' },
            open: { type: 'boolean', default: false },
            help: { type: 'boolean', default: false },
        },
    });
    if (o.help) {
        console.log(HELP);
        return;
    }
    const presetsFolder = path.resolve(o.presets);
    const app = new AppServer({
        host: o.host, port: Number(o.port), presetsFolder, apiKey: o['api-key'],
        mcpFile: o.mcp && path.resolve(o.mcp),
        logsFolder: path.resolve(o.logs ?? path.join(presetsFolder, 'logs')), webRoot: path.resolve(o.web),
        benchmarksFolder: path.join(path.dirname(appFolder), 'benchmarks'),
    });
    const url = await app.listen();
    console.log(`Strataq is at ${url}`);
    console.log(`Presets: ${presetsFolder}`);
    if (o.host !== '127.0.0.1' && o.host !== 'localhost' && !o['api-key'])
        console.warn('Warning: other computers can reach this server and no --api-key is set.');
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

const HELP = `Strataq server: the OpenAI- and Anthropic-compatible APIs and the web UI.

  --host ADDRESS   where to listen (default 127.0.0.1: this computer only)
  --port N         port (default 8080, or $STRATAQ_PORT; 0 picks a free one)
  --presets DIR    folder of the preset files, strata-<name>.json (default: the repository folder)
  --logs DIR       folder for engine logs (default: <presets>/logs)
  --api-key KEY    key that clients on other computers must send (or $STRATAQ_API_KEY)
  --mcp FILE       the MCP servers whose tools the Chat tab can use, in Claude Desktop's format
                   (default: <presets>/mcp.json)
  --load NAME      load this preset's model at start
  --open           open the page in the browser`;

void main();

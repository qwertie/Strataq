// Starts the demo: `npm start -- [--port 8787] [--data DIR] [--folder DIR] [--open]` in `demo/`.
import { spawn } from 'node:child_process';
import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

import { makeClaudeCodeHarness, makeCodexHarness } from 'agentic-react-chat/harness-node';
import { createServer as createViteServer, type ViteDevServer } from 'vite';

import { makeDemoServer } from './demo-server.js';

const demoDir = fileURLToPath(new URL('..', import.meta.url));
const { values: args } = parseArgs({
    options: {
        port: { type: 'string', default: '8787' },
        data: { type: 'string', default: path.join(demoDir, 'data') },
        folder: { type: 'string' },
        open: { type: 'boolean', default: false },
    },
});
const dataDir = path.resolve(args.data);
const defaultFolder = path.resolve(args.folder ?? path.join(dataDir, 'workspace'));
await mkdir(defaultFolder, { recursive: true });

let vite: ViteDevServer | undefined;
const demo = makeDemoServer({
    dataDir,
    defaultFolder,
    harnesses: [makeClaudeCodeHarness({ cwd: defaultFolder }), makeCodexHarness({ cwd: defaultFolder })],
    servePage: (req, res) => vite?.middlewares(req, res),
});
vite = await createViteServer({
    configFile: path.join(demoDir, 'vite.config.ts'),
    server: { middlewareMode: true, ws: { server: demo.server } },
    appType: 'spa',
});

const port = Number(args.port);
const url = `http://localhost:${port}/`;
demo.server.on('error', (error: NodeJS.ErrnoException) => {
    if (error.code !== 'EADDRINUSE') {
        throw error;
    }
    // Most likely the demo is already running, so show it instead of starting another
    console.error(`Port ${port} is in use (is the demo already running?). Use --port to pick another.`);
    if (args.open) {
        openInBrowser(url);
    }
    void vite?.close().finally(() => process.exit(1));
});
demo.server.listen(port, '127.0.0.1', () => {
    console.log(`agentic-react-chat demo: ${url}`);
    console.log(`Data: ${dataDir}`);
    console.log(`Default working folder: ${defaultFolder}`);
    if (args.open) {
        openInBrowser(url);
    }
});

for (const signal of ['SIGINT', 'SIGTERM'] as const) {
    process.once(signal, () => {
        void Promise.allSettled([demo.close(), vite?.close()]).then(() => process.exit(0));
    });
}

function openInBrowser(url: string) {
    const [command, ...commandArgs] = process.platform === 'win32' ? ['cmd', '/c', 'start', '""', url]
        : [process.platform === 'darwin' ? 'open' : 'xdg-open', url];
    spawn(command, commandArgs, { detached: true, stdio: 'ignore' }).on('error', () => {}).unref();
}

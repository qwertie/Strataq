import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
    ArcViewModel, connectEngine, getTurnText, makeMemorySettingsStorage, pairDevice, type AgentHarness,
    type RemoteEngine,
} from 'agentic-react-chat';
import { isFileServingAllowed, normalizePath, resolveConfig } from 'vite';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { WebSocket, type ClientOptions } from 'ws';

import { CLI_HARNESSES, DEFAULT_SETTINGS, ENGINE_PATH, type DemoSettings } from '../shared/api.js';
import { makeDemoServer, type DemoServer } from './demo-server.js';

const cleanups: (() => Promise<unknown>)[] = [];
afterEach(async () => {
    await Promise.all(cleanups.splice(0).map(cleanup => cleanup()));
});

describe('demo server', () => {
    it('runs conversations and keeps them in its data folder across restarts', async () => {
        const dataDir = await makeTempDir();
        const first = await startServer({ dataDir });
        const thread = (await openApp(first)).active!;
        await thread.send('Hello');
        await vi.waitFor(() => expect(thread.turns.map(getTurnText)).toEqual(['Hello', 'Hi from a']));
        await vi.waitFor(() => expect(thread.isBusy).toBe(false));
        await first.demo.close();

        const vm = await openApp(await startServer({ dataDir }));
        expect(vm.catalog.threads.map(meta => meta.title)).toEqual(['Hello']);
        expect(vm.active!.turns.map(getTurnText)).toEqual(['Hello', 'Hi from a']);
    });

    it('saves settings and offers their agents to open pages', async () => {
        const dataDir = await makeTempDir();
        const server = await startServer({ dataDir });
        const vm = await openApp(server);
        expect(await getSettings(vm)).toEqual(DEFAULT_SETTINGS);
        const next = { ...DEFAULT_SETTINGS, harnesses: ['openai'] };
        await (vm.engine as RemoteEngine).call('demo.setSettings', [next]);
        await vi.waitFor(() => expect(vm.models.harnesses.map(harness => harness.id)).toEqual(['openai']));
        await server.demo.close();
        expect(await getSettings(await openApp(await startServer({ dataDir })))).toEqual(next);
    });

    it('Bug_2026_12_demoSettingsMigration retains the API and harnesses saved in the flat format', async () => {
        const dataDir = await makeTempDir();
        await writeFile(path.join(dataDir, 'settings.json'), JSON.stringify({
            apiKind: 'openai', apiBaseUrl: 'http://localhost:8080/v1', apiKey: 'test-key', apiModel: 'local-model',
            apiSubagents: false, hostedHarnesses: ['codex'],
        }));
        expect(await getSettings(await openApp(await startServer({ dataDir })))).toEqual({
            harnesses: ['codex', 'openai'],
            openai: { baseUrl: 'http://localhost:8080/v1', apiKey: 'test-key', model: 'local-model', subagents: false },
            anthropic: DEFAULT_SETTINGS.anthropic,
        });
    });

    it('trusts only its own pages; others must be paired', async () => {
        const server = await startServer();
        const refused = 'Pair this device';
        await expect(connect(server, { origin: 'https://evil.example' })).rejects.toThrow(refused);
        await expect(connect(server, { headers: { host: 'evil.example' } })).rejects.toThrow(refused);
        const token = await pairDevice({ url: server.socketUrl }, server.demo.backend.makePairingCode(), 'Phone');
        await connect(server, { headers: { host: 'desktop.lan' } }, token);
        await connect(server, { origin: `http://127.0.0.1:${server.port}` });
    });
});

it('lets Vite serve the page\'s source, but not the data folder', async () => {
    const demoDir = fileURLToPath(new URL('..', import.meta.url));
    const config = await resolveConfig({ configFile: path.join(demoDir, 'vite.config.ts') }, 'serve');
    const isAllowed = (file: string) => (
        isFileServingAllowed(config, `/@fs/${normalizePath(path.join(demoDir, file))}`));
    expect(['web/main.tsx', 'shared/api.ts', '../src/index.ts'].map(isAllowed)).toEqual([true, true, true]);
    expect(['data/machines.json', 'data/settings.json', '../package.json'].map(isAllowed))
        .toEqual([false, false, false]);
});

/** Connects with headers that a browser wouldn't let a page set. */
async function connect(server: TestServer, options: ClientOptions, token?: string): Promise<void> {
    const engine = await connectEngine({
        token,
        connect: () => new Promise((resolve, reject) => {
            const socket = new WebSocket(server.socketUrl, options);
            socket.on('open', () => resolve(socket));
            socket.on('error', reject);
        }),
    });
    await engine.dispose();
}

function getSettings(vm: ArcViewModel): Promise<DemoSettings> {
    return (vm.engine as RemoteEngine).call<DemoSettings>('demo.getSettings');
}

interface TestServer {
    demo: DemoServer;
    port: number;
    socketUrl: string;
}

async function startServer(options: { dataDir?: string } = {}): Promise<TestServer> {
    const demo = await makeDemoServer({
        dataDir: options.dataDir ?? await makeTempDir(),
        defaultFolder: await makeTempDir(),
        cliHarnesses: CLI_HARNESSES.map(harness => makeFakeHarness(harness.id)),
    });
    await new Promise<void>(resolve => demo.server.listen(0, '127.0.0.1', resolve));
    cleanups.push(() => demo.server.listening ? demo.close() : Promise.resolve());
    const { port } = demo.server.address() as AddressInfo;
    return { demo, port, socketUrl: `ws://127.0.0.1:${port}${ENGINE_PATH}` };
}

/** Opens an app as the page does. */
async function openApp(server: TestServer): Promise<ArcViewModel> {
    const engine = await connectEngine({ url: server.socketUrl });
    cleanups.push(() => engine.dispose());
    const vm = new ArcViewModel({ engine, tabStorage: makeMemorySettingsStorage() });
    await vm.init();
    return vm;
}

async function makeTempDir(): Promise<string> {
    const dir = await mkdtemp(path.join(os.tmpdir(), 'arc-demo-test-'));
    cleanups.push(() => rm(dir, { recursive: true, force: true }));
    return dir;
}

function makeFakeHarness(id: string): AgentHarness {
    return {
        id,
        openSession: () => ({
            async *run() {
                yield { kind: 'content', text: 'Hi from a' };
            },
        }),
    };
}

import { EventEmitter } from 'node:events';
import { mkdtemp, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { AppServer } from '../src/server/app.ts';
import { LoadedModel } from '../src/server/model.ts';
import { getFolders } from '../src/server/user-folders.ts';

describe('AppServer', () => {
    let folder: string;
    let server: AppServer;
    beforeEach(async () => {
        folder = await mkdtemp(path.join(tmpdir(), 'strataq-test-'));
        server = new AppServer({
            host: '127.0.0.1', port: 0, folders: getFolders({ userData: folder, appData: folder }), webRoot: folder,
        });
    });
    afterEach(async () => {
        vi.restoreAllMocks();
        await rm(folder, { recursive: true, force: true });
    });

    it('refuses to save or rename a model configuration over a different one', async () => {
        await server.configs.save('a', { engine: 'a.exe' });
        await server.configs.save('b', { engine: 'b.exe' });
        await expect(server.configs.save('a', { engine: 'new.exe' })).rejects.toThrow('already a model configuration');
        await expect(server.configs.save('a', {}, 'b')).rejects.toThrow('already a model configuration');
        await server.configs.save('a', { engine: 'edited.exe' }, 'a');
        await server.configs.save('c', {}, 'b');
        expect((await readdir(folder)).sort()).toEqual(['a.json', 'c.json']);
        expect((await server.configs.get('a')).config.engine).toBe('edited.exe');
    });

    it('keeps the tool server list out of the model configurations', async () => {
        await writeFile(path.join(folder, 'mcp.json'), '{"mcpServers": {}}');
        await server.configs.save('a', {});
        expect((await server.configs.list()).map(e => e.name)).toEqual(['a']);
        await expect(server.configs.save('MCP', {})).rejects.toThrow('tool servers');
    });

    it('reads a model configuration file that starts with a byte-order mark', async () => {
        await writeFile(path.join(folder, 'bom.json'), '\uFEFF{"args": ["--rows", "4"]}');
        expect((await server.configs.get('bom')).config.args).toEqual(['--rows', '4']);
    });

    it('saves pool sizes as the engine has them', async () => {
        await server.configs.save('m', { args: ['--gpu-mib', '1000,2000', '--rows', '4'] });
        const engine = Object.assign(new EventEmitter(), { isRunning: true, maxContext: 8192, info: {}, caps: [] });
        vi.spyOn(LoadedModel, 'load').mockImplementation(async entry =>
            Object.assign(Object.create(LoadedModel.prototype), { entry, engine, family: 'qwen38' }));
        await server.load('m');
        const settings = { 'gpu-mib': '1000,2512', 'ram-mib': 30208, rows: 4 };
        // (saveLiveSettings is private: the route around it needs a running engine)
        await server['saveLiveSettings']({ 'gpu-mib': '1000,2500', 'ram-mib': 30000, shared_memory: 'on' },
            settings);
        expect((await server.configs.get('m')).config.args)
            .toEqual(['--gpu-mib', '1000,2512', '--rows', '4', '--ram-mib', '30208']);
    });

    it.each(['exit', 'unload'])('clears engine loading status on %s', async action => {
        await server.configs.save('m', {});
        const engine = Object.assign(new EventEmitter(), { isRunning: true, maxContext: 8192, info: {}, caps: [],
            describeStop: (what: string) => ({ message: `${what} (exit code 3).`, log: ['the log'] }) });
        vi.spyOn(LoadedModel, 'load').mockImplementation(async entry =>
            Object.assign(Object.create(LoadedModel.prototype), { entry, engine, family: 'qwen38' }));
        await server.load('m');
        Object.assign(engine, { status: 'Loading the experts: 42%', stop: vi.fn() });
        expect(server.getStatus().model?.engineStatus).toBe('Loading the experts: 42%');
        if (action === 'exit') {
            engine.isRunning = false;
            engine.emit('exit', 3);
        } else {
            await server.unload();
        }
        const status = server.getStatus();
        expect(status.model).toBeUndefined();
        if (action === 'exit')
            expect(status.modelError).toMatchObject({ message: expect.stringContaining('exit code 3'),
                log: ['the log'] });
        await finishDownload();
        expect(server.getStatus().modelError).toBe(status.modelError);
    });

    it('counts finished downloads and forgets the error of a load that a download may have fixed', async () => {
        await server.configs.save('m', {});
        vi.spyOn(LoadedModel, 'load').mockRejectedValue(new Error('The engine is not on this computer yet.'));
        await expect(server.load('m')).rejects.toThrow('not on this computer yet');
        expect(server.getStatus()).toMatchObject({
            modelError: { message: expect.stringContaining('not on this computer yet') }, finishedDownloads: 0 });
        await finishDownload();
        const status = server.getStatus();
        expect(status.modelError).toBeUndefined();
        expect(status.finishedDownloads).toBe(1);
    });

    it('shows a running engine error in the Models tab status', async () => {
        await server.configs.save('m', {});
        const engine = Object.assign(new EventEmitter(), { isRunning: true, maxContext: 8192, info: {}, caps: [],
            problem: { message: 'expert upload failed', log: ['error: expert upload failed'] } });
        vi.spyOn(LoadedModel, 'load').mockImplementation(async entry =>
            Object.assign(Object.create(LoadedModel.prototype), { entry, engine, family: 'qwen' }));
        await server.load('m');
        expect(server.getStatus().modelError).toBe(engine.problem);
    });

    it('keeps unrelated load failures visible when downloads finish', async () => {
        await server.configs.save('m', {});
        vi.spyOn(LoadedModel, 'load').mockImplementation(async (_entry, _logs, _engines, log) => {
            log?.('Reading the model weights');
            expect(server.getStatus().loadingStep).toBe('Reading the model weights');
            throw new Error('Out of memory');
        });
        await expect(server.load('m')).rejects.toThrow('Out of memory');
        expect(server.getStatus().loadingStep).toBeUndefined();
        expect(server.getStatus().loading).toBeUndefined();
        await finishDownload();
        expect(server.getStatus().modelError?.message).toContain('Out of memory');
    });

    /** Completes a download from an existing file without using the network. */
    async function finishDownload() {
        const file = path.join(folder, 'engines.zip');
        await writeFile(file, 'x');
        await server.downloads.whenFinished(
            server.downloads.add({ title: 'Engines', folder, items: [{ file, link: { url: 'http://x', size: 1 } }] }));
    }
});

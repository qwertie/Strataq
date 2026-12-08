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
            host: '127.0.0.1', port: 0, folders: getFolders({ presets: folder, appData: folder }), webRoot: folder,
        });
    });
    afterEach(async () => {
        vi.restoreAllMocks();
        await rm(folder, { recursive: true, force: true });
    });

    it('refuses to save or rename a preset over a different one', async () => {
        await server.presets.save('a', { engine: 'a.exe' });
        await server.presets.save('b', { engine: 'b.exe' });
        await expect(server.presets.save('a', { engine: 'new.exe' })).rejects.toThrow('already a preset');
        await expect(server.presets.save('a', {}, 'b')).rejects.toThrow('already a preset');
        await server.presets.save('a', { engine: 'edited.exe' }, 'a');
        await server.presets.save('c', {}, 'b');
        expect((await readdir(folder)).sort()).toEqual(['strata-a.json', 'strata-c.json']);
        expect((await server.presets.get('a')).preset.engine).toBe('edited.exe');
    });

    it('reads a preset file that starts with a byte-order mark', async () => {
        await writeFile(path.join(folder, 'strata-bom.json'), '\uFEFF{"args": ["--rows", "4"]}');
        expect((await server.presets.get('bom')).preset.args).toEqual(['--rows', '4']);
    });

    it('saves a GPU pool as every card\'s size, and pool sizes as the engine has them', async () => {
        await server.presets.save('m', { args: ['--gpu-mib', '1000,2000', '--rows', '4'] });
        const engine = Object.assign(new EventEmitter(), { isRunning: true, maxContext: 8192, info: {}, caps: [] });
        vi.spyOn(LoadedModel, 'load').mockImplementation(async entry =>
            Object.assign(Object.create(LoadedModel.prototype), { entry, engine, family: 'qwen38' }));
        await server.load('m');
        const settings = { 'memory_mib.gpu0': 1000, 'memory_mib.gpu1': 2512, 'memory_mib.ram': 30208, rows: 4 };
        // (saveLiveSettings is private: the route around it needs a running engine)
        await server['saveLiveSettings']({ 'memory_mib.gpu1': 2500, 'memory_mib.ram': 30000, shared_memory: 'on' },
            settings);
        expect((await server.presets.get('m')).preset.args)
            .toEqual(['--gpu-mib', '1000,2512', '--rows', '4', '--ram-mib', '30208']);
    });

    it('stops reporting a model as loaded when its engine stops by itself', async () => {
        await server.presets.save('m', {});
        const engine = Object.assign(new EventEmitter(), { isRunning: true, maxContext: 8192, info: {}, caps: [] });
        vi.spyOn(LoadedModel, 'load').mockImplementation(async entry =>
            Object.assign(Object.create(LoadedModel.prototype), { entry, engine, family: 'qwen38' }));
        await server.load('m');
        expect(server.getStatus().model?.preset).toBe('m');
        engine.isRunning = false;
        engine.emit('exit', 3);
        const status = server.getStatus();
        expect(status.model).toBeUndefined();
        expect(status.modelError).toContain('exit code 3');
    });
});

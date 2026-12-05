import { EventEmitter } from 'node:events';
import { mkdtemp, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { AppServer } from '../src/server/app.ts';
import { LoadedModel } from '../src/server/model.ts';

describe('AppServer', () => {
    let folder: string;
    let server: AppServer;
    beforeEach(async () => {
        folder = await mkdtemp(path.join(tmpdir(), 'strataq-test-'));
        server = new AppServer({
            host: '127.0.0.1', port: 0, presetsFolder: folder, logsFolder: folder, webRoot: folder,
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

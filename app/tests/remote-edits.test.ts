import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { getNewModelConfig, type ModelConfig } from '../src/base/model-configs.ts';
import { AppServer } from '../src/server/app.ts';
import { isNetworkPath } from '../src/server/remote-edits.ts';
import { getFolders } from '../src/server/user-folders.ts';

/** Whether the requests of a test come from another computer, as the server tells by their socket. */
let fromOtherComputer = false;
vi.mock('../src/server/network.ts', async importOriginal => ({
    ...await importOriginal<typeof import('../src/server/network.ts')>(),
    isFromThisComputer: () => !fromOtherComputer,
}));

describe('model configuration edits from other computers', () => {
    let folder: string, url: string, modelFile: string;
    const saved: ModelConfig = { model: 'm.gguf', args: ['--max-context', '8192'], gpu: 0 };
    beforeEach(async () => {
        folder = await mkdtemp(path.join(tmpdir(), 'strataq-remote-'));
        modelFile = path.join(folder, 'm.gguf');
        await writeFile(modelFile, '');
        await writeFile(path.join(folder, 'a.json'), JSON.stringify(saved));
        const server = new AppServer({ host: '127.0.0.1', port: 0, apiKey: 'key',
            folders: getFolders({ userData: folder, appData: folder }), webRoot: folder });
        url = await server.listen();
        fromOtherComputer = true;
    });
    afterEach(async () => {
        fromOtherComputer = false;
        await rm(folder, { recursive: true, force: true });
    });

    /** Saves model configuration `name` (a new one unless `oldName` is given); gets the answer's status and message. */
    async function save(name: string, config: ModelConfig, oldName?: string) {
        const res = await fetch(`${url}/api/model-configs/${name}`, { method: 'PUT',
            headers: { Authorization: 'Bearer key' }, body: JSON.stringify({ config, oldName }) });
        return [res.status, (await res.json() as { error?: { message: string } }).error?.message];
    }

    it('refuses changes to programs, library folders and engine arguments', async () => {
        for (const change of [{ exe: 'calc.exe' }, { args: ['--max-context', '4096'] }, { lib_dirs: ['C:\\x'] },
            { env: { PATH: 'C:\\x' } }, { cwd: '..' }, { log: 'x.log' }, { vision: { exe: 'calc.exe' } },
            { unknown_key: 1 }]) {
            const [status, message] = await save('a', { ...saved, ...change }, 'a');
            expect(status).toBe(403);
            expect(message).toContain('only on the computer that runs Strataq');
        }
        expect(JSON.parse(await readFile(path.join(folder, 'a.json'), 'utf8'))).toEqual(saved);
    });

    it('accepts changes to the other fields, and new model configurations of them', async () => {
        expect(await save('a', { ...saved, gpu: [0, 1], parallel: 4, vision: { mmproj: 'm.gguf' } }, 'a'))
            .toEqual([200, undefined]);
        expect(await save('b', { ...getNewModelConfig(), model: modelFile })).toEqual([200, undefined]);
        expect((await save('c', { ...getNewModelConfig(), model: modelFile, exe: 'calc.exe' }))[0]).toBe(403);
    });

    it('refuses paths on other computers and paths to nothing', async () => {
        for (const model of ['\\\\server\\share\\m.gguf', '//server/share/m.gguf', 'missing.gguf']) {
            const [status, message] = await save('a', { ...saved, model }, 'a');
            expect(status).toBe(403);
            expect(message).toContain(model);
        }
        expect((await save('a', { ...saved, tokenizer: 'm.gguf' }, 'a'))[0]).toBe(403);
        expect(isNetworkPath('\\\\?\\UNC\\server\\share\\m.gguf')).toBe(true);
        expect(isNetworkPath('\\\\?\\C:\\models\\m.gguf')).toBe(false);
        expect(isNetworkPath('\\??\\UNC\\server\\share\\m.gguf')).toBe(true);
        expect(isNetworkPath('C:\\models\\m.gguf')).toBe(false);
    });

    it('refuses unexpected sections and prototype keys', async () => {
        for (const change of [JSON.parse('{"__proto__":{"exe":"calc.exe"}}'),
            { vision: [] }, { vision: { args: ['--anything'] } }, { constructor: { exe: 'calc.exe' } }]) {
            expect((await save('a', { ...saved, ...change }, 'a'))[0]).toBe(403);
        }
        expect((await save('a', { ...getNewModelConfig(), model: modelFile }))[0]).toBe(400);
    });

    it('lets this computer change anything', async () => {
        fromOtherComputer = false;
        expect(await save('a', { ...saved, exe: 'engine.exe', lib_dirs: ['libs'], model: '//server/share/m.gguf' },
            'a')).toEqual([200, undefined]);
    });

    it('tells the page whether it is on another computer', async () => {
        const list = async () => (await (await fetch(`${url}/api/model-configs`,
            { headers: { Authorization: 'Bearer key' } })).json() as { fromOtherComputer: boolean }).fromOtherComputer;
        expect(await list()).toBe(true);
        fromOtherComputer = false;
        expect(await list()).toBe(false);
    });
});

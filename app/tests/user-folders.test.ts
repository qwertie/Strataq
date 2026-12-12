import { existsSync, mkdirSync, mkdtempSync, renameSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { describe, expect, it, vi } from 'vitest';

import { getEngineFolders, getFolders, getUserFolders } from '../src/server/user-folders.ts';

vi.mock('node:fs', async importOriginal => {
    const actual = await importOriginal<typeof import('node:fs')>();
    return { ...actual, renameSync: vi.fn(actual.renameSync) };
});

describe('getFolders', () => {
    it('keeps model configurations and logs in a checkout, and the rest in the user\'s folders', () => {
        const checkout = path.resolve('strataq');
        const user = getUserFolders();
        expect(getFolders({ checkout })).toEqual({ checkout, userData: path.join(checkout, 'user-data'),
            logs: path.join(checkout, 'logs'), appData: user.appData, models: user.models, work: user.work });
        expect(getEngineFolders(getFolders({ checkout, appData: path.join(tmpdir(), 'strataq-unused-folders') })))
            .toEqual({ checkout, downloads: path.join(tmpdir(), 'strataq-unused-folders', 'engines'),
                gpuLibraries: path.join(tmpdir(), 'strataq-unused-folders', 'gpu') });
    });

    it('uses the user\'s folders without a checkout, and the folders it is given', () => {
        const user = getUserFolders();
        expect(getFolders({})).toEqual({ checkout: undefined, userData: user.userData, appData: user.appData,
            logs: path.join(user.appData, 'logs'), models: user.models, work: user.work });
        const data = path.resolve('data');
        expect(getFolders({ userData: 'p', appData: data, models: 'm' })).toMatchObject({ userData: path.resolve('p'),
            logs: path.join(data, 'logs'), models: path.resolve('m') });
    });
});

describe('getEngineFolders', () => {
    it.runIf(process.platform === 'win32').each([false, true])(
        'handles a failed rename (another process finished: %s)', async raced => {
        const appData = mkdtempSync(path.join(tmpdir(), 'strataq-folders-'));
        const old = path.join(appData, 'gpu-libraries'), folder = path.join(appData, 'gpu');
        const actual = await vi.importActual<typeof import('node:fs')>('node:fs');
        try {
            mkdirSync(old);
            vi.mocked(renameSync).mockImplementationOnce(() => {
                if (raced)
                    actual.renameSync(old, folder);
                throw new Error('rename failed');
            });
            expect(getEngineFolders(getFolders({ appData })).gpuLibraries).toBe(raced ? folder : old);
        } finally {
            vi.mocked(renameSync).mockReset().mockImplementation(actual.renameSync);
            rmSync(appData, { recursive: true, force: true });
        }
    });

    it('keeps existing GPU libraries available during migration', () => {
        const appData = mkdtempSync(path.join(tmpdir(), 'strataq-folders-'));
        try {
            mkdirSync(path.join(appData, 'gpu-libraries', 'rocm-10.2.0'), { recursive: true });
            const folders = getEngineFolders(getFolders({ appData }));
            const moved = process.platform === 'win32';
            expect(folders.gpuLibraries).toBe(path.join(appData, moved ? 'gpu' : 'gpu-libraries'));
            expect(existsSync(path.join(folders.gpuLibraries, 'rocm-10.2.0'))).toBe(true);
            expect(existsSync(path.join(appData, 'gpu-libraries'))).toBe(!moved);
        } finally {
            rmSync(appData, { recursive: true, force: true });
        }
    });
});

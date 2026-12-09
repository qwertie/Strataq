import { existsSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';

import { getEngineFolders, getFolders, getUserFolders } from '../src/server/user-folders.ts';

describe('getFolders', () => {
    it('keeps model configurations and logs in a checkout, and the rest in the user\'s folders', () => {
        const checkout = path.resolve('strataq');
        const user = getUserFolders();
        expect(getFolders({ checkout })).toEqual({ checkout, userData: path.join(checkout, 'user-data'),
            logs: path.join(checkout, 'logs'), appData: user.appData, models: user.models });
        expect(getEngineFolders(getFolders({ checkout })))
            .toEqual({ checkout, downloads: path.join(user.appData, 'engines'),
                gpuLibraries: path.join(user.appData, 'gpu') });
    });

    it('uses the user\'s folders without a checkout, and the folders it is given', () => {
        const user = getUserFolders();
        expect(getFolders({})).toEqual({ checkout: undefined, userData: user.userData, appData: user.appData,
            logs: path.join(user.appData, 'logs'), models: user.models });
        const data = path.resolve('data');
        expect(getFolders({ userData: 'p', appData: data, models: 'm' })).toMatchObject({ userData: path.resolve('p'),
            logs: path.join(data, 'logs'), models: path.resolve('m') });
    });
});

describe('getEngineFolders', () => {
    it('moves the GPU libraries of 0.2.60\'s release candidates to the shorter folder', () => {
        const appData = mkdtempSync(path.join(tmpdir(), 'strataq-folders-'));
        try {
            mkdirSync(path.join(appData, 'gpu-libraries', 'rocm-10.2.0'), { recursive: true });
            const folders = getEngineFolders(getFolders({ appData }));
            expect(folders.gpuLibraries).toBe(path.join(appData, 'gpu'));
            expect(existsSync(path.join(appData, 'gpu', 'rocm-10.2.0'))).toBe(true);
            expect(existsSync(path.join(appData, 'gpu-libraries'))).toBe(false);
        } finally {
            rmSync(appData, { recursive: true, force: true });
        }
    });
});

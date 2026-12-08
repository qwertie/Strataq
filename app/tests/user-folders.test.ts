import path from 'node:path';
import { describe, expect, it } from 'vitest';

import { getEngineFolders, getFolders, getUserFolders } from '../src/server/user-folders.ts';

describe('getFolders', () => {
    it('keeps presets and logs in a checkout, and the rest in the user\'s folders', () => {
        const checkout = path.resolve('strataq');
        const user = getUserFolders();
        expect(getFolders({ checkout })).toEqual({ checkout, presets: checkout, logs: path.join(checkout, 'logs'),
            appData: user.appData, models: user.models });
        expect(getEngineFolders(getFolders({ checkout })))
            .toEqual({ checkout, downloads: path.join(user.appData, 'engines') });
    });

    it('uses the user\'s folders without a checkout, and the folders it is given', () => {
        const user = getUserFolders();
        expect(getFolders({})).toEqual({ checkout: undefined, presets: user.presets, appData: user.appData,
            logs: path.join(user.appData, 'logs'), models: user.models });
        const data = path.resolve('data');
        expect(getFolders({ presets: 'p', appData: data, models: 'm' })).toMatchObject({ presets: path.resolve('p'),
            logs: path.join(data, 'logs'), models: path.resolve('m') });
    });
});

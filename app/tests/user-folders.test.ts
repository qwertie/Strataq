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
                gpuLibraries: path.join(user.appData, 'gpu-libraries') });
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

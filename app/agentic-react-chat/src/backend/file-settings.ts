import { readFileSync } from 'node:fs';
import path from 'node:path';

import { makeDiskFiles } from '../store/file-store.js';
import type { SettingsStorage } from '../store/settings-store.js';

/** Keeps settings in the JSON file `file`. */
export function makeFileSettingsStorage(file: string): SettingsStorage {
    const files = makeDiskFiles(path.dirname(file));
    return {
        load() {
            try {
                const parsed: unknown = JSON.parse(readFileSync(file, 'utf8'));
                return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? { ...parsed } : {};
            } catch {
                return {};
            }
        },
        save: values => files.write(path.basename(file), new TextEncoder().encode(JSON.stringify(values, null, 2))),
    };
}

import { readdirSync } from 'node:fs';
import path from 'node:path';

/** Lists the folders in `parent` whose names match `pattern`; none if it cannot be read. */
export function listFolders(parent: string, pattern = /^/): string[] {
    try {
        return readdirSync(parent, { withFileTypes: true }).filter(e => e.isDirectory() && pattern.test(e.name))
            .map(e => path.join(parent, e.name));
    } catch {
        return [];
    }
}

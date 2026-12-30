// Node only
import { mkdir, open, readdir, readFile, rename, rm, truncate } from 'node:fs/promises';
import { dirname, join } from 'node:path';

import type { ThreadStore } from '../types.js';
import { makeFolderStore } from './folder-store.js';
import type { StoreFiles } from './store-files.js';

/** Makes a `ThreadStore` that keeps each conversation in a folder of its own under `dir`, in the
 *  format of `makeFolderStore`. Only one process should use `dir` at a time. */
export function makeFileStore(dir: string): ThreadStore {
    return makeFolderStore(makeDiskFiles(dir));
}

/** Makes `StoreFiles` that are files on disk under `dir`. */
export function makeDiskFiles(dir: string): StoreFiles {
    return {
        root: dir.replaceAll('\\', '/'),
        list: async folder => await readdir(join(dir, folder)).catch(ignoreMissing) ?? [],
        async read(path, start, end) {
            if (start === undefined) {
                return readFile(join(dir, path)).catch(ignoreMissing);
            }
            const file = await open(join(dir, path)).catch(ignoreMissing);
            try {
                const size = Math.min((await file?.stat())?.size ?? 0, end ?? Infinity) - start;
                const result = await file?.read(new Uint8Array(Math.max(0, size)), 0, Math.max(0, size), start);
                return result?.buffer.subarray(0, result.bytesRead);
            } finally {
                await file?.close();
            }
        },
        async write(path, data) {
            const target = join(dir, path);
            await mkdir(dirname(target), { recursive: true });
            // A crash can't leave half a file this way, nor a power failure an empty one
            const file = await open(`${target}.tmp`, 'w');
            try {
                await file.writeFile(data);
                await file.sync();
            } finally {
                await file.close();
            }
            await rename(`${target}.tmp`, target);
        },
        async append(path, data) {
            const target = join(dir, path);
            await mkdir(dirname(target), { recursive: true });
            const file = await open(target, 'a');
            try {
                const { size } = await file.stat();
                await file.appendFile(data);
                await file.sync();
                return size;
            } finally {
                await file.close();
            }
        },
        truncate: (path, size) => truncate(join(dir, path), size),
        async move(from, to) {
            await mkdir(dirname(join(dir, to)), { recursive: true });
            await rename(join(dir, from), join(dir, to));
        },
        remove: path => rm(join(dir, path), { recursive: true, force: true }),
    };
}

function ignoreMissing(error: unknown): undefined {
    const { code } = error as NodeJS.ErrnoException;
    // ENOTDIR: a file is where a folder would be
    if (code !== 'ENOENT' && code !== 'ENOTDIR') {
        throw error;
    }
    return undefined;
}

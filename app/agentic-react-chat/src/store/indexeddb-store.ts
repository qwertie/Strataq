import type { ThreadStore } from '../types.js';
import { makeFolderStore } from './folder-store.js';
import { concatBytes, type StoreFiles } from './store-files.js';

/** Creates a `ThreadStore` that keeps conversations in the browser's IndexedDB, in the format of
 *  `makeFolderStore`. Tabs can share it. */
export function makeIndexedDBStore(dbName = 'agentic-react-chat'): ThreadStore {
    return makeFolderStore(makeIndexedDBFiles(dbName));
}

/** Holds the bytes of files in chunks, one for each `write` or `append`, by path and offset. */
const CHUNKS = 'chunks';
/** Holds, under its only key, the id of the tab that used the files last. */
const LAST_USER = 'lastUser';

type ChunkKey = [path: string, offset: number];

/** Makes `StoreFiles` that are kept in the IndexedDB database `dbName`. Tabs can share them only
 *  where `navigator.locks` exists: on HTTPS pages and `localhost`. */
export function makeIndexedDBFiles(dbName: string): StoreFiles {
    const tabId = `${Date.now()}-${Math.random()}`;
    let opening: Promise<IDBDatabase> | undefined;

    return {
        list: folder => run('readonly', async chunks => {
            const prefix = folder && `${folder}/`;
            const names: string[] = [];
            let cursor = await request(chunks.openKeyCursor(getRangeInside(folder)));
            while (cursor) {
                const [path] = cursor.key as ChunkKey;
                const name = path.slice(prefix.length).split('/')[0];
                names.push(name);
                // Skips to the next name: '0' follows '/', so this is after all paths inside `name`
                cursor.continue(path === prefix + name ? [path, Infinity] : [`${prefix}${name}0`]);
                cursor = await request(cursor.request as IDBRequest<IDBCursor | null>);
            }
            return [...new Set(names)];
        }),
        read: (path, start = 0, end = Infinity) => run('readonly', async chunks => {
            const first = await request(chunks.openKeyCursor(getChunkRange(path, 0, start + 1), 'prev'));
            if (!first) {
                return undefined;
            }
            const offset = (first.key as ChunkKey)[1];
            const found = await request<Uint8Array[]>(chunks.getAll(getChunkRange(path, offset, end)));
            return concatBytes(found).slice(start - offset, end - offset);
        }),
        write: (path, data) => run('readwrite', async chunks => {
            await request(chunks.delete(getChunkRange(path)));
            await request(chunks.put(data, [path, 0]));
        }),
        append: (path, data) => run('readwrite', async chunks => {
            const size = await getSize(chunks, path);
            await request(chunks.put(data, [path, size]));
            return size;
        }),
        truncate: (path, size) => run('readwrite', async chunks => {
            const last = await request(chunks.openCursor(getChunkRange(path, 0, size), 'prev'));
            await request(chunks.delete(getChunkRange(path, size)));
            if (last) {
                const [, offset] = last.key as ChunkKey;
                await request(chunks.put((last.value as Uint8Array).slice(0, size - offset), [path, offset]));
            }
        }),
        move: (from, to) => run('readwrite', async chunks => {
            const keys = await request(chunks.getAllKeys(getRangeInside(from))) as ChunkKey[];
            const values = await request<Uint8Array[]>(chunks.getAll(getRangeInside(from)));
            await request(chunks.delete(getRangeInside(from)));
            for (const [i, [path, offset]] of keys.entries()) {
                await request(chunks.put(values[i], [to + path.slice(from.length), offset]));
            }
        }),
        remove: path => run('readwrite', async chunks => {
            await request(chunks.delete(getChunkRange(path)));
            await request(chunks.delete(getRangeInside(path)));
        }),
        lock(task) {
            const locks = typeof navigator === 'undefined' ? undefined : navigator.locks;
            return locks ? locks.request(`arc-store:${dbName}`, lockCore) as ReturnType<typeof lockCore> : lockCore();

            async function lockCore() {
                const isStale = await run('readwrite', async users => {
                    const last = await request<string | undefined>(users.get(0));
                    if (last !== tabId) {
                        await request(users.put(tabId, 0));
                    }
                    return last !== tabId;
                }, LAST_USER);
                return task(isStale);
            }
        },
    };

    /** Runs `action` in a transaction, which ends once `action` awaits anything but requests. */
    async function run<T>(
        mode: IDBTransactionMode,
        action: (store: IDBObjectStore) => Promise<T>,
        storeName = CHUNKS,
    ): Promise<T> {
        opening ??= openDatabase(dbName).catch(error => {
            opening = undefined;
            throw error;
        });
        const transaction = (await opening).transaction(storeName, mode);
        const done = new Promise<void>((resolve, reject) => {
            transaction.oncomplete = () => resolve();
            transaction.onabort = () => reject(transaction.error ?? new Error('IndexedDB transaction aborted.'));
        });
        const [result] = await Promise.all([action(transaction.objectStore(storeName)), done]);
        return result;
    }
}

function openDatabase(name: string): Promise<IDBDatabase> {
    if (typeof indexedDB === 'undefined') {
        return Promise.reject(new Error('IndexedDB is not available in this environment.'));
    }
    // Version 1 had another format
    const opening = indexedDB.open(name, 2);
    opening.onupgradeneeded = () => {
        const db = opening.result;
        for (const old of [...db.objectStoreNames]) {
            db.deleteObjectStore(old);
        }
        db.createObjectStore(CHUNKS);
        db.createObjectStore(LAST_USER);
    };
    return request(opening);
}

/** The keys of the chunks of a file that start from `start` up to `end`, which is included only
 *  if it is `start`. */
function getChunkRange(path: string, start = 0, end = Infinity): IDBKeyRange {
    return IDBKeyRange.bound([path, start], [path, end], false, end > start && end < Infinity);
}

/** The keys of the chunks of all files inside `folder`. */
function getRangeInside(folder: string): IDBKeyRange {
    return folder ? IDBKeyRange.bound([`${folder}/`], [`${folder}0`]) : IDBKeyRange.lowerBound(['']);
}

async function getSize(chunks: IDBObjectStore, path: string): Promise<number> {
    const last = await request(chunks.openCursor(getChunkRange(path), 'prev'));
    return last ? (last.key as ChunkKey)[1] + (last.value as Uint8Array).length : 0;
}

function request<T>(req: IDBRequest<T>): Promise<T> {
    return new Promise<T>((resolve, reject) => {
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error ?? new Error('IndexedDB request failed.'));
    });
}

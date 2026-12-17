// Node only
import { mkdir, readdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import type { ChatTurn, ThreadAnnotations, ThreadMeta, ThreadStore } from '../types.js';
import { makeMemoryStore } from './memory-store.js';

type ThreadFile = 'meta' | 'turns' | 'annotations';

/** Makes a `ThreadStore` that keeps each thread in a folder under `dir` named by its id, holding
 *  `meta.json`, `turns.json` and `annotations.json`. On first use it loads every thread into
 *  memory, where it reads and searches them; each change rewrites the files it affects. */
export function makeFileStore(dir: string): ThreadStore {
    let loading: Promise<ThreadStore> | undefined;
    /** Changes run one at a time, each saved before the next starts. */
    let changing: Promise<unknown> = Promise.resolve();

    return {
        listThreads: async options => (await load()).listThreads(options),
        getThreadMeta: async id => (await load()).getThreadMeta(id),
        loadWindow: async (id, options) => (await load()).loadWindow(id, options),
        loadAllTurns: async id => (await load()).loadAllTurns(id),
        searchThreads: async (query, options) => (await load()).searchThreads(query, options),
        loadAnnotations: async id => (await load()).loadAnnotations(id),

        saveThreadMeta: meta => change(meta.id, ['meta'], store => store.saveThreadMeta(meta)),
        saveTurns: (id, turns) => change(id, ['meta', 'turns'], store => store.saveTurns(id, turns)),
        truncateFrom: (id, turnId) =>
            change(id, ['meta', 'turns', 'annotations'], store => store.truncateFrom(id, turnId)),
        saveAnnotations: (id, annotations) =>
            change(id, ['annotations'], store => store.saveAnnotations(id, annotations)),
        deleteThread: id => change(id, [], store => store.deleteThread(id)),
    };

    /** Applies `apply` in memory, then rewrites `files` of thread `id`, or deletes its folder if
     *  `files` is empty. If that fails, forgets the loaded threads so that the files are reloaded. */
    function change<T>(id: string, files: readonly ThreadFile[], apply: (store: ThreadStore) => Promise<T>) {
        const run = changing.then(async () => {
            const folder = join(dir, getFolderName(id));
            const store = await load();
            try {
                const result = await apply(store);
                await (files.length
                    ? writeThread(store, id, folder, files)
                    : rm(folder, { recursive: true, force: true }));
                return result;
            } catch (error) {
                loading = undefined;
                throw error;
            }
        });
        changing = run.catch(() => undefined);
        return run;
    }

    function load(): Promise<ThreadStore> {
        loading ??= loadThreads(dir).catch(error => {
            loading = undefined;
            throw error;
        });
        return loading;
    }
}

async function loadThreads(dir: string): Promise<ThreadStore> {
    const memory = makeMemoryStore();
    const entries = await readdir(dir, { withFileTypes: true }).catch(ignoreMissing);
    for (const entry of entries ?? []) {
        if (!entry.isDirectory()) {
            continue;
        }
        const id = getThreadId(entry.name);
        const folder = join(dir, entry.name);
        const meta = await readJson<ThreadMeta>(folder, 'meta');
        const turns = await readJson<ChatTurn[]>(folder, 'turns');
        const annotations = await readJson<ThreadAnnotations>(folder, 'annotations');
        if (meta) {
            await memory.saveThreadMeta(meta);
        }
        if (turns) {
            await memory.saveTurns(id, turns);
        }
        if (annotations) {
            await memory.saveAnnotations(id, annotations);
        }
    }
    return memory;
}

/** Returns the folder of thread `id`, marking capitals with `!` (`T1` -> `!t1`) so that ids that
 *  differ only in case get different folders on case-insensitive file systems. */
function getFolderName(id: string): string {
    if (!/^[\w-]+$/.test(id)) {
        throw new Error(`Invalid thread id for a file store: ${JSON.stringify(id)}`);
    }
    return id.replace(/[A-Z]/g, letter => `!${letter.toLowerCase()}`);
}

/** Reverses `getFolderName`. */
function getThreadId(folderName: string): string {
    return folderName.replace(/!([a-z])/g, (_, letter: string) => letter.toUpperCase());
}

/** Writes the current contents of `files` (skipping a missing meta) as JSON, each through a
 *  temporary file so that a crash can't leave half a file. */
async function writeThread(store: ThreadStore, id: string, folder: string, files: readonly ThreadFile[]) {
    await mkdir(folder, { recursive: true });
    for (const file of files) {
        const value = file === 'meta' ? await store.getThreadMeta(id)
            : file === 'turns' ? await store.loadAllTurns(id)
            : await store.loadAnnotations(id);
        if (value !== undefined) {
            const path = join(folder, `${file}.json`);
            await writeFile(`${path}.tmp`, JSON.stringify(value));
            await rename(`${path}.tmp`, path);
        }
    }
}

async function readJson<T>(folder: string, file: ThreadFile): Promise<T | undefined> {
    const text = await readFile(join(folder, `${file}.json`), 'utf8').catch(ignoreMissing);
    return text === undefined ? undefined : JSON.parse(text) as T;
}

function ignoreMissing(error: unknown): undefined {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
        throw error;
    }
    return undefined;
}

import type { ThreadStore } from '../types.js';
import { makeFolderStore } from './folder-store.js';
import { makeMemoryFiles } from './store-files.js';

/** Creates a `ThreadStore` in memory, e.g. for tests or conversations that needn't be kept. */
export function makeMemoryStore(): ThreadStore {
    return makeFolderStore(makeMemoryFiles());
}

/** Wraps `store` so that threads whose ids are in `unlisted` live in memory instead, left out of
 *  `listThreads` and `searchThreads`. */
export function makeUnlistedOverlay(
    store: ThreadStore,
    unlisted: ReadonlySet<string>,
    memory: ThreadStore,
): ThreadStore {
    const pick = (id: string) => (unlisted.has(id) ? memory : store);
    return {
        listThreads: options => store.listThreads(options),
        searchThreads: (query, options) => store.searchThreads(query, options),
        getThreadMeta: id => pick(id).getThreadMeta(id),
        saveThreadMeta: meta => pick(meta.id).saveThreadMeta(meta),
        deleteThread: id => pick(id).deleteThread(id),
        loadWindow: (id, options) => pick(id).loadWindow(id, options),
        loadAllTurns: id => pick(id).loadAllTurns(id),
        saveTurns: (id, turns) => pick(id).saveTurns(id, turns),
        truncateFrom: (id, turnId) => pick(id).truncateFrom(id, turnId),
        loadAnnotations: id => pick(id).loadAnnotations(id),
        saveAnnotations: (id, annotations) => pick(id).saveAnnotations(id, annotations),
    };
}

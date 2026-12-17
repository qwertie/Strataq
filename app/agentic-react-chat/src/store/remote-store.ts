import type { ThreadStore } from '../types.js';

/** A `ThreadStore` call as sent by `makeRemoteStore` and run by `serveThreadStore`. */
export interface ThreadStoreRequest {
    method: keyof ThreadStore;
    args: unknown[];
}

/** Where `makeRemoteStore` sends its requests. */
export interface RemoteStoreOptions {
    /** URL that receives each `ThreadStoreRequest` as a JSON POST and answers with the JSON from
     *  `serveThreadStore`. */
    url: string;
    /** Headers added to every request (e.g. an auth token). */
    headers?: () => Record<string, string>;
    /** Custom `fetch` implementation (defaults to `globalThis.fetch`). */
    fetch?: typeof fetch;
}

/** Makes a `ThreadStore` that keeps threads on a server, which runs each call on its own store
 *  with `serveThreadStore`. Searches and listings run on the server. */
export function makeRemoteStore(options: RemoteStoreOptions): ThreadStore {
    return {
        listThreads: listOptions => call('listThreads', [listOptions]),
        getThreadMeta: id => call('getThreadMeta', [id]),
        saveThreadMeta: meta => call('saveThreadMeta', [meta]),
        deleteThread: id => call('deleteThread', [id]),
        loadWindow: (id, windowOptions) => call('loadWindow', [id, windowOptions]),
        loadAllTurns: id => call('loadAllTurns', [id]),
        saveTurns: (id, turns) => call('saveTurns', [id, turns]),
        truncateFrom: (id, turnId) => call('truncateFrom', [id, turnId]),
        searchThreads: (query, searchOptions) => call('searchThreads', [query, searchOptions]),
        loadAnnotations: id => call('loadAnnotations', [id]),
        saveAnnotations: (id, annotations) => call('saveAnnotations', [id, annotations]),
    };

    async function call<T>(method: keyof ThreadStore, args: unknown[]): Promise<T> {
        const fetchImpl = options.fetch ?? globalThis.fetch;
        const res = await fetchImpl(options.url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', ...options.headers?.() },
            body: JSON.stringify({ method, args } satisfies ThreadStoreRequest),
        });
        if (!res.ok) {
            const errText = await res.text().catch(() => '');
            throw new Error(`HTTP ${res.status} from thread store ${method}${errText ? `: ${errText}` : ''}`);
        }
        return ((await res.json()) as { result?: T }).result as T;
    }
}

/** Runs a `ThreadStoreRequest` from `makeRemoteStore`, parsed from JSON, on `store`, and returns
 *  the object to send back as JSON. Rejects unknown methods and non-array `args` (answer with an
 *  HTTP error), but doesn't check the arguments themselves: authenticate requests before passing
 *  them here, as any client that gets through can also read and delete every thread. */
export async function serveThreadStore(store: ThreadStore, request: unknown): Promise<{ result?: unknown }> {
    const { method, args } = (request ?? {}) as Partial<Record<keyof ThreadStoreRequest, unknown>>;
    if (typeof method !== 'string' || !Object.hasOwn(STORE_METHODS, method)) {
        throw new Error(`Unknown thread store method: ${String(method)}`);
    }
    if (!Array.isArray(args)) {
        throw new Error('Thread store args must be an array');
    }
    const run = store[method as keyof ThreadStore] as (...args: unknown[]) => Promise<unknown>;
    // JSON turned omitted arguments into nulls
    return { result: await run.apply(store, args.map(arg => arg ?? undefined)) };
}

/** The methods `serveThreadStore` runs (a `Record` so that TypeScript notices a missing one). */
const STORE_METHODS: Record<keyof ThreadStore, true> = {
    listThreads: true,
    getThreadMeta: true,
    saveThreadMeta: true,
    deleteThread: true,
    loadWindow: true,
    loadAllTurns: true,
    saveTurns: true,
    truncateFrom: true,
    searchThreads: true,
    loadAnnotations: true,
    saveAnnotations: true,
};

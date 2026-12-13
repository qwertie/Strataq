import type {
    ChatTurn,
    ThreadAnnotations,
    ThreadMeta,
    ThreadSearchHit,
    ThreadStore,
    ThreadWindow,
} from '../types.js';
import {
    cloneValue,
    derivePreviewFromTurns,
    makeEmptyAnnotations,
    matchThreadSearch,
    mergeTurns,
    pruneAnnotationsForTurns,
    sliceThreadWindow,
    sortAndFilterThreads,
} from './memory-store.js';

const DB_VERSION = 1;
const STORE_THREADS = 'threads';
const STORE_TURNS = 'turns';
const STORE_ANNOTATIONS = 'annotations';

interface TurnsRecord {
    threadId: string;
    turns: ChatTurn[];
}

interface AnnotationsRecord {
    threadId: string;
    annotations: ThreadAnnotations;
}

/** IndexedDB-backed `ThreadStore` with `threads`, `turns`, and `annotations` object stores. */
export class IndexedDBThreadStore implements ThreadStore {
    private readonly dbName: string;
    private dbPromise: Promise<IDBDatabase> | undefined;

    constructor(dbName = 'agentic-react-chat') {
        this.dbName = dbName;
    }

    async listThreads(options?: { includeArchived?: boolean }): Promise<ThreadMeta[]> {
        const db = await this.openDb();
        const all = await runRead<ThreadMeta[]>(db, STORE_THREADS, store => store.getAll());
        return sortAndFilterThreads(all, options?.includeArchived);
    }

    async getThreadMeta(threadId: string): Promise<ThreadMeta | undefined> {
        const db = await this.openDb();
        return runRead<ThreadMeta | undefined>(db, STORE_THREADS, store => store.get(threadId));
    }

    async saveThreadMeta(meta: ThreadMeta): Promise<void> {
        const db = await this.openDb();
        await runWrite(db, [STORE_THREADS], tx => {
            tx.objectStore(STORE_THREADS).put(cloneValue(meta));
        });
    }

    async deleteThread(threadId: string): Promise<void> {
        const db = await this.openDb();
        await runWrite(db, [STORE_THREADS, STORE_TURNS, STORE_ANNOTATIONS], tx => {
            tx.objectStore(STORE_THREADS).delete(threadId);
            tx.objectStore(STORE_TURNS).delete(threadId);
            tx.objectStore(STORE_ANNOTATIONS).delete(threadId);
        });
    }

    async loadWindow(
        threadId: string,
        options: { limit: number; beforeIndex?: number },
    ): Promise<ThreadWindow> {
        const turns = await this.loadAllTurns(threadId);
        return sliceThreadWindow(turns, options);
    }

    async loadAllTurns(threadId: string): Promise<ChatTurn[]> {
        const db = await this.openDb();
        const rec = await runRead<TurnsRecord | undefined>(db, STORE_TURNS, store => store.get(threadId));
        return rec ? rec.turns : [];
    }

    async saveTurns(threadId: string, turns: readonly ChatTurn[]): Promise<void> {
        const db = await this.openDb();
        await runWriteAsync(db, [STORE_THREADS, STORE_TURNS], async tx => {
            const turnsStore = tx.objectStore(STORE_TURNS);
            const existingRec = await idbRequest<TurnsRecord | undefined>(turnsStore.get(threadId));
            const existing = existingRec ? existingRec.turns : [];
            const merged = mergeTurns(existing, turns.map(cloneValue));
            turnsStore.put({ threadId, turns: merged } satisfies TurnsRecord);

            const threadsStore = tx.objectStore(STORE_THREADS);
            const meta = await idbRequest<ThreadMeta | undefined>(threadsStore.get(threadId));
            if (meta) {
                meta.turnCount = merged.length;
                threadsStore.put(meta);
            }
        });
    }

    async truncateFrom(threadId: string, turnId: string): Promise<ChatTurn | undefined> {
        const db = await this.openDb();
        let removedTurn: ChatTurn | undefined;

        await runWriteAsync(db, [STORE_THREADS, STORE_TURNS, STORE_ANNOTATIONS], async tx => {
            const turnsStore = tx.objectStore(STORE_TURNS);
            const existingRec = await idbRequest<TurnsRecord | undefined>(turnsStore.get(threadId));
            if (!existingRec) {
                return;
            }
            const idx = existingRec.turns.findIndex(turn => turn.id === turnId);
            if (idx === -1) {
                return;
            }

            removedTurn = cloneValue(existingRec.turns[idx]);
            const removedIds = new Set(existingRec.turns.slice(idx).map(turn => turn.id));
            const kept = existingRec.turns.slice(0, idx);
            turnsStore.put({ threadId, turns: kept } satisfies TurnsRecord);

            const annStore = tx.objectStore(STORE_ANNOTATIONS);
            const annRec = await idbRequest<AnnotationsRecord | undefined>(annStore.get(threadId));
            if (annRec) {
                const pruned = pruneAnnotationsForTurns(annRec.annotations, removedIds);
                annStore.put({ threadId, annotations: pruned } satisfies AnnotationsRecord);
            }

            const threadsStore = tx.objectStore(STORE_THREADS);
            const meta = await idbRequest<ThreadMeta | undefined>(threadsStore.get(threadId));
            if (meta) {
                meta.turnCount = kept.length;
                meta.preview = derivePreviewFromTurns(kept);
                threadsStore.put(meta);
            }
        });

        return removedTurn;
    }

    async searchThreads(
        query: string,
        options?: { includeArchived?: boolean },
    ): Promise<ThreadSearchHit[]> {
        const trimmed = query.trim();
        if (!trimmed) {
            return [];
        }
        const db = await this.openDb();
        const metas = await runRead<ThreadMeta[]>(db, STORE_THREADS, store => store.getAll());
        const ordered = sortAndFilterThreads(metas, options?.includeArchived);
        const turnRecords = await runRead<TurnsRecord[]>(db, STORE_TURNS, store => store.getAll());
        const turnsMap = new Map<string, ChatTurn[]>();
        for (const rec of turnRecords) {
            turnsMap.set(rec.threadId, rec.turns);
        }

        const hits: ThreadSearchHit[] = [];
        for (const meta of ordered) {
            const turns = turnsMap.get(meta.id) ?? [];
            const hit = matchThreadSearch(meta, turns, trimmed);
            if (hit) {
                hits.push(hit);
            }
        }
        return hits;
    }

    async loadAnnotations(threadId: string): Promise<ThreadAnnotations> {
        const db = await this.openDb();
        const rec = await runRead<AnnotationsRecord | undefined>(
            db,
            STORE_ANNOTATIONS,
            store => store.get(threadId),
        );
        return rec ? rec.annotations : makeEmptyAnnotations();
    }

    async saveAnnotations(threadId: string, annotations: ThreadAnnotations): Promise<void> {
        const db = await this.openDb();
        await runWrite(db, [STORE_ANNOTATIONS], tx => {
            tx.objectStore(STORE_ANNOTATIONS).put({
                threadId,
                annotations: cloneValue(annotations),
            } satisfies AnnotationsRecord);
        });
    }

    /** Closes the underlying IndexedDB connection if open. */
    async close(): Promise<void> {
        if (!this.dbPromise) {
            return;
        }
        const db = await this.dbPromise;
        db.close();
        this.dbPromise = undefined;
    }

    private openDb(): Promise<IDBDatabase> {
        if (!this.dbPromise) {
            this.dbPromise = new Promise<IDBDatabase>((resolve, reject) => {
                if (typeof indexedDB === 'undefined') {
                    reject(new Error('IndexedDB is not available in this environment.'));
                    return;
                }
                const request = indexedDB.open(this.dbName, DB_VERSION);
                request.onupgradeneeded = () => {
                    const db = request.result;
                    if (!db.objectStoreNames.contains(STORE_THREADS)) {
                        db.createObjectStore(STORE_THREADS, { keyPath: 'id' });
                    }
                    if (!db.objectStoreNames.contains(STORE_TURNS)) {
                        db.createObjectStore(STORE_TURNS, { keyPath: 'threadId' });
                    }
                    if (!db.objectStoreNames.contains(STORE_ANNOTATIONS)) {
                        db.createObjectStore(STORE_ANNOTATIONS, { keyPath: 'threadId' });
                    }
                };
                request.onsuccess = () => resolve(request.result);
                request.onerror = () => {
                    this.dbPromise = undefined;
                    reject(request.error ?? new Error('Failed to open IndexedDB.'));
                };
            });
            this.dbPromise.catch(() => {
                this.dbPromise = undefined;
            });
        }
        return this.dbPromise;
    }
}

/** Creates an IndexedDB-backed `ThreadStore`. */
export function makeIndexedDBStore(dbName?: string): ThreadStore {
    return new IndexedDBThreadStore(dbName);
}

function idbRequest<T>(request: IDBRequest<T>): Promise<T> {
    return new Promise<T>((resolve, reject) => {
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error ?? new Error('IndexedDB request failed.'));
    });
}

function runRead<T>(
    db: IDBDatabase,
    storeName: string,
    op: (store: IDBObjectStore) => IDBRequest<T>,
): Promise<T> {
    const tx = db.transaction(storeName, 'readonly');
    return idbRequest(op(tx.objectStore(storeName)));
}

function runWrite(
    db: IDBDatabase,
    storeNames: readonly string[],
    op: (tx: IDBTransaction) => void,
): Promise<void> {
    return new Promise<void>((resolve, reject) => {
        const tx = db.transaction([...storeNames], 'readwrite');
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error('IndexedDB transaction failed.'));
        tx.onabort = () => reject(tx.error ?? new Error('IndexedDB transaction aborted.'));
        op(tx);
    });
}

function runWriteAsync(
    db: IDBDatabase,
    storeNames: readonly string[],
    op: (tx: IDBTransaction) => Promise<void>,
): Promise<void> {
    return new Promise<void>((resolve, reject) => {
        const tx = db.transaction([...storeNames], 'readwrite');
        let settled = false;
        tx.oncomplete = () => {
            if (!settled) {
                settled = true;
                resolve();
            }
        };
        tx.onerror = () => {
            if (!settled) {
                settled = true;
                reject(tx.error ?? new Error('IndexedDB transaction failed.'));
            }
        };
        tx.onabort = () => {
            if (!settled) {
                settled = true;
                reject(tx.error ?? new Error('IndexedDB transaction aborted.'));
            }
        };
        op(tx).catch(err => {
            if (!settled) {
                settled = true;
                try {
                    tx.abort();
                } catch {
                    // Transaction may already be inactive.
                }
                reject(err);
            }
        });
    });
}

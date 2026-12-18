import type {
    ChatTurn,
    ThreadAnnotations,
    ThreadMeta,
    ThreadSearchHit,
    ThreadStore,
    ThreadWindow,
} from '../types.js';
import { searchThreadList } from './thread-search.js';

/** In-memory `ThreadStore` implementation suitable for tests, SSR, or ephemeral sessions. */
export class MemoryThreadStore implements ThreadStore {
    private readonly metas = new Map<string, ThreadMeta>();
    private readonly turnsByThread = new Map<string, ChatTurn[]>();
    private readonly annotationsByThread = new Map<string, ThreadAnnotations>();

    async listThreads(options?: { includeArchived?: boolean }): Promise<ThreadMeta[]> {
        const list = [...this.metas.values()].map(cloneValue);
        return sortAndFilterThreads(list, options?.includeArchived);
    }

    async getThreadMeta(threadId: string): Promise<ThreadMeta | undefined> {
        const meta = this.metas.get(threadId);
        return meta ? cloneValue(meta) : undefined;
    }

    async saveThreadMeta(meta: ThreadMeta): Promise<void> {
        this.metas.set(meta.id, cloneValue(meta));
    }

    async deleteThread(threadId: string): Promise<void> {
        this.metas.delete(threadId);
        this.turnsByThread.delete(threadId);
        this.annotationsByThread.delete(threadId);
    }

    async loadWindow(
        threadId: string,
        options: { limit: number; beforeIndex?: number },
    ): Promise<ThreadWindow> {
        const turns = this.turnsByThread.get(threadId) ?? [];
        const win = sliceThreadWindow(turns, options);
        return {
            ...win,
            turns: win.turns.map(cloneValue),
        };
    }

    async loadAllTurns(threadId: string): Promise<ChatTurn[]> {
        const turns = this.turnsByThread.get(threadId) ?? [];
        return turns.map(cloneValue);
    }

    async saveTurns(threadId: string, turns: readonly ChatTurn[]): Promise<void> {
        const existing = this.turnsByThread.get(threadId) ?? [];
        const merged = mergeTurns(existing, turns.map(cloneValue));
        this.turnsByThread.set(threadId, merged);

        const meta = this.metas.get(threadId);
        if (meta) {
            meta.turnCount = merged.length;
        }
    }

    async truncateFrom(threadId: string, turnId: string): Promise<ChatTurn | undefined> {
        const turns = this.turnsByThread.get(threadId);
        if (!turns) {
            return undefined;
        }
        const idx = turns.findIndex(turn => turn.id === turnId);
        if (idx === -1) {
            return undefined;
        }

        const removedTurn = cloneValue(turns[idx]);
        const removedIds = new Set(turns.slice(idx).map(turn => turn.id));
        const kept = turns.slice(0, idx);
        this.turnsByThread.set(threadId, kept);

        const existingAnn = this.annotationsByThread.get(threadId);
        if (existingAnn) {
            this.annotationsByThread.set(threadId, pruneAnnotationsForTurns(existingAnn, removedIds));
        }

        const meta = this.metas.get(threadId);
        if (meta) {
            meta.turnCount = kept.length;
            meta.preview = derivePreviewFromTurns(kept);
        }

        return removedTurn;
    }

    async searchThreads(
        query: string,
        options?: { includeArchived?: boolean },
    ): Promise<ThreadSearchHit[]> {
        const ordered = sortAndFilterThreads([...this.metas.values()], options?.includeArchived);
        return searchThreadList(ordered, id => this.turnsByThread.get(id) ?? [], query);
    }

    async loadAnnotations(threadId: string): Promise<ThreadAnnotations> {
        const ann = this.annotationsByThread.get(threadId);
        return ann ? cloneValue(ann) : makeEmptyAnnotations();
    }

    async saveAnnotations(threadId: string, annotations: ThreadAnnotations): Promise<void> {
        this.annotationsByThread.set(threadId, cloneValue(annotations));
    }
}

/** Creates an in-memory `ThreadStore`. */
export function makeMemoryStore(): ThreadStore {
    return new MemoryThreadStore();
}

/** Wraps `store` so that threads whose ids are in `unlisted` live in memory instead, left out of
 *  `listThreads` and `searchThreads`. */
export function makeUnlistedOverlay(store: ThreadStore, unlisted: ReadonlySet<string>): ThreadStore {
    const memory = makeMemoryStore();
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

/** Creates an empty `ThreadAnnotations` container. */
export function makeEmptyAnnotations(): ThreadAnnotations {
    return { blocks: {}, notes: [] };
}

/**
 * Sorts threads (active before settled, newest `updatedAt` first) and optionally excludes archived.
 */
export function sortAndFilterThreads(
    metas: readonly ThreadMeta[],
    includeArchived = false,
): ThreadMeta[] {
    return metas
        .filter(meta => includeArchived || !meta.archived)
        .sort((a, b) => {
            const settledDiff = Number(Boolean(a.settled)) - Number(Boolean(b.settled));
            if (settledDiff !== 0) {
                return settledDiff;
            }
            return b.updatedAt - a.updatedAt;
        });
}

/** Slices a window of turns ending at `beforeIndex` (or the end of the thread). */
export function sliceThreadWindow(
    turns: readonly ChatTurn[],
    options: { limit: number; beforeIndex?: number },
): ThreadWindow {
    const totalTurns = turns.length;
    const endIndex = options.beforeIndex !== undefined
        ? Math.max(0, Math.min(options.beforeIndex, totalTurns))
        : totalTurns;
    const limit = Math.max(0, options.limit);
    const startIndex = Math.max(0, endIndex - limit);
    return {
        turns: turns.slice(startIndex, endIndex),
        totalTurns,
        startIndex,
        hasEarlier: startIndex > 0,
    };
}

/**
 * Upserts `incoming` turns into `existing`, updating matching IDs in place and appending new ones.
 */
export function mergeTurns(existing: readonly ChatTurn[], incoming: readonly ChatTurn[]): ChatTurn[] {
    const result = [...existing];
    const indexById = new Map<string, number>();
    for (let i = 0; i < result.length; i += 1) {
        indexById.set(result[i].id, i);
    }
    for (const turn of incoming) {
        const existingIdx = indexById.get(turn.id);
        if (existingIdx !== undefined) {
            result[existingIdx] = turn;
        } else {
            indexById.set(turn.id, result.length);
            result.push(turn);
        }
    }
    return result;
}

/** Removes block annotations and margin notes referencing any turn ID in `removedTurnIds`. */
export function pruneAnnotationsForTurns(
    annotations: ThreadAnnotations,
    removedTurnIds: ReadonlySet<string>,
): ThreadAnnotations {
    const blocks: ThreadAnnotations['blocks'] = {};
    for (const [key, value] of Object.entries(annotations.blocks)) {
        const colonIdx = key.indexOf(':');
        const turnId = colonIdx === -1 ? key : key.slice(0, colonIdx);
        if (!removedTurnIds.has(turnId)) {
            blocks[key] = value;
        }
    }
    const notes = annotations.notes.filter(note => !removedTurnIds.has(note.turnId));
    return { ...annotations, blocks, notes };
}

/** Derives a short preview string from the trailing non-empty turn content. */
export function derivePreviewFromTurns(turns: readonly ChatTurn[]): string | undefined {
    for (let i = turns.length - 1; i >= 0; i -= 1) {
        const trimmed = turns[i].content.trim();
        if (trimmed.length > 0) {
            return trimmed.length > 120 ? `${trimmed.slice(0, 120)}…` : trimmed;
        }
    }
    return undefined;
}

/** Clones plain data values so callers cannot mutate stored records directly. */
export function cloneValue<T>(value: T): T {
    if (typeof structuredClone === 'function') {
        return structuredClone(value);
    }
    return JSON.parse(JSON.stringify(value)) as T;
}

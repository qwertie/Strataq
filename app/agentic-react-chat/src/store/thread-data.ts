import { getTurnText } from '../turns.js';
import type { ChatTurn, ThreadAnnotations, ThreadMeta, ThreadWindow } from '../types.js';

/** Creates an empty `ThreadAnnotations` container. */
export function makeEmptyAnnotations(): ThreadAnnotations {
    return { blocks: {}, notes: [] };
}

/** Makes the metadata of a new conversation. */
export function makeThreadMeta(id: string, title: string, fields?: Partial<ThreadMeta>): ThreadMeta {
    const now = Date.now();
    return { id, title, createdAt: now, updatedAt: now, usedFolders: [], turnCount: 0, ...fields };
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

/** Derives a short preview string, in one line, from the last turn that has text. */
export function derivePreviewFromTurns(turns: readonly ChatTurn[]): string | undefined {
    for (let i = turns.length - 1; i >= 0; i -= 1) {
        const trimmed = getTurnText(turns[i]).trim().replace(/\s+/g, ' ');
        if (trimmed.length > 0) {
            return trimmed.length > 120 ? `${trimmed.slice(0, 120)}…` : trimmed;
        }
    }
    return undefined;
}

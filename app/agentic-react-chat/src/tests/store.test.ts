import 'fake-indexeddb/auto';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';

import { makeFileStore } from '../backend/index.js';
import { makeIndexedDBStore } from '../store/indexeddb-store.js';
import { makeMemoryStore } from '../store/memory-store.js';
import { findSearchMatches, searchThreadList } from '../store/thread-search.js';
import { getTurnText } from '../turns.js';
import type { ChatTurn, ThreadMeta, ThreadStore } from '../types.js';
import { makeTextTurn } from './turn-helpers.js';

const tempDirs: string[] = [];
afterAll(async () => {
    await Promise.all(tempDirs.map(dir => rm(dir, { recursive: true, force: true })));
});

describe.each([
    { name: 'memory store', create: async () => makeMemoryStore() },
    {
        name: 'IndexedDB store',
        create: async () => makeIndexedDBStore(`test-db-${Date.now()}-${Math.random().toString(36).slice(2)}`),
    },
    { name: 'file store', create: async () => makeFileStore(await makeTempDir()) },
])('$name', ({ create }) => {
    it('sorts threads, paginates windows, searches history, truncates, and deletes', async () => {
        const store: ThreadStore = await create();

        const t1: ThreadMeta = { id: 't1', title: 'Alpha Project', createdAt: 10, updatedAt: 100, turnCount: 0 };
        const t2: ThreadMeta = {
            id: 't2',
            title: 'Settled Work',
            createdAt: 20,
            updatedAt: 500,
            settled: true,
            turnCount: 0,
        };
        const t3: ThreadMeta = { id: 't3', title: 'Beta Notes', createdAt: 30, updatedAt: 300, turnCount: 0 };
        const t4: ThreadMeta = {
            id: 't4',
            title: 'Archived Alpha',
            createdAt: 40,
            updatedAt: 900,
            archived: true,
            turnCount: 0,
        };

        await Promise.all([
            store.saveThreadMeta(t1),
            store.saveThreadMeta(t2),
            store.saveThreadMeta(t3),
            store.saveThreadMeta(t4),
        ]);

        const activeList = await store.listThreads();
        expect(activeList.map(m => m.id)).toEqual(['t3', 't1', 't2']);

        const fullList = await store.listThreads({ includeArchived: true });
        expect(fullList.map(m => m.id)).toEqual(['t4', 't3', 't1', 't2']);

        const turns: ChatTurn[] = [
            makeTextTurn('user', 'First message about widgets', 'u1', 1),
            makeTextTurn('assistant', 'Widgets are great!', 'a1', 2),
            makeTextTurn('user', 'Second message about gadgets', 'u2', 3),
            makeTextTurn('assistant', 'Gadgets reply', 'a2', 4),
            makeTextTurn('user', 'Third message about widgets again', 'u3', 5),
        ];
        await store.saveTurns('t1', turns);

        // Windowed load (trailing 2, then earlier 2, then remaining 1).
        const win1 = await store.loadWindow('t1', { limit: 2 });
        expect(win1.turns.map(t => t.id)).toEqual(['a2', 'u3']);
        expect(win1.totalTurns).toBe(5);
        expect(win1.startIndex).toBe(3);
        expect(win1.hasEarlier).toBe(true);

        const win2 = await store.loadWindow('t1', { limit: 2, beforeIndex: win1.startIndex });
        expect(win2.turns.map(t => t.id)).toEqual(['a1', 'u2']);
        expect(win2.startIndex).toBe(1);
        expect(win2.hasEarlier).toBe(true);

        const win3 = await store.loadWindow('t1', { limit: 2, beforeIndex: win2.startIndex });
        expect(win3.turns.map(t => t.id)).toEqual(['u1']);
        expect(win3.startIndex).toBe(0);
        expect(win3.hasEarlier).toBe(false);

        // Case-insensitive search across title & turns.
        const widgetHits = await store.searchThreads('WIDGETS');
        expect(widgetHits).toHaveLength(1);
        expect(widgetHits[0].threadId).toBe('t1');
        expect(widgetHits[0].matchCount).toBe(3);
        expect(widgetHits[0].snippets).toEqual([
            'First message about widgets', 'Widgets are great!', 'Third message about widgets again',
        ]);

        const alphaWithoutArchived = await store.searchThreads('alpha');
        expect(alphaWithoutArchived.map(h => h.threadId)).toEqual(['t1']);
        const alphaWithArchived = await store.searchThreads('alpha', { includeArchived: true });
        expect(alphaWithArchived.map(h => h.threadId)).toEqual(['t4', 't1']);

        // Annotations & truncation cleanup.
        await store.saveAnnotations('t1', {
            blocks: {
                'u1:b0': { highlight: 'yellow' },
                'u2:b0': { collapsed: true },
                'u3:b1': { size: 'lg' },
            },
            notes: [
                { id: 'n1', turnId: 'u1', blockKey: 'b0', text: 'Keep me', createdAt: 10 },
                { id: 'n2', turnId: 'a2', blockKey: 'b0', text: 'Remove me', createdAt: 11 },
            ],
        });

        const removed = await store.truncateFrom('t1', 'u2');
        expect(removed?.id).toBe('u2');
        expect(getTurnText(removed!)).toBe('Second message about gadgets');

        const remainingTurns = await store.loadAllTurns('t1');
        expect(remainingTurns.map(t => t.id)).toEqual(['u1', 'a1']);

        const updatedMeta = await store.getThreadMeta('t1');
        expect(updatedMeta?.turnCount).toBe(2);

        const cleanedAnn = await store.loadAnnotations('t1');
        expect(cleanedAnn.blocks).toEqual({ 'u1:b0': { highlight: 'yellow' } });
        expect(cleanedAnn.notes.map(n => n.id)).toEqual(['n1']);

        await store.deleteThread('t1');
        expect(await store.getThreadMeta('t1')).toBeUndefined();
        expect(await store.loadAllTurns('t1')).toEqual([]);
        expect(await store.loadAnnotations('t1')).toEqual({ blocks: {}, notes: [] });
    });
});

async function makeTempDir(): Promise<string> {
    const dir = await mkdtemp(join(tmpdir(), 'arc-store-'));
    tempDirs.push(dir);
    return dir;
}

function makeMeta(id: string): ThreadMeta {
    return { id, title: `Thread ${id}`, createdAt: 1, updatedAt: 1, turnCount: 0 };
}

function makeTurn(id: string, content: string): ChatTurn {
    return makeTextTurn(id.startsWith('u') ? 'user' : 'assistant', content, id, 1);
}

describe('searchThreadList', () => {
    it('requires every word of the query in one paragraph', () => {
        const hits = search('red apple', {
            split: [user('a red car\n\nan apple')],
            joined: [user('a car\n\nan apple that is\nred')],
        });
        expect(hits.map(hit => hit.threadId)).toEqual(['joined']);
        expect(hits[0].snippets).toEqual(['an apple that is red']);
    });

    it('ranks prompts first, then whole words, then newer threads', () => {
        // Later threads are newer
        const hits = search('pix', {
            agentWhole: [user('hi'), agent('pix')],
            promptPartialOld: [user('pixel')],
            promptWholeOld: [user('a pix')],
            promptPartialNew: [agent('ok'), user('pixel')],
            promptWholeNew: [agent('ok'), user('pix!')],
            titleOnly: [user('hi')],
        }, { titleOnly: 'Partial: pixie' });
        expect(hits.map(hit => hit.threadId)).toEqual([
            'promptWholeNew', 'promptWholeOld', 'titleOnly', 'promptPartialNew', 'promptPartialOld', 'agentWhole',
        ]);
        expect(hits.find(hit => hit.threadId === 'titleOnly')?.snippets).toEqual([]);
    });

    it('counts harness notices as agent messages', () => {
        const notice: ChatTurn = { ...user('subagent pix done'), sender: 'harness' };
        const hits = search('pix', { notice: [notice], prompt: [user('hi'), agent('a'), agent('b'), user('pix')] });
        expect(hits.map(hit => hit.threadId)).toEqual(['prompt', 'notice']);
    });

    it('snips the first, second and last matching paragraphs', () => {
        const hits = search('cat', { t: [user('cat 1\n\ndog\n\ncat 2'), agent('cat 3'), user('cat 4')] });
        expect(hits[0].matchCount).toBe(4);
        expect(hits[0].snippets).toEqual(['cat 1', 'cat 2', 'cat 4']);
    });

    it('finds and merges matches for bolding', () => {
        expect(findSearchMatches('The Pixel pix', 'pix pixe')).toEqual([[4, 8], [10, 13]]);
        expect(findSearchMatches('a.b axb', 'a.b')).toEqual([[0, 3]]);
    });

    function search(query: string, turnsById: Record<string, ChatTurn[]>, titles: Record<string, string> = {}) {
        const metas = Object.keys(turnsById).map((id, index) => ({
            id, title: titles[id] ?? 'Untitled', createdAt: 0, updatedAt: index, turnCount: turnsById[id].length,
        }));
        return searchThreadList(metas, id => turnsById[id], query);
    }

    function user(content: string): ChatTurn {
        return makeTextTurn('user', content);
    }

    function agent(content: string): ChatTurn {
        return makeTextTurn('assistant', content);
    }
});

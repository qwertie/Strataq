// @vitest-environment node
import 'fake-indexeddb/auto';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { afterAll, describe, expect, it, vi } from 'vitest';

import { makeDiskFiles } from '../backend/index.js';
import { makeFolderStore } from '../store/folder-store.js';
import { makeIndexedDBFiles } from '../store/indexeddb-store.js';
import { concatBytes, makeMemoryFiles, type StoreFiles } from '../store/store-files.js';
import { getToolCalls, getTurnReasoning, getTurnText } from '../turns.js';
import type { ChatTurn, ThreadMeta, ThreadStore, ToolCallRecord, TurnPart } from '../types.js';
import { makeTextTurn } from './turn-helpers.js';

const tempDirs: string[] = [];
afterAll(async () => {
    await Promise.all(tempDirs.map(dir => rm(dir, { recursive: true, force: true })));
});

const LONG = 'A long line of tool output, number ';

describe.each<{ name: string; makeFiles(): Promise<StoreFiles> }>([
    { name: 'memory', makeFiles: async () => makeMemoryFiles() },
    { name: 'IndexedDB', makeFiles: async () => makeIndexedDBFiles(`files-${Math.random()}`) },
    { name: 'disk', makeFiles: makeTempFiles },
])('StoreFiles in $name', ({ makeFiles }) => {
    it('reads ranges of appended files, and lists, truncates, moves and removes them', async () => {
        const files = await makeFiles();
        expect(await files.read('a/x')).toBeUndefined();
        expect(await files.read('a/x', 0, 5)).toBeUndefined();
        expect(await files.list('')).toEqual([]);
        for (const [text, offset] of [['0123', 0], ['4567', 4], ['89', 8]] as const) {
            expect(await files.append('a/x', bytes(text))).toBe(offset);
        }
        const ranges: [number?, number?][] = [[], [0, 4], [4, 8], [2, 6], [5, 100], [8], [10, 12]];
        for (const range of ranges) {
            expect(text(await files.read('a/x', ...range))).toBe('0123456789'.slice(...range));
        }
        await files.truncate('a/x', 6);
        expect(text(await files.read('a/x'))).toBe('012345');
        expect(await files.append('a/x', bytes('!'))).toBe(6);
        await files.write('a/x', bytes('new'));
        expect(text(await files.read('a/x'))).toBe('new');

        await files.write('a/b/y', bytes('y'));
        await files.write('a/b/z', bytes('z'));
        await files.write('a-b/y', bytes('other'));
        expect((await files.list('')).sort()).toEqual(['a', 'a-b']);
        expect((await files.list('a')).sort()).toEqual(['b', 'x']);
        await files.move('a/b', 'c/d');
        expect(await files.list('a')).toEqual(['x']);
        expect(text(await files.read('c/d/y'))).toBe('y');
        await files.remove('a');
        await files.remove('missing');
        expect((await files.list('')).filter(name => name !== 'a').sort()).toEqual(['a-b', 'c']);
        expect(await files.list('a')).toEqual([]);
    });

    it.each([1, 2, 3])('gives back every version of a conversation, whatever happens to it (%i)', async seed => {
        const files = await makeFiles();
        const random = makeRandom(seed);
        let store = makeFolderStore(files);
        let turns: ChatTurn[] = [];
        await store.saveThreadMeta(makeMeta('t'));
        for (let step = 0; step < 120; step++) {
            const last = turns.at(-1);
            const choice = random(10);
            if (!last || (choice === 0 && last.completedAt !== undefined)) {
                turns = [...turns, makeTextTurn('user', `Prompt ${step}`), makeReply(`r${step}`, [])];
                await store.saveTurns('t', turns.slice(-2));
            } else if (choice === 1 && turns.length > 4) {
                const index = 2 + random(turns.length - 2);
                expect((await store.truncateFrom('t', turns[index].id))?.id).toBe(turns[index].id);
                turns = turns.slice(0, index);
            } else if (choice === 2) {
                // Changes an earlier turn, as the end of a background subagent does
                const index = random(turns.length);
                turns = turns.map((turn, i) => (i === index ? {
                    ...turn, notice: `Changed ${step}`,
                    parts: turn.role === 'assistant' && random(2) === 0
                        ? changeReply(turn, step, random).parts.slice(0, random(turn.parts.length + 1))
                        : turn.parts,
                } : turn));
                await store.saveTurns('t', [turns[index]]);
            } else if (last.role === 'assistant') {
                const next = changeReply(last, step, random);
                turns = [...turns.slice(0, -1), next];
                await store.saveTurns('t', [next]);
            }
            if (random(3) === 0) {
                store = makeFolderStore(files);
            }
            const actual = await store.loadAllTurns('t');
            expect(actual.map(turn => [turn.id, turn.parts.map(part => part.kind)]), `step ${step}`)
                .toEqual(turns.map(turn => [turn.id, turn.parts.map(part => part.kind)]));
            expect(actual).toEqual(turns);
        }
        expect((await store.getThreadMeta('t'))?.turnCount).toBe(turns.length);
    });
});

describe('makeFolderStore', () => {
    it('keeps text in the turns file and moves long tool calls and reasoning to the work file', async () => {
        const { files, store, folder } = await startConversation();
        const output = makeOutput(3000);
        const reply = makeReply('a1', [
            { kind: 'reasoning', text: makeOutput(10) },
            makeCall('c1', { command: 'cat x', content: makeOutput(20) }, output),
            { kind: 'text', text: makeOutput(30) },
        ], 9);
        await store.saveTurns('t', [makeTextTurn('user', 'Go'), reply]);

        const lines = await readLines(files, `${folder}/turns.1.jsonl`);
        expect(lines.map(line => Object.keys(line)[0]))
            .toEqual(['turn', 'part', 'turn', 'part', 'part', 'piece', 'part']);
        const { call } = lines[4].part as { call: ToolCallRecord };
        expect(call.arguments.command).toBe('cat x');
        expect(call.result?.text).toBe(output.slice(0, 200));
        expect((lines[6].part as { text: string }).text).toBe(makeOutput(30));
        const work = gunzipSync((await files.read(`${folder}/work.1.gz`))!);
        expect(work.toString()).toContain(output);
        expect(work.length).toBeGreaterThan((await files.read(`${folder}/work.1.gz`))!.length * 3);
        expect(await files.list(folder)).not.toContain('pending.json');
    });

    it('only appends to the turns file while a turn streams, keeping the unfinished part apart', async () => {
        const { files, store, folder } = await startConversation();
        let previous = new Uint8Array();
        const parts: TurnPart[] = [];
        for (let i = 0; i < 30; i++) {
            parts.push({ kind: 'text', text: `Text ${i}` });
            await store.saveTurns('t', [makeReply('a1', [...parts])]);
            parts[parts.length - 1] = { kind: 'text', text: `Text ${i} is longer` };
            const { result: _none, ...call } = makeCall(`c${i}`, {}, '').call;
            const running: TurnPart = { kind: 'tool', call: { ...call, running: true } };
            await store.saveTurns('t', [makeReply('a1', [...parts, running])]);
            parts.push(makeCall(`c${i}`, {}, makeOutput(i)));
            const now = (await files.read(`${folder}/turns.1.jsonl`))!;
            expect(text(now.slice(0, previous.length))).toBe(text(previous));
            previous = concatBytes([now]);
        }
        expect(await readLines(files, `${folder}/turns.1.jsonl`)).toHaveLength(60);
    });

    it('tells the agent what it lost if the work file is deleted, and keeps working', async () => {
        const { files, store, folder } = await startConversation();
        await store.saveTurns('t', [makeReply('a1', [
            { kind: 'reasoning', text: makeOutput(100) },
            makeCall('c1', { content: makeOutput(100) }, makeOutput(400)),
            { kind: 'text', text: 'Done' },
        ], 9)]);
        await files.remove(`${folder}/work.1.gz`);

        const reopened = makeFolderStore(files);
        const [turn] = await reopened.loadAllTurns('t');
        const [call] = getToolCalls(turn);
        expect(call.result?.text).toBe(makeOutput(400).slice(0, 200));
        expect(call.result?.note).toBe('15 KB that the tool originally returned was deleted from your context.');
        expect(call.arguments.content).toMatch(/^A long line[^✂]*…\n✂ 3\.\d KB was deleted from your context\.$/s);
        expect(getTurnReasoning(turn)).toContain('✂');
        expect(getTurnText(turn)).toBe('Done');

        // New work goes where the old was, which mustn't be mistaken for it
        const more = makeReply('a2', [makeCall('c2', {}, makeOutput(400))], 9);
        await reopened.saveTurns('t', [more]);
        const turns = await makeFolderStore(files).loadAllTurns('t');
        expect(turns[1]).toEqual(more);
        expect(getToolCalls(turns[0])[0].result?.note).toMatch(/deleted/);
    });

    it('starts new files at a compaction, so that the older ones can be deleted', async () => {
        const { files, store, folder } = await startConversation();
        const user = makeTextTurn('user', 'Go');
        const before = makeCall('c1', {}, makeOutput(400));
        const after: TurnPart[] = [
            { kind: 'compaction', summary: makeOutput(10) }, makeCall('c2', {}, makeOutput(500)),
        ];
        await store.saveTurns('t', [user, makeReply('a1', [before, ...after])]);
        const reply = makeReply('a1', [before, ...after, { kind: 'text', text: 'Done' }], 9);
        await store.saveTurns('t', [reply]);
        await store.saveTurns('t', [{ ...user, notice: 'Changed later' }]);
        expect((await files.list(folder)).sort()).toEqual(['meta.json', 'turns.1.jsonl', 'turns.2.jsonl', 'work.1.gz',
            'work.2.gz']);
        expect(await makeFolderStore(files).loadAllTurns('t')).toEqual([{ ...user, notice: 'Changed later' }, reply]);

        await files.remove(`${folder}/turns.1.jsonl`);
        await files.remove(`${folder}/work.1.gz`);
        const reopened = makeFolderStore(files);
        const [rest, ...none] = await reopened.loadAllTurns('t');
        expect(none).toEqual([]);
        expect(rest).toEqual({ ...reply, parts: reply.parts.slice(1) });
        const changed = { ...rest, parts: [...rest.parts.slice(0, -1), { kind: 'text' as const, text: 'Changed' }] };
        await reopened.saveTurns('t', [changed, makeTextTurn('user', 'More')]);
        expect(await makeFolderStore(files).loadAllTurns('t')).toEqual([changed, makeTextTurn('user', 'More')]);
    });

    it('recovers what was saved before a crash', async () => {
        const { files, store, folder } = await startConversation();
        await store.saveTurns('t', [makeReply('a1', [{ kind: 'text', text: 'Half' }])]);
        const stale = (await files.read(`${folder}/pending.json`))!;
        const longer = makeReply('a1', [{ kind: 'text', text: 'Half and more' }, makeCall('c1', {}, 'ok')]);
        await store.saveTurns('t', [longer]);
        // As if it crashed before rewriting pending.json, or else while appending a line
        await files.write(`${folder}/pending.json`, stale);
        expect(await makeFolderStore(files).loadAllTurns('t')).toEqual([longer]);
        await files.append(`${folder}/turns.1.jsonl`, bytes('{"part":{"kind":"te'));
        const reopened = makeFolderStore(files);
        expect(await reopened.loadAllTurns('t')).toEqual([longer]);
        expect((await reopened.loadWindow('t', { limit: 9 })).damage?.problems)
            .toEqual(['The last line of turns.1.jsonl was incomplete, so it was removed']);
        await reopened.saveTurns('t', [makeTextTurn('user', 'Next')]);
        expect((await makeFolderStore(files).loadAllTurns('t')).map(turn => turn.id)).toEqual(['a1', 'Next']);
    });

    it('Regression_2026_12_shortenedWork removes references beyond the new end', async () => {
        const { files, store } = await startConversation();
        const reply = makeReply('a1', [makeCall('c1', {}, makeOutput(400)),
            makeCall('c2', {}, makeOutput(400))], 9);
        await store.saveTurns('t', [reply]);
        const shorter = { ...reply, parts: reply.parts.slice(0, 1) };
        await store.saveTurns('t', [shorter]);
        expect(await makeFolderStore(files).loadAllTurns('t')).toEqual([shorter]);
    });

    it('Regression_2026_12_replacedWork distinguishes equal-sized pieces', async () => {
        const { files, store, folder } = await startConversation();
        const first = makeReply('a1', [makeCall('c1', {}, 'a'.repeat(9000))], 9);
        await store.saveTurns('t', [first]);
        await files.remove(`${folder}/work.1.gz`);
        const second = makeReply('a2', [makeCall('c2', {}, 'b'.repeat(9000))], 9);
        await makeFolderStore(files).saveTurns('t', [second]);
        const turns = await makeFolderStore(files).loadAllTurns('t');
        expect(getToolCalls(turns[0])[0].result?.text).toBe('a'.repeat(200));
        expect(getToolCalls(turns[0])[0].result?.note).toMatch(/deleted/);
        expect(turns[1]).toEqual(second);
    });

    it('Regression_2026_12_mutableParts saves nested changes made in place', async () => {
        const { files, store } = await startConversation();
        const call = makeCall('c1', {}, 'first');
        const reply = makeReply('a1', [call], 9);
        await store.saveTurns('t', [reply]);
        call.call.result!.text = 'second';
        await store.saveTurns('t', [reply]);
        expect(await makeFolderStore(files).loadAllTurns('t')).toEqual([reply]);
        const [loaded] = await store.loadAllTurns('t');
        getToolCalls(loaded)[0].result!.text = 'unsaved';
        expect(await store.loadAllTurns('t')).toEqual([reply]);
    });

    it('Regression_2026_12_unicodeWork measures inline limits and loss in UTF-8 bytes', async () => {
        const { files, store, folder } = await startConversation();
        const output = '\u732b\u{1f408}'.repeat(4000);
        const reply = makeReply('a1', [makeCall('c1', {}, output)], 9);
        await store.saveTurns('t', [reply]);
        const lines = await readLines(files, `${folder}/turns.1.jsonl`);
        const head = (lines[1].part as { call: ToolCallRecord }).call.result!.text;
        expect(bytes(head).length).toBeLessThanOrEqual(200);
        expect(output.startsWith(head)).toBe(true);
        expect(await makeFolderStore(files).loadAllTurns('t')).toEqual([reply]);
        await files.remove(`${folder}/work.1.gz`);
        const [lost] = await makeFolderStore(files).loadAllTurns('t');
        expect(getToolCalls(lost)[0].result).toMatchObject({ text: head,
            note: '28 KB that the tool originally returned was deleted from your context.' });
    });

    it('Regression_2026_12_partialSave retries after each interrupted file operation', async () => {
        for (let failure = 1; failure <= 12; failure++) {
            const { files, store } = await startConversation();
            const initial = makeReply('a1', [{ kind: 'reasoning', text: makeOutput(20) },
                { kind: 'text', text: 'Still working' }]);
            await store.saveTurns('t', [initial]);
            const finished = { ...initial, completedAt: 9, parts: [...initial.parts,
                makeCall('c1', {}, makeOutput(3000)), { kind: 'compaction' as const, summary: 'Summary' },
                makeCall('c2', {}, makeOutput(400)), { kind: 'text' as const, text: 'Done' }] };
            let operation = 0;
            const append = files.append.bind(files);
            const write = files.write.bind(files);
            const remove = files.remove.bind(files);
            const check = () => {
                if (++operation === failure) {
                    throw new Error('Interrupted');
                }
            };
            const appending = vi.spyOn(files, 'append').mockImplementation(async (...args) => {
                check();
                return append(...args);
            });
            const writing = vi.spyOn(files, 'write').mockImplementation(async (...args) => {
                check();
                return write(...args);
            });
            const removing = vi.spyOn(files, 'remove').mockImplementation(async (...args) => {
                check();
                return remove(...args);
            });
            await store.saveTurns('t', [finished]).catch(error => {
                expect((error as Error).message).toBe('Interrupted');
            });
            appending.mockRestore();
            writing.mockRestore();
            removing.mockRestore();
            await store.saveTurns('t', [finished]);
            expect(await makeFolderStore(files).loadAllTurns('t'), `operation ${failure}`).toEqual([finished]);
        }
    });

    it('keeps pictures in files named by their content, and drops those that were deleted', async () => {
        const { files, store, folder } = await startConversation();
        const picture = { url: `data:image/svg+xml;base64,${btoa(makeOutput(200))}`, name: 'big' };
        const icon = { url: `data:image/png;base64,${btoa('tiny')}` };
        const user = { ...makeTextTurn('user', 'Look'), pictures: [picture, icon] };
        const call = makeCall('c1', {}, 'ok');
        call.call.result!.pictures = [picture];
        await store.saveTurns('t', [user, makeReply('a1', [call], 9)]);
        await store.saveAnnotations('t', { draft: { text: 'And', pictures: [picture] }, blocks: {}, notes: [] });
        const names = await files.list(`${folder}/pictures`);
        expect(names).toEqual([expect.stringMatching(/^\w{20}\.svg$/)]);

        const second = makeFolderStore(files);
        expect((await second.loadAllTurns('t'))[0]).toEqual(user);
        expect((await second.loadAnnotations('t')).draft?.pictures).toEqual([picture]);

        await files.remove(`${folder}/pictures`);
        const third = makeFolderStore(files);
        const turns = await third.loadAllTurns('t');
        expect(turns[0].pictures).toEqual([icon]);
        expect(getToolCalls(turns[1])[0].result)
            .toMatchObject({ pictures: [], note: expect.stringMatching(/^1 picture/) });
        expect((await third.loadAnnotations('t')).draft?.pictures).toEqual([]);
    });

    it('puts conversations in folders named after their project and first prompt', async () => {
        const files = makeMemoryFiles();
        const store = makeFolderStore(files);
        await store.saveThreadMeta({ ...makeMeta('t'), title: 'New chat', workingFolder: 'C:\\Dev\\My App\\' });
        await store.saveTurns('t', [makeTextTurn('user', 'Fix the "login" bug: it\'s bad')]);
        await store.saveThreadMeta({ ...makeMeta('sub'), title: 'Tester', parentId: 't' });
        await store.saveThreadMeta({ ...makeMeta('T'), title: 'New chat', workingFolder: 'c:/dev/my app' });
        await store.saveThreadMeta({ ...makeMeta('u'), title: '../..' });

        const [project, none] = (await files.list('')).sort();
        expect([project, none]).toEqual([expect.stringMatching(/^my-app-\w{8}$/), 'no-folder']);
        const names = (await files.list(project)).sort();
        expect(names).toEqual([
            expect.stringMatching(/^Fix-the-login-bug-it-s-bad-\w{10}$/), expect.stringMatching(/^New-chat-\w{10}$/),
        ]);
        expect(await files.list('no-folder')).toEqual([expect.stringMatching(/^chat-\w{10}$/)]);
        expect(await files.list(`${project}/${names[0]}/subagents`)).toEqual([expect.stringMatching(/^Tester-/)]);

        const reopened = makeFolderStore(files);
        expect((await reopened.listThreads()).map(meta => meta.id).sort()).toEqual(['T', 'sub', 't', 'u']);
        await reopened.deleteThread('t');
        expect((await reopened.listThreads()).map(meta => meta.id).sort()).toEqual(['T', 'u']);
        expect(await reopened.loadAllTurns('sub')).toEqual([]);
    });

    it.each([0, 1])('Regression_2026_12_stalePending respects newer shortening (%i)', async count => {
        const { files, store, folder } = await startConversation();
        const reply = makeReply('a1', [{ kind: 'text', text: 'First' }, { kind: 'text', text: 'Pending' }]);
        await store.saveTurns('t', [reply]);
        const pending = (await files.read(`${folder}/pending.json`))!;
        const shortened = { ...reply, parts: reply.parts.slice(0, count), completedAt: 9 };
        await store.saveTurns('t', [shortened]);
        await files.write(`${folder}/pending.json`, pending);
        expect(await makeFolderStore(files).loadAllTurns('t')).toEqual([shortened]);
    });

    it('Regression_2026_12_oldPendingWork recovers busywork before lost piece lines', async () => {
        const { files, store, folder } = await startConversation();
        const first = makeReply('a1', [makeCall('c1', {}, makeOutput(20))], 9);
        await store.saveTurns('t', [first]);
        const pending = (await files.read(`${folder}/pending.json`))!;
        await store.saveTurns('t', [makeReply('a2', [
            makeCall('c2', {}, makeOutput(3000)), makeCall('c3', {}, makeOutput(400)),
        ], 10)]);
        const path = `${folder}/turns.1.jsonl`;
        const lines = await readLines(files, path);
        await files.write(path, bytes(lines.filter(line => !('piece' in line))
            .map(line => JSON.stringify(line)).join('\n') + '\n'));
        await files.write(`${folder}/pending.json`, pending);
        expect((await makeFolderStore(files).loadAllTurns('t'))[0]).toEqual(first);
        expect((await makeFolderStore(files).loadAllTurns('t'))[0]).toEqual(first);
    });

    it('Regression_2026_12_pendingGap rejects an unreasonable gap without losing logged parts', async () => {
        const { files, store, folder } = await startConversation();
        const turn = makeTextTurn('user', 'Kept');
        await store.saveTurns('t', [turn]);
        const size = (await files.read(`${folder}/turns.1.jsonl`))!.length;
        await files.write(`${folder}/pending.json`, bytes(JSON.stringify({
            segment: 1, size, piece: 0, work: '', n: 0, from: 100000,
            parts: [{ kind: 'text', text: 'Bad gap' }],
        })));
        const loaded = await makeFolderStore(files).loadWindow('t', { limit: 10 });
        expect(loaded.turns).toEqual([turn]);
        expect(loaded.damage?.problems).toHaveLength(1);
    });

    it('Regression_2026_12_validParts accepts all supported structured parts', async () => {
        const { files, store } = await startConversation();
        const reply = { ...makeReply('a1', [
            { kind: 'question', question: { id: 'q', question: 'Pick', createdAt: 1, status: 'answered',
                options: ['A'], selectedOptions: ['A'], answer: 'A' } },
            { kind: 'html-link', link: { id: 'l', path: 'page.html', workspaceMode: 'folder' } },
            { kind: 'inline-html', html: { id: 'h', html: '<b>Hi</b>' } },
            { kind: 'compaction' }, makeCall('c1', { nested: [null, { value: 42 }] }, 'Done'),
        ], 9), pictures: [{ url: 'https://example.com/a.png' }] };
        await store.saveTurns('t', [reply]);
        expect(await makeFolderStore(files).loadAllTurns('t')).toEqual([reply]);
    });

    it.each([
        { part: { kind: 'text', text: 'bad gap' }, n: 1, i: 100000 },
        { piece: [0, 1, 1, 'hash'], index: 100000 },
        { piece: [], index: 2 ** 32 },
        { piece: [null, 'bad', 10, 'hash'], index: 0 },
        { turn: { id: 'bad', role: 'assistant', createdAt: 1 }, n: 1, from: 'bad' },
        { part: { kind: 'reasoning', text: 'head' }, n: 0, i: 1,
            work: [[['text'], 2 ** 32, 0, 10, 10]] },
        { part: { kind: 'reasoning', text: 'head' }, n: 0, i: 1,
            work: [[['text'], 100000, 0, 10, 10]] },
        { part: { kind: 'reasoning', text: 'head' }, n: 0, i: 1,
            work: [[['text'], 0]] },
        { part: { kind: 'question', question: { options: {} } }, n: 0, i: 1 },
        { part: { kind: 'inline-html', html: { html: 123 } }, n: 0, i: 1 },
        { turn: { id: 'bad', role: 'assistant', createdAt: 1, pictures: {} }, n: 1, from: 0 },
    ])('Regression_2026_12_invalidLog skips malformed structured lines ($index)', async line => {
        const { files, store, folder } = await startConversation();
        const turn = makeTextTurn('user', 'Kept');
        await store.saveTurns('t', [turn]);
        await files.append(`${folder}/turns.1.jsonl`, bytes(JSON.stringify(line) + '\n'));
        const loaded = await makeFolderStore(files).loadWindow('t', { limit: 10 });
        expect(loaded.turns).toEqual([turn]);
        expect(loaded.damage?.problems).toHaveLength(1);
    });

    it('loads what it can of damaged turns, and tells what is wrong', async () => {
        const { files, store, folder } = await startConversation();
        const turns = [
            makeTextTurn('user', 'First'),
            makeReply('a1', [
                { kind: 'text', text: 'One' }, makeCall('c1', {}, makeOutput(400)), { kind: 'text', text: 'Three' },
            ], 9),
            makeTextTurn('user', 'Second'),
            makeReply('a2', [{ kind: 'text', text: 'Four' }], 10),
        ];
        for (const turn of turns) {
            await store.saveTurns('t', [turn]);
        }
        const path = `${folder}/turns.1.jsonl`;
        const lines = text(await files.read(path)).split('\n');
        const start = lines.findIndex(line => line.includes('"a1"'));
        // The start of a1, its first part, and the start of the second prompt
        const second = lines.findIndex(line => line.includes('"turn"') && line.includes('Second'));
        for (const i of [start, start + 1, second]) {
            lines[i] = lines[i].slice(5);
        }
        await files.write(path, bytes(lines.join('\n')));
        await files.write(`${folder}/pending.json`, bytes('\0\0'));
        await files.write(`${folder}/notes.json`, bytes('{}'));

        const reopened = makeFolderStore(files);
        const { turns: loaded, damage } = await reopened.loadWindow('t', { limit: 10 });
        expect(loaded.map(turn => [turn.id, turn.role])).toEqual([
            ['First', 'user'], ['recovered-1', 'assistant'], ['recovered-2', 'user'], ['a2', 'assistant'],
        ]);
        expect(loaded[1].parts).toEqual([
            { kind: 'text', text: expect.stringContaining('could not be read') }, ...turns[1].parts.slice(1),
        ]);
        expect([loaded[0], getTurnText(loaded[2]), loaded[3]]).toEqual([turns[0], 'Second', turns[3]]);
        expect(damage).toEqual({ folder, problems: [
            `3 line(s) of turns.1.jsonl can't be read: ${start + 1}, ${start + 2}, ${second + 1}`,
            "notes.json can't be read, so it was renamed to notes.json.damaged",
            "pending.json can't be read, so it was renamed to pending.json.damaged",
        ] });
        expect(text(await files.read(`${folder}/notes.json.damaged`))).toBe('{}');

        // It can go on, and be rewound
        const next = makeTextTurn('user', 'Third');
        await reopened.saveTurns('t', [next]);
        expect(await makeFolderStore(files).loadAllTurns('t')).toEqual([...loaded, next]);
        await reopened.truncateFrom('t', 'recovered-2');
        expect(await makeFolderStore(files).loadAllTurns('t')).toEqual(loaded.slice(0, 2));
    });

    it('tells damaged busywork from busywork that was deleted', async () => {
        const { files, store, folder } = await startConversation();
        await store.saveTurns('t', [makeReply('a1', [makeCall('c1', {}, makeOutput(400))], 9)]);
        const work = (await files.read(`${folder}/work.1.gz`))!.slice();
        work.fill(0, 50, 90);
        await files.write(`${folder}/work.1.gz`, work);
        const { turns, damage } = await makeFolderStore(files).loadWindow('t', { limit: 10 });
        expect(getToolCalls(turns[0])[0].result?.text).toBe(makeOutput(400).slice(0, 200));
        expect(damage?.problems).toEqual(["Part of work.1.gz can't be read"]);
        await files.remove(`${folder}/work.1.gz`);
        expect((await makeFolderStore(files).loadWindow('t', { limit: 10 })).damage).toBeUndefined();
    });

    it("guesses a conversation's metadata if that is damaged or missing", async () => {
        const { files, store } = await startConversation();
        await store.saveThreadMeta({ ...makeMeta('sub'), parentId: 't' });
        await store.saveTurns('t', [{ ...makeTextTurn('user', 'Fix it'), workingFolder: '/dev', createdAt: 5 }]);
        const project = (await files.list('')).find(name => name.startsWith('dev-'))!;
        const folder = `${project}/${(await files.list(project))[0]}`;
        await files.write(`${folder}/meta.json`, bytes('{ not JSON'));
        await files.write('no-folder/notes/readme.txt', bytes('Not a conversation'));

        const reopened = makeFolderStore(files);
        const metas = await reopened.listThreads();
        const meta = metas.find(item => item.id !== 'sub')!;
        expect(metas).toHaveLength(2);
        expect(meta).toMatchObject({ title: 'T', createdAt: 5, turnCount: 1, preview: 'Fix it', workingFolder: '/dev' });
        expect(metas.find(item => item.id === 'sub')?.parentId).toBe(meta.id);
        expect((await reopened.loadWindow(meta.id, { limit: 1 })).damage?.problems).toEqual([
            'There is no usable meta.json, so the title and settings were guessed',
            "meta.json can't be read, so it was renamed to meta.json.damaged",
        ]);
        await reopened.saveThreadMeta({ ...meta, title: 'Named' });
        expect((await makeFolderStore(files).getThreadMeta(meta.id))?.title).toBe('Named');
    });

    it.each(Array.from({ length: 40 }, (_, i) => i + 1))('survives random damage (%i)', async seed => {
        const random = makeRandom(seed);
        const { files, store, folder } = await startConversation();
        let turns: ChatTurn[] = [];
        for (let step = 0; step < 40; step++) {
            const last = turns.at(-1);
            if (!last || last.completedAt !== undefined) {
                turns = [...turns, makeTextTurn('user', `Prompt ${step}`), makeReply(`r${step}`, [])];
            } else {
                turns = [...turns.slice(0, -1), changeReply(last, step, random)];
            }
            await store.saveTurns('t', turns.slice(-2));
        }
        const names = (await files.list(folder)).filter(name => name !== 'subagents' && name !== 'pictures');
        for (let i = 0; i <= random(4); i++) {
            const path = `${folder}/${names[random(names.length)]}`;
            const data = (await files.read(path))!.slice();
            const start = random(data.length);
            const kind = random(4);
            if (kind === 0) {
                await files.truncate(path, start);
            } else {
                // Changes a byte, or fills a disk sector with zeros or something else
                data.fill(kind === 1 ? 48 + random(75) : kind === 2 ? 0 : random(256), start,
                    start + (kind === 1 ? 1 : 512));
                await files.write(path, data);
            }
        }

        const reopened = makeFolderStore(files);
        const [meta] = await reopened.listThreads();
        const loaded = await reopened.loadAllTurns(meta.id);
        const next = [makeTextTurn('user', 'Next'), makeReply('next', [makeCall('c', {}, makeOutput(500))], 99)];
        await reopened.saveTurns(meta.id, next);
        const again = makeFolderStore(files);
        const all = await again.loadAllTurns(meta.id);
        expect(all.slice(-2)).toEqual(next);
        expect(all.slice(0, -2)).toEqual(loaded);
        if (loaded.length > 0) {
            await again.truncateFrom(meta.id, all[loaded.length >> 1].id);
            expect(await makeFolderStore(files).loadAllTurns(meta.id)).toEqual(loaded.slice(0, loaded.length >> 1));
        }
    });

    it('forgets a change it could not save, rejecting the call', async () => {
        const { files, store } = await startConversation();
        const write = vi.spyOn(files, 'write').mockRejectedValue(new Error('disk full'));
        await expect(store.saveThreadMeta({ ...makeMeta('t'), title: 'Unsaved' })).rejects.toThrow('disk full');
        write.mockRestore();
        expect((await store.getThreadMeta('t'))?.title).toBe('T');
    });

    it('lets two tabs use the same database', async () => {
        const name = `tabs-${Math.random()}`;
        const [one, two] = [makeFolderStore(makeIndexedDBFiles(name)), makeFolderStore(makeIndexedDBFiles(name))];
        await one.saveThreadMeta(makeMeta('t'));
        for (let i = 0; i < 6; i++) {
            const store = i % 2 ? one : two;
            await store.saveTurns('t', [makeReply(`a${i}`, [makeCall('c', {}, makeOutput(100 + i))], 9)]);
        }
        const turns = await one.loadAllTurns('t');
        expect(turns.map(turn => turn.id)).toEqual(['a0', 'a1', 'a2', 'a3', 'a4', 'a5']);
        expect(turns.map(turn => getToolCalls(turn)[0].result?.text))
            .toEqual([100, 101, 102, 103, 104, 105].map(makeOutput));
        expect(await two.loadAllTurns('t')).toEqual(turns);
    });

    it('Regression_2026_12_tabLock serializes concurrent saves from separate tabs', async () => {
        let queue: Promise<unknown> = Promise.resolve();
        vi.stubGlobal('navigator', { locks: {
            request(_name: string, task: () => Promise<unknown>) {
                const pending = queue.then(task);
                queue = pending.catch(() => undefined);
                return pending;
            },
        } });
        try {
            const name = `concurrent-${Math.random()}`;
            const stores = [makeFolderStore(makeIndexedDBFiles(name)), makeFolderStore(makeIndexedDBFiles(name))];
            await stores[0].saveThreadMeta(makeMeta('t'));
            const turns = Array.from({ length: 10 }, (_, i) =>
                makeReply(`a${i}`, [makeCall('c', {}, makeOutput(400 + i))], 9));
            await Promise.all(turns.map((turn, i) => stores[i % 2].saveTurns('t', [turn])));
            expect(await stores[0].loadAllTurns('t')).toEqual(turns);
            expect(await stores[1].loadAllTurns('t')).toEqual(turns);
        } finally {
            vi.unstubAllGlobals();
        }
    });

    async function startConversation(): Promise<{ files: StoreFiles; store: ThreadStore; folder: string }> {
        const files = makeMemoryFiles();
        const store = makeFolderStore(files);
        await store.saveThreadMeta({ ...makeMeta('t'), titleManual: true });
        const [name] = await files.list('no-folder');
        return { files, store, folder: `no-folder/${name}` };
    }
});

/** Adds to a reply, or finishes or changes what is in it, as a run would. */
function changeReply(turn: ChatTurn, step: number, random: (below: number) => number): ChatTurn {
    const parts = [...turn.parts];
    const last = parts.at(-1);
    const choice = random(9);
    if (last?.kind === 'tool' && last.call.running) {
        parts[parts.length - 1] = makeCall(last.call.id, last.call.arguments, makeOutput(random(1500)));
    } else if (choice < 2 && last?.kind === 'text') {
        parts[parts.length - 1] = { ...last, text: `${last.text} more` };
    } else if (choice < 4) {
        parts.push({ kind: choice === 2 ? 'text' : 'reasoning', text: makeOutput(random(12) + 1) });
    } else if (choice < 7) {
        const { result: _none, ...call } = makeCall(`c${step}`, { content: makeOutput(random(9)) }, '').call;
        parts.push({ kind: 'tool', call: { ...call, running: true } });
    } else if (choice === 7) {
        parts.push({ kind: 'compaction', summary: `Summary ${step}` });
    } else {
        return { ...turn, completedAt: step };
    }
    return { ...turn, parts };
}

function makeReply(id: string, parts: TurnPart[], completedAt?: number): ChatTurn {
    return { id, role: 'assistant', parts, createdAt: 1, ...completedAt && { completedAt } };
}

function makeCall(id: string, args: Record<string, unknown>, output: string) {
    const result = { ok: true, text: output };
    const call: ToolCallRecord = { id, name: 'run', arguments: args, running: false, result };
    return { kind: 'tool' as const, call };
}

function makeOutput(lines: number): string {
    return Array.from({ length: lines }, (_, i) => LONG + i).join('\n');
}

function makeMeta(id: string): ThreadMeta {
    return { id, title: id.toUpperCase(), createdAt: 1, updatedAt: 1, turnCount: 0 };
}

async function makeTempFiles(): Promise<StoreFiles> {
    const dir = await mkdtemp(join(tmpdir(), 'arc-files-'));
    tempDirs.push(dir);
    return makeDiskFiles(dir);
}

async function readLines(files: StoreFiles, path: string): Promise<Record<string, unknown>[]> {
    return text(await files.read(path)).trim().split('\n').map(line => JSON.parse(line) as Record<string, unknown>);
}

/** Makes a repeatable random number generator. */
function makeRandom(seed: number): (below: number) => number {
    let state = seed;
    return below => {
        state = (Math.imul(state, 1103515245) + 12345) & 0x7fffffff;
        return (state >>> 8) % below;
    };
}

function bytes(value: string): Uint8Array {
    return new TextEncoder().encode(value);
}

function text(value: Uint8Array | undefined): string {
    return new TextDecoder().decode(value);
}

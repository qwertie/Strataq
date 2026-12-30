// @vitest-environment node
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { makeBackend, type Backend, type BackendOptions } from '../backend/index.js';
import { getMirrorSetting } from '../core/backend-protocol.js';
import { connectEngine, pairDevice, type RemoteEngine } from '../core/RemoteEngine.js';
import { makeApiHarness } from '../harnesses/api-harness.js';
import type { MessageSocket } from '../socket.js';
import { makeThreadMeta } from '../store/thread-data.js';
import { getTurnText } from '../turns.js';
import type { InferenceProvider } from '../types.js';
import { makeSocketPair } from './fake-socket.js';

const cleanups: (() => Promise<unknown>)[] = [];
afterEach(async () => {
    for (const cleanup of cleanups.splice(0).reverse()) {
        await cleanup();
    }
});

describe('pairing', () => {
    it('lets only trusted and paired devices use the backend, until they are removed', async () => {
        const { backend, connect } = await startBackend('A');
        await expect(connectEngine({ connect })).rejects.toThrow('Pair this device');
        await expect(connectEngine({ connect, token: 'x' })).rejects.toThrow('not paired');

        const local = await open(() => connect(true));
        const { code } = await local.callBackend('makePairingCode');
        await expect(pairDevice({ connect }, '00000000', 'Phone')).rejects.toThrow('wrong');
        const token = await pairDevice({ connect }, code, 'Phone');
        await expect(pairDevice({ connect }, code, 'Phone')).rejects.toThrow('no pairing code');

        const phone = await connectEngine({ connect, token });
        cleanups.push(() => phone.dispose());
        const [device] = await phone.callBackend('listDevices');
        expect(device).toEqual({ id: device.id, name: 'Phone', pairedAt: expect.any(Number) });
        await local.callBackend('removeDevice', device.id);
        await vi.waitFor(() => expect(phone.isConnected).toBe(false));
        await expect(connectEngine({ connect, token })).rejects.toThrow('not paired');
        expect(backend.makePairingCode()).toMatch(/^\d{8}$/);
    });

    it('ends a code after five wrong guesses', async () => {
        const { backend, connect } = await startBackend('A');
        const code = backend.makePairingCode();
        const wrong = code === '00000000' ? '11111111' : '00000000';
        for (let i = 0; i < 5; i++) {
            await expect(pairDevice({ connect }, wrong, 'X')).rejects.toThrow('wrong');
        }
        await expect(pairDevice({ connect }, code, 'X')).rejects.toThrow('no pairing code');
    });
});

describe('machines', () => {
    it('uses another machine\'s files, and passes on its engine to a client', async () => {
        const { a, b, local } = await startTwoMachines();
        const workspace = a.machines.getWorkspace('B');
        expect(await workspace.writeFiles([{ path: 'x.txt', content: 'hi' }])).toEqual({ 'x.txt': { ok: true } });
        expect((await workspace.readFiles(['x.txt']))['x.txt'].content).toBe('hi');
        expect(await local.callBackend('listMachines')).toEqual([{ name: 'B', url: 'B', isConnected: true }]);

        const throughA = await local.connectMachine('B');
        cleanups.push(() => throughA.dispose());
        await b.engine.catalog.add({ id: 't1', title: 'On B', createdAt: 1, updatedAt: 1, turnCount: 1 });
        await vi.waitFor(() => expect(throughA.catalog.threads.map(meta => meta.title)).toEqual(['On B']));
        expect(local.catalog.threads).toEqual([]);

        await local.callBackend('removeMachine', 'B');
        expect(() => a.machines.getWorkspace('B')).toThrow('no machine "B"');
    });

    it('Bug_2026_12_removed_machine_closes_relays', async () => {
        const { local } = await startTwoMachines();
        const remote = await local.connectMachine('B');
        cleanups.push(() => remote.dispose());
        await local.callBackend('removeMachine', 'B');
        await vi.waitFor(() => expect(remote.isConnected).toBe(false));
    });

    it('tells a client when the machine behind the backend goes away', async () => {
        const { local, socketsOfB } = await startTwoMachines();
        const throughA = await local.connectMachine('B');
        cleanups.push(() => throughA.dispose());
        const events: string[] = [];
        throughA.subscribe(event => events.push(event.kind));
        socketsOfB.at(-1)!.close();
        await vi.waitFor(() => expect(events).toEqual(['reconnected']));
        expect(local.isConnected).toBe(true);
    });
});

describe('mirroring', () => {
    it('copies conversations to another machine, and takes over what happened there', async () => {
        const { a, b, local } = await startTwoMachines();
        local.settings.set(getMirrorSetting('B'), true);
        const id = await startThread(a, 'C:/dev/app');
        await a.mirror.syncAll();
        expect(await summarize(b, id)).toEqual(['one', 'Reply of A']);
        // The folder is still the one on A
        expect(b.engine.catalog.getMeta(id)).toMatchObject({ title: 'one', workingFolder: 'C:/dev/app @ A' });
        expect(a.engine.catalog.getMeta(id)?.workingFolder).toBe('C:/dev/app');

        await b.engine.send(id, { text: 'two' }, { workingFolder: 'C:/dev/app @ A' }, 'queue');
        await a.mirror.syncAll();
        expect(await summarize(a, id)).toEqual(['one', 'Reply of A',
            expect.stringMatching(/^Your working folder changed to .* on the machine A[^]*two$/), 'Reply of B']);
        expect(a.engine.catalog.getMeta(id)).toMatchObject({ turnCount: 4, workingFolder: 'C:/dev/app' });

        const third = (await a.engine.catalog.store.loadAllTurns(id))[2].id;
        await a.engine.rewind(id, third);
        await a.engine.catalog.rename(id, 'New title');
        await a.mirror.syncAll();
        expect(await summarize(b, id)).toEqual(['one', 'Reply of A']);
        expect(b.engine.catalog.getMeta(id)?.title).toBe('New title');
        expect(b.engine.catalog.threads).toHaveLength(1);
    });

    it('makes two conversations of one that was continued on both machines', async () => {
        const { a, b, local } = await startTwoMachines();
        local.settings.set(getMirrorSetting('B'), true);
        const id = await startThread(a);
        await a.mirror.syncAll();
        await a.engine.send(id, { text: 'on A' }, {}, 'queue');
        await b.engine.send(id, { text: 'on B' }, {}, 'queue');
        await a.mirror.syncAll();

        expect(await summarize(a, id)).toEqual(['one', 'Reply of A', 'on A', 'Reply of A']);
        expect(await summarize(b, id)).toEqual(await summarize(a, id));
        const split = b.engine.catalog.threads.find(meta => meta.id !== id)!;
        expect(split.title).toBe('one (from B)');
        expect(await summarize(b, split.id)).toEqual(['one', 'Reply of A', 'on B', 'Reply of B',
            expect.stringContaining('differs after turn 2')]);
        expect(a.engine.catalog.threads).toHaveLength(1);
    });

    it('doesn\'t bring back a copy that the user deleted, unless the conversation goes on', async () => {
        const { a, b, local } = await startTwoMachines();
        local.settings.set(getMirrorSetting('B'), true);
        const id = await startThread(a);
        await a.mirror.syncAll();
        await b.engine.deleteThread(id);
        await a.mirror.syncAll();
        expect(b.engine.catalog.threads).toEqual([]);
        await a.engine.send(id, { text: 'more' }, {}, 'queue');
        await a.mirror.syncAll();
        expect(await summarize(b, id)).toEqual(['one', 'Reply of A', 'more', 'Reply of A']);
    });

    it('Bug_2026_12_bidirectional_mirror_agreement', async () => {
        const { a, b, local } = await startTwoMachines();
        await b.machines.add('A', a.makePairingCode());
        b.engine.settings.set(getMirrorSetting('A'), true);
        local.settings.set(getMirrorSetting('B'), true);
        const id = await startThread(a);
        await b.mirror.syncAll();
        await a.mirror.syncAll();
        await a.engine.send(id, { text: 'only A changed' }, {}, 'queue');
        await b.mirror.syncAll();
        expect(await summarize(b, id)).toEqual(await summarize(a, id));
        expect(a.engine.catalog.threads).toHaveLength(1);
    });

    it('Bug_2026_12_mirror_detects_edited_turns', async () => {
        const { a, b, local } = await startTwoMachines();
        local.settings.set(getMirrorSetting('B'), true);
        const id = await startThread(a);
        await a.mirror.syncAll();
        const turns = await a.engine.catalog.store.loadAllTurns(id);
        turns[0] = { ...turns[0], parts: [{ kind: 'text', text: 'edited' }] };
        await a.engine.catalog.store.saveTurns(id, turns);
        a.engine.emit({ kind: 'turn', threadId: id, turn: turns[0], isOld: true });
        await a.mirror.syncAll();
        expect(await summarize(b, id)).toEqual(['edited', 'Reply of A']);
    });

    it('Bug_2026_12_mirror_clears_removed_metadata', async () => {
        const { a, b, local } = await startTwoMachines();
        local.settings.set(getMirrorSetting('B'), true);
        const id = await startThread(a, 'C:/dev/app');
        await a.mirror.syncAll();
        await a.engine.catalog.update(id, { workingFolder: undefined });
        await a.mirror.syncAll();
        expect(b.engine.catalog.getMeta(id)?.workingFolder).toBeUndefined();
        const getVersions = ({ mirror }: Backend) => (
            mirror.methods['mirror.getVersions'] as (ids: string[]) => Promise<Record<string, string>>)([id]);
        expect(await getVersions(b)).toEqual(await getVersions(a));
    });

    it('Bug_2026_12_mirror_copies_annotation_only_changes', async () => {
        const { a, b, local } = await startTwoMachines();
        local.settings.set(getMirrorSetting('B'), true);
        const id = await startThread(a);
        await a.mirror.syncAll();
        const annotations = await a.engine.catalog.store.loadAnnotations(id);
        annotations.blocks = { b1: { collapsed: true } };
        await a.engine.saveAnnotations(id, annotations, {});
        await a.mirror.syncAll();
        expect(await b.engine.catalog.store.loadAnnotations(id)).toEqual(annotations);
    });

    it('keeps a message sent while a copy is stored, and drafts to themselves', async () => {
        const { a, b, local } = await startTwoMachines();
        local.settings.set(getMirrorSetting('B'), true);
        const id = await startThread(a);
        await a.mirror.syncAll();
        await a.engine.send(id, { text: 'two' }, {}, 'queue');
        await b.engine.saveAnnotations(id, { blocks: {}, notes: [], draft: { text: 'Mine', pictures: [] } }, {});
        const { store } = b.engine.catalog;
        const saveTurns = store.saveTurns.bind(store);
        store.saveTurns = async (...args) => {
            store.saveTurns = saveTurns;
            await b.engine.send(id, { text: 'three' }, {}, 'queue');
            await saveTurns(...args);
        };
        await a.mirror.syncAll();
        await vi.waitFor(async () => expect(await summarize(b, id))
            .toEqual(['one', 'Reply of A', 'two', 'Reply of A', 'three', 'Reply of B']));
        expect((await store.loadAnnotations(id)).draft?.text).toBe('Mine');
        expect(b.engine.catalog.threads).toHaveLength(1);
        await vi.waitFor(() => expect(b.engine.getActivity(id)?.isBusy ?? false).toBe(false));
        await a.mirror.syncAll();
        expect(await summarize(a, id)).toEqual(await summarize(b, id));
        expect((await a.engine.catalog.store.loadAnnotations(id)).draft).toBeUndefined();
    });

    async function startThread({ engine }: Backend, workingFolder?: string): Promise<string> {
        await engine.catalog.add({ ...makeThreadMeta('t1', 'New chat'), workingFolder });
        await engine.send('t1', { text: 'one' }, { workingFolder }, 'queue');
        return 't1';
    }

    async function summarize({ engine }: Backend, id: string): Promise<string[]> {
        return (await engine.catalog.store.loadAllTurns(id)).map(getTurnText);
    }
});

/** Starts machine B, and machine A as a paired device of it. `local` is a client of A. */
async function startTwoMachines() {
    let a: Awaited<ReturnType<typeof startBackend>>;
    const b = await startBackend('B', async () => a.connect());
    const socketsOfB: MessageSocket[] = [];
    a = await startBackend('A', async () => {
        const socket = await b.connect();
        socketsOfB.push(socket);
        return socket;
    });
    const local = await open(() => a.connect(true));
    await local.callBackend('addMachine', 'B', b.backend.makePairingCode());
    return { a: a.backend, b: b.backend, local, socketsOfB };
}

async function startBackend(name: string, connectMachine?: BackendOptions['connectMachine']) {
    const [dataDir, defaultFolder] = [await makeTempDir(), await makeTempDir()];
    const provider: InferenceProvider = {
        id: 'fake',
        async *streamChat() {
            yield { kind: 'content', text: `Reply of ${name}` };
        },
    };
    const backend: Backend = makeBackend({
        name, dataDir, defaultFolder, harnesses: [makeApiHarness(provider)], connectMachine, autoTitle: false,
    });
    cleanups.push(() => backend.close());
    return {
        backend,
        defaultFolder,
        async connect(isTrusted = false): Promise<MessageSocket> {
            const [client, server] = makeSocketPair();
            backend.serve(server, { isTrusted });
            return client;
        },
    };
}

async function open(connect: () => Promise<MessageSocket>): Promise<RemoteEngine> {
    const engine = await connectEngine({ connect });
    cleanups.push(() => engine.dispose());
    return engine;
}

async function makeTempDir(): Promise<string> {
    const dir = await mkdtemp(join(tmpdir(), 'arc-backend-'));
    cleanups.push(() => rm(dir, { recursive: true, force: true }));
    return dir;
}

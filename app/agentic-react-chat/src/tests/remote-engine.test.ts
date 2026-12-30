// @vitest-environment node
import { afterEach, describe, expect, it, vi } from 'vitest';

import { ArcViewModel } from '../core/ArcViewModel.js';
import { applyTurnChange, getTurnChange } from '../core/engine-protocol.js';
import { LocalEngine, type LocalEngineOptions } from '../core/LocalEngine.js';
import { connectEngine, type RemoteEngine } from '../core/RemoteEngine.js';
import { serveEngine } from '../core/serve-engine.js';
import { makeSubagentThreadId, TurnRunner } from '../core/TurnRunner.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { makeApiHarness } from '../harnesses/api-harness.js';
import { makeQuestionPlugin } from '../plugins/question-plugin.js';
import { makeRpcClient, serveRpc } from '../rpc.js';
import type { MessageSocket } from '../socket.js';
import { makeThreadMeta } from '../store/thread-data.js';
import { makeMemoryStore } from '../store/memory-store.js';
import { makeMemorySettingsStorage } from '../store/settings-store.js';
import { getToolCalls, getTurnText } from '../turns.js';
import type { ChatTurn, InferenceProvider } from '../types.js';
import { makeSocketPair } from './fake-socket.js';
import { getQuestions, makeTextTurn } from './turn-helpers.js';

const cleanups: (() => Promise<unknown>)[] = [];
afterEach(async () => {
    await Promise.all(cleanups.splice(0).map(cleanup => cleanup()));
});

describe('rpc', () => {
    it('passes results, errors, events and cancellation between the sides', async () => {
        const [client, server] = makeSocketPair();
        const events: unknown[] = [];
        const reasons: string[] = [];
        const { send } = serveRpc(server, name => ({
            add: (a: number, b?: number) => a + (b ?? 100),
            fail: () => Promise.reject(new Error('No luck')),
            async wait(this: AbortSignal) {
                await new Promise(resolve => this.addEventListener('abort', resolve));
                reasons.push('cancelled');
            },
        } as Record<string, (this: AbortSignal, ...args: never[]) => unknown>)[name]);
        const { call } = makeRpcClient(client, event => events.push(event));

        expect(await call('add', [1, 2])).toBe(3);
        expect(await call('add', [1, undefined])).toBe(101);
        await expect(call('fail')).rejects.toThrow('No luck');
        await expect(call('nothing')).rejects.toThrow('Unknown method: nothing');
        send({ hello: 1 });
        const abort = new AbortController();
        const waiting = call('wait', [], abort.signal);
        abort.abort();
        await waiting;
        expect(reasons).toEqual(['cancelled']);
        expect(events).toEqual([{ hello: 1 }]);
    });

    it('fails calls when the socket closes, tells their methods, and ignores malformed messages', async () => {
        const [client, server] = makeSocketPair();
        let isStopped = false;
        serveRpc(server, () => async function wait(this: AbortSignal) {
            await new Promise(resolve => this.addEventListener('abort', resolve));
            isStopped = true;
        });
        const { call } = makeRpcClient(client, () => {});
        client.send('not json');
        client.send('null');
        const waiting = call('wait');
        await new Promise(resolve => setTimeout(resolve));
        client.close();
        await expect(waiting).rejects.toThrow('connection');
        await vi.waitFor(() => expect(isStopped).toBe(true));
        await expect(call('wait')).rejects.toThrow('connection');
    });
});

describe('getTurnChange', () => {
    it('sends just the text that was added', () => {
        const old = makeTextTurn('assistant', 'Hello', 'a1');
        const next: ChatTurn = { ...old, parts: [{ ...old.parts[0], kind: 'text', text: 'Hello world' }] };
        expect(getTurnChange(old, next)).toEqual({ keep: 1, append: ' world', parts: [] });
    });

    it.each<[string, (turn: ChatTurn) => ChatTurn]>([
        ['nothing', turn => turn],
        ['a new part', turn => ({ ...turn, parts: [...turn.parts, { kind: 'reasoning', text: 'Hm' }] })],
        ['a replaced text', turn => ({ ...turn, parts: [{ kind: 'text', text: 'Bye' }] })],
        ['removed parts', turn => ({ ...turn, parts: [] })],
        ['a new and a removed field', turn => ({ ...turn, model: undefined, error: 'Oops', completedAt: 5 })],
        ['a growing text and a new part', turn => ({
            ...turn, parts: [{ kind: 'text', text: 'Hello!' }, { kind: 'text', text: 'More' }],
        })],
    ])('reproduces %s', (_name, change) => {
        const old: ChatTurn = { ...makeTextTurn('assistant', 'Hello', 'a1'), model: 'm1' };
        const next = change(old);
        const sent = JSON.parse(JSON.stringify(getTurnChange(old, next)));
        expect(applyTurnChange(old, sent)).toEqual(next);
    });
});

describe('RemoteEngine', () => {
    it('Bug_2026_12_reloadTurnCount counts turns added while a reconnect window is loading', async () => {
        const { engine, openApp } = startBackend(async function* () {
            yield { kind: 'content', text: 'Reply' };
        });
        const { thread } = await openApp();
        await thread.send('First');
        await vi.waitFor(() => expect(thread.isBusy).toBe(false));
        const delayed = holdNextWindow(engine);
        const reloading = thread.reload();
        await delayed.captured;
        await thread.send('Second');
        await vi.waitFor(() => expect(thread.isBusy).toBe(false));
        delayed.release();
        await reloading;
        expect(thread.turns).toHaveLength(4);
        expect(thread.totalTurns).toBe(4);
    });

    it('Bug_2026_12_deletedSubagent disposes loaded subagent views when their parent is deleted', async () => {
        const { engine, openApp } = startBackend(async function* () {});
        await engine.init();
        await engine.catalog.add({ ...makeThreadMeta('parent', 'Parent'), turnCount: 1 });
        await engine.catalog.add({ ...makeThreadMeta('child', 'Child'), parentId: 'parent' });
        const { vm } = await openApp();
        const child = vm.getThread('child');
        const dispose = vi.spyOn(child, 'dispose');
        await engine.deleteThread('parent');
        expect(dispose).toHaveBeenCalledOnce();
    });

    it('Bug_2026_12_subagentRecovery keeps a subagent restarted during recovery', async () => {
        let runner!: ReviewTurnRunner;
        const { engine } = startBackend(async function* () {}, {
            make: { turnRunner: engine => (runner = new ReviewTurnRunner(engine)) },
        });
        await engine.init();
        const id = makeSubagentThreadId('parent', 'child');
        await engine.catalog.add(makeThreadMeta('parent', 'Parent'));
        await engine.catalog.add({
            ...makeThreadMeta(id, 'Child'), parentId: 'parent',
            agent: { id: 'child', status: 'running' },
        });
        await engine.catalog.store.saveTurns(id, [makeTextTurn('assistant', 'Old run', 'old')]);
        const gate = makeGate();
        const captured = makeGate();
        const load = engine.catalog.store.loadWindow;
        vi.spyOn(engine.catalog.store, 'loadWindow').mockImplementationOnce(async (...args) => {
            const win = await load(...args);
            captured.open();
            await gate.promise;
            return win;
        });
        const recovery = runner.stopLostSubagents([engine.catalog.getMeta(id)!]);
        await captured.promise;
        runner.startSubagent('parent', 'child');
        gate.open();
        await recovery;
        await engine.catalog.settleWrites();
        expect(engine.catalog.getMeta(id)?.agent?.status).toBe('running');
        expect(runner.findSubagentTurn(id)?.completedAt).toBeUndefined();
    });

    it('Bug_2026_12_offlineDeletion leaves a conversation deleted while the client was offline', async () => {
        const { engine, openApp, sockets, setOnline } = startBackend(async function* () {});
        const { vm, thread } = await openApp();
        await thread.send('Stored');
        await vi.waitFor(() => expect(thread.isBusy).toBe(false));
        setOnline(false);
        sockets[0].close();
        await engine.deleteThread(thread.id);
        setOnline(true);
        await vi.waitFor(() => expect((vm.engine as RemoteEngine).isConnected).toBe(true), 3000);
        expect(vm.catalog.getMeta(thread.id)).toBeUndefined();
        expect(vm.activeId).not.toBe(thread.id);
    });

    it('Bug_2026_12_busyDeletion keeps a conversation whose deletion the backend refuses', async () => {
        const { engine, openApp } = startBackend(async function* () {});
        const { vm, thread } = await openApp();
        await vm.catalog.storeNow(thread.id);
        // The backend became busy before this client heard its activity event.
        vi.spyOn(engine.getConversation(thread.id), 'isBusy', 'get').mockReturnValue(true);
        await vm.deleteThread(thread.id);
        expect(engine.catalog.getMeta(thread.id)).toBeDefined();
        expect(vm.catalog.getMeta(thread.id)).toBeDefined();
        expect(vm.activeId).toBe(thread.id);
    });

    it('Bug_2026_12_initDisconnect does not subscribe after the client disconnects during init', async () => {
        const { engine, openApp, sockets } = startBackend(async function* () {});
        const gate = makeGate();
        const loading = makeGate();
        const load = engine.loadThreads.bind(engine);
        vi.spyOn(engine, 'loadThreads').mockImplementationOnce(async () => {
            loading.open();
            await gate.promise;
            await load();
        });
        const subscribe = vi.spyOn(engine, 'subscribe');
        const opening = openApp();
        await loading.promise;
        sockets[0].close();
        await expect(opening).rejects.toThrow('connection');
        gate.open();
        await new Promise(resolve => setTimeout(resolve));
        expect(subscribe).not.toHaveBeenCalled();
    });

    it('Bug_2026_12_initSnapshot keeps a thread added while the initial list is loading', async () => {
        const { engine, openApp } = startBackend(async function* () {});
        await engine.init();
        const gate = makeGate();
        const captured = makeGate();
        const list = engine.catalog.store.listThreads;
        vi.spyOn(engine.catalog.store, 'listThreads').mockImplementationOnce(async options => {
            const metas = await list(options);
            captured.open();
            await gate.promise;
            return metas;
        });
        const opening = openApp();
        await captured.promise;
        await engine.catalog.add({ ...makeThreadMeta('other', 'Other'), turnCount: 1 });
        gate.open();
        const { vm } = await opening;
        expect(vm.catalog.getMeta('other')?.title).toBe('Other');
    });

    it('Bug_2026_12_pendingMetadata reveals later server edits once its patch is acknowledged', async () => {
        const { engine, openApp } = startBackend(async function* () {});
        const { vm, thread } = await openApp();
        await vm.catalog.storeNow(thread.id);
        const update = engine.catalog.update.bind(engine.catalog);
        vi.spyOn(engine.catalog, 'update').mockImplementationOnce(async (id, change) => {
            const result = await update(id, change);
            await engine.catalog.patch(id, { title: 'Later title' });
            return result;
        });
        await vm.catalog.rename(thread.id, 'My title');
        expect(engine.catalog.getMeta(thread.id)?.title).toBe('Later title');
        expect(vm.catalog.getMeta(thread.id)?.title).toBe('Later title');
    });

    it('Bug_2026_12_rewindDuringLoad does not restore removed turns from an older window', async () => {
        const { engine, openApp } = startBackend(async function* () {
            yield { kind: 'content', text: 'Reply' };
        });
        const first = await openApp();
        await first.thread.send('First');
        await vi.waitFor(() => expect(first.thread.isBusy).toBe(false));
        const delayed = holdNextWindow(engine);
        const opening = openApp();
        await delayed.captured;
        await first.thread.rewindTo(first.thread.turns[0].id);
        delayed.release();
        const { thread } = await opening;
        expect(thread.turns).toEqual([]);
        expect(thread.totalTurns).toBe(0);
    });

    it('streams a reply that the backend\'s agent writes, and stores the conversation there', async () => {
        const gate = makeGate();
        const { engine, openApp } = startBackend(async function* () {
            yield { kind: 'content', text: 'Hello' };
            await gate.promise;
            yield { kind: 'content', text: ' world' };
        });
        const { thread } = await openApp();
        expect(await engine.catalog.store.listThreads()).toEqual([]);

        await thread.send('Hi');
        await vi.waitFor(() => expect(summarize(thread)).toEqual(['Hi', 'A:Hello']));
        expect(thread.isBusy).toBe(true);
        gate.open();
        await vi.waitFor(() => expect(thread.isBusy).toBe(false));
        expect(summarize(thread)).toEqual(['Hi', 'A:Hello world']);
        const [meta] = await engine.catalog.store.listThreads();
        expect(meta).toMatchObject({ id: thread.id, title: 'Hi', turnCount: 2 });
        expect(await engine.catalog.store.loadAllTurns(thread.id)).toEqual(JSON.parse(JSON.stringify(thread.turns)));
    });

    it('works on after the app closes, and shows the run to the next app', async () => {
        const gate = makeGate();
        const { openApp } = startBackend(async function* () {
            yield { kind: 'content', text: 'One' };
            await gate.promise;
            yield { kind: 'content', text: ' two' };
        });
        const first = await openApp();
        await first.thread.send('Count');
        await vi.waitFor(() => expect(summarize(first.thread)).toEqual(['Count', 'A:One']));
        await first.vm.engine.dispose();

        const { vm, thread } = await openApp();
        expect(thread.id).toBe(first.thread.id);
        expect(vm.getThreadStatus(thread.id)).toBe('working');
        expect(summarize(thread)).toEqual(['Count', 'A:One']);
        gate.open();
        await vi.waitFor(() => expect(summarize(thread)).toEqual(['Count', 'A:One two']));
    });

    it('keeps two apps in step: turns, titles, prompts, settings, rewinding and deletion', async () => {
        const { openApp } = startBackend(async function* () {
            yield { kind: 'content', text: 'Yes' };
        });
        const { vm: a, thread } = await openApp();
        await thread.send('Hi');
        await vi.waitFor(() => expect(thread.isBusy).toBe(false));
        const { vm: b, thread: same } = await openApp();
        expect(same.id).toBe(thread.id);

        await same.send('Again');
        await vi.waitFor(() => expect(summarize(thread)).toEqual(['Hi', 'A:Yes', 'Again', 'A:Yes']));
        await a.catalog.rename(thread.id, 'Renamed');
        await vi.waitFor(() => expect(b.catalog.threads[0].title).toBe('Renamed'));
        thread.setDraft('Half a prom', []);
        await vi.waitFor(() => expect(same.draftText).toBe('Half a prom'));
        thread.setDraft('', []);
        a.setGroupByFolder(true);
        await vi.waitFor(() => expect(b.groupByFolder).toBe(true));

        await vi.waitFor(() => expect(same.isBusy).toBe(false));
        await same.rewindTo(same.turns[2].id);
        await vi.waitFor(() => expect(summarize(thread)).toEqual(['Hi', 'A:Yes']));
        expect(same.draftText).toBe('Again');

        await b.deleteThread(thread.id);
        await vi.waitFor(() => expect(a.catalog.threads).toEqual([]));
        expect(a.activeId).not.toBe(thread.id);
    });

    it('reconnects, and shows what happened meanwhile', async () => {
        const gate = makeGate();
        const { engine, openApp, sockets, setOnline } = startBackend(async function* () {
            yield { kind: 'content', text: 'Before' };
            await gate.promise;
            yield { kind: 'content', text: ' after' };
        });
        const { thread, vm } = await openApp();
        const remote = vm.engine as RemoteEngine;
        await thread.send('Go');
        await vi.waitFor(() => expect(summarize(thread)).toEqual(['Go', 'A:Before']));

        setOnline(false);
        sockets[0].close();
        expect(remote.isConnected).toBe(false);
        gate.open();
        await vi.waitFor(() => expect(engine.getActivities()).toEqual({}));
        const renaming = vm.catalog.rename(thread.id, 'Offline title');
        setOnline(true);
        await vi.waitFor(() => expect(remote.isConnected).toBe(true), 3000);
        await vi.waitFor(() => expect(summarize(thread)).toEqual(['Go', 'A:Before after']));
        expect(thread.isBusy).toBe(false);
        await renaming;
        expect(engine.catalog.getMeta(thread.id)?.title).toBe('Offline title');
    });

    it('answers the agent\'s questions, stops it, and delivers and edits follow-ups', async () => {
        let call = 0;
        const { openApp } = startBackend(async function* ({ signal }) {
            call += 1;
            if (call === 1) {
                yield { kind: 'tool_call', id: 'q1', name: 'ask_user', arguments: { question: 'Which?' } };
                yield { kind: 'done', metrics: {}, finish: 'tool_calls' };
            } else {
                yield { kind: 'content', text: `Reply ${call}` };
                await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
            }
        }, { plugins: [makeQuestionPlugin()] });
        const { thread, vm } = await openApp();
        await thread.send('Ask me');
        await vi.waitFor(() => expect(vm.getThreadStatus(thread.id)).toBe('question'));
        await thread.answerQuestion(getQuestions(thread.turns[1])[0].id, 'This one');
        await vi.waitFor(() => expect(getTurnText(thread.turns[1])).toBe('Reply 2'));
        expect(getToolCalls(thread.turns[1])[0].result?.text).toContain('This one');

        await thread.send('Later');
        await vi.waitFor(() => expect(thread.followups.map(item => item.text)).toEqual(['Later']));
        await thread.editFollowup(thread.followups[0].id);
        expect(thread.draftText).toBe('Later');
        await vi.waitFor(() => expect(thread.followups).toEqual([]));
        thread.stop();
        await vi.waitFor(() => expect(thread.isBusy).toBe(false));
        expect(thread.turns).toHaveLength(2);
    });

    it('takes over new harnesses', async () => {
        const { engine, openApp } = startBackend(async function* () {});
        const { vm } = await openApp();
        const provider: InferenceProvider = {
            id: 'other', async *streamChat() {}, listModels: async () => [{ id: 'm9', isDefault: true }],
        };
        await engine.setHarnesses([makeApiHarness(provider, { name: 'Other' })]);
        await vi.waitFor(() => expect(vm.models.models).toEqual([{ id: 'm9', isDefault: true, harnessId: 'other' }]));
        expect(vm.models.harnesses.map(harness => harness.name)).toEqual(['Other']);
    });
});

/** Starts an engine in place of a backend's, whose model replies with `script`. */
function startBackend(script: InferenceProvider['streamChat'], options: Partial<LocalEngineOptions> = {}) {
    const engine = new LocalEngine({
        harnesses: [makeApiHarness({ id: 'fake', streamChat: script })], store: makeMemoryStore(),
        settingsStorage: makeMemorySettingsStorage(), autoTitle: false, ...options,
    });
    cleanups.push(() => engine.dispose());
    let isOnline = true;
    /** The apps' ends of the connections. */
    const sockets: MessageSocket[] = [];
    return {
        engine,
        sockets,
        setOnline(value: boolean) {
            isOnline = value;
        },
        /** Opens an app with a tab of its own, whose selected conversation is `thread`. */
        async openApp(): Promise<{ vm: ArcViewModel; thread: ThreadViewModel }> {
            const remote = await connectEngine({
                async connect() {
                    if (!isOnline) {
                        throw new Error('Offline');
                    }
                    const [client, server] = makeSocketPair();
                    serveEngine(engine, server);
                    sockets.push(client);
                    return client;
                },
            });
            const vm = new ArcViewModel({ engine: remote, tabStorage: makeMemorySettingsStorage() });
            cleanups.push(() => remote.dispose());
            await vm.init();
            return { vm, thread: vm.active! };
        },
    };
}

function summarize(thread: ThreadViewModel): string[] {
    return thread.turns.map(turn => (turn.role === 'user' ? '' : 'A:') + getTurnText(turn));
}

function makeGate(): { promise: Promise<void>; open(): void } {
    let open!: () => void;
    const promise = new Promise<void>(resolve => {
        open = resolve;
    });
    return { promise, open };
}

class ReviewTurnRunner extends TurnRunner {
    startSubagent(parentId: string, agentId: string): void {
        this.recordSubagentEvent(parentId, { kind: 'agent_start', agentId, parentToolCallId: 'tool' }, undefined);
    }
}

/** Holds the next window after it has been read, so a test can change the conversation meanwhile. */
function holdNextWindow(engine: LocalEngine) {
    const gate = makeGate();
    const captured = makeGate();
    const load = engine.loadWindow.bind(engine);
    vi.spyOn(engine, 'loadWindow').mockImplementationOnce(async (...args) => {
        const win = await load(...args);
        captured.open();
        await gate.promise;
        return win;
    });
    return { captured: captured.promise, release: gate.open };
}

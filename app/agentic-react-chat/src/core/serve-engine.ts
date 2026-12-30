import { makeChannel, serveRpc, type RpcMethods } from '../rpc.js';
import type { MessageSocket } from '../socket.js';
import type { AgentHarness, ChatTurn, ThreadMeta } from '../types.js';
import { getTurnChange, type EngineMethods, type HarnessInfo, type ServedEvent } from './engine-protocol.js';
import type { LocalEngine } from './LocalEngine.js';

/** Names the channel (`makeChannel`) that `RemoteEngine` and `serveEngine` use. */
export const ENGINE_CHANNEL = 'engine';
/** Names the channel of `RemoteEngine.terminals`, for a `makeTerminalHost`. */
export const TERMINAL_CHANNEL = 'terminals';
/** How long changes to a turn may wait, so that a fast model doesn't cause a message per token. */
const TURN_DELAY_MS = 50;

/** Options for `serveEngine`. */
export interface ServeEngineOptions {
    /** Other methods to serve, for which `RemoteEngine.call` is meant. */
    methods?: RpcMethods;
    /** Whether the client may call `method`. */
    isAllowed?(method: string): boolean;
}

/** Lets a `RemoteEngine` at the other end of `socket` use `engine`, until the socket closes. The
 *  agents work on without it. */
export function serveEngine(engine: LocalEngine, socket: MessageSocket, options: ServeEngineOptions = {}): void {
    /** The turns in progress as the client has them. */
    const sent = new Map<string, ChatTurn>();
    /** Changed turns to send, by id. */
    const changed = new Map<string, { threadId: string; turn: ChatTurn; isOld?: boolean }>();
    /** The conversations that the client loaded, so that it needs their turns. */
    const loaded = new Set<string>();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let unsubscribe = () => {};
    let isClosed = false;
    /** Whether the client itself changes a setting, so that it needn't hear of it. */
    let isSetting = false;
    const { store } = engine.catalog;

    const methods: EngineMethods = {
        async init() {
            await engine.loadThreads();
            unsubscribe();
            if (!isClosed) {
                unsubscribe = subscribe();
            }
            const threads = await store.listThreads({ includeArchived: true });
            return {
                settings: engine.settings.values,
                autoTitleEnabled: engine.autoTitleEnabled,
                harnesses: engine.models.harnesses.map(getHarnessInfo),
                threads: threads.map(meta => engine.catalog.getMeta(meta.id) ?? meta),
                activities: engine.getActivities(),
            };
        },
        async loadWindow(id, windowOptions) {
            loaded.add(id);
            const win = await engine.loadWindow(id, windowOptions);
            sendTurns();
            return win;
        },
        loadAllTurns: id => store.loadAllTurns(id),
        searchThreads: (query, searchOptions) => store.searchThreads(query, searchOptions),
        loadAnnotations: id => store.loadAnnotations(id),
        saveAnnotations: (id, annotations) => engine.saveAnnotations(id, annotations, socket),
        addThread: meta => engine.catalog.add(meta),
        async patchThread(id, changes) {
            const fields = Object.entries(changes).map(([key, value]) => [key, value ?? undefined]);
            await engine.catalog.update(id, Object.fromEntries(fields) as Partial<ThreadMeta>);
        },
        deleteThread: id => engine.deleteThread(id),
        setShown: id => engine.setShown(socket, id),
        setSetting(key, value) {
            isSetting = true;
            engine.settings.set(key, value);
            isSetting = false;
        },
        async listModels(harnessId) {
            await engine.models.load();
            return engine.models.models.filter(model => model.harnessId === harnessId);
        },
        async getBilling(harnessId, fresh) {
            return engine.models.findHarness(harnessId).getBilling?.(fresh);
        },
        send(id, ...args) {
            // It loaded a new conversation from its own memory
            loaded.add(id);
            return waitForStart(id, engine.send(id, ...args));
        },
        resume: (id, settings) => waitForStart(id, engine.resume(id, settings)),
        retry: (id, ...args) => waitForStart(id, engine.retry(id, ...args)),
        rewind: (id, turnId) => engine.rewind(id, turnId),
        stop: id => engine.stop(id),
        stopAgent: (id, agentId) => engine.stopAgent(id, agentId),
        answerQuestion: (id, ...args) => engine.answerQuestion(id, ...args),
        setFollowupSoon: (id, ...args) => engine.setFollowupSoon(id, ...args),
        interruptWithFollowup: (id, followupId) => engine.interruptWithFollowup(id, followupId),
        removeFollowup: (id, followupId) => engine.removeFollowup(id, followupId),
    };
    const all: RpcMethods = { ...options.methods, ...methods };
    const server = serveRpc(makeChannel(socket, ENGINE_CHANNEL), name => {
        if (options.isAllowed?.(name) === false) {
            throw new Error('Pair this device with the backend first.');
        }
        return Object.hasOwn(all, name) ? all[name] : undefined;
    });
    socket.addEventListener('close', () => {
        isClosed = true;
        unsubscribe();
        clearTimeout(timer);
        engine.setShown(socket, undefined);
    });

    function subscribe(): () => void {
        return engine.subscribe(event => {
            if (event.kind === 'turn') {
                if (loaded.has(event.threadId)) {
                    // A copy, as a run changes its turn in place
                    changed.set(event.turn.id, { ...event, turn: { ...event.turn } });
                    timer ??= setTimeout(sendTurns, TURN_DELAY_MS);
                }
            } else if (event.kind === 'harnesses') {
                send({ ...event, harnesses: engine.models.harnesses.map(getHarnessInfo) });
            } else if (event.kind === 'annotations') {
                if (event.source !== socket) {
                    send({ ...event, source: undefined });
                }
            } else if (event.kind !== 'reconnected' && !(event.kind === 'setting' && isSetting)) {
                // In order, e.g. as a turn may be removed after it changed
                sendTurns();
                send(event);
            }
        });
    }

    function sendTurns(): void {
        clearTimeout(timer);
        timer = undefined;
        for (const { threadId, turn, isOld } of changed.values()) {
            const old = sent.get(turn.id);
            send(old ? { kind: 'turnChange', threadId, turnId: turn.id, change: getTurnChange(old, turn), isOld }
                : { kind: 'turn', threadId, turn, isOld });
            // Both sides forget a turn once it ends, as few change after that
            if (turn.completedAt === undefined && turn.role === 'assistant') {
                sent.set(turn.id, turn);
            } else {
                sent.delete(turn.id);
            }
        }
        changed.clear();
    }

    function send(event: ServedEvent): void {
        server.send(event);
    }

    /** Waits until the work `running` on conversation `id` adds a turn or ends, passing on errors
     *  until then; later ones are on the turn. */
    async function waitForStart(id: string, running: Promise<void>): Promise<void> {
        let stop = () => {};
        const started = new Promise<void>(resolve => {
            stop = engine.subscribe(event => {
                if (event.kind === 'turn' && event.threadId === id) {
                    resolve();
                }
            });
        });
        try {
            await Promise.race([running, started]);
        } finally {
            stop();
            running.catch(() => undefined);
        }
    }
}

function getHarnessInfo(harness: AgentHarness): HarnessInfo {
    const { id, name, icon, signInCommand } = harness;
    return { id, name, icon, signInCommand, capabilities: harness.getCapabilities?.() };
}

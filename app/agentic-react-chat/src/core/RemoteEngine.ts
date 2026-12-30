import { makeReactiveState } from '../reactivity.js';
import { ConnectionLostError, makeChannel, makeRpcClient, type RpcClient } from '../rpc.js';
import { openWebSocket, type MessageSocket } from '../socket.js';
import { SettingsStore } from '../store/settings-store.js';
import { sortAndFilterThreads } from '../store/thread-data.js';
import { makeRemoteWorkspaceTools, type RemoteWorkspaceTransport } from '../plugins/remote-workspace.js';
import { makeRpcWorkspace } from '../plugins/rpc-workspace.js';
import { makeRemoteTerminals } from '../terminals/remote-terminals.js';
import type { TerminalBackend } from '../terminals/terminal-types.js';
import type {
    AgentHarness, ChatTurn, QueuedFollowup, RunSettings, ThreadMeta, ThreadStore, ThreadWindow, WorkspaceTools,
} from '../types.js';
import type { ArcEngine, EngineEvent, FollowupMode, ThreadActivity, UserMessage } from './ArcEngine.js';
import { getMachineChannel, type BackendMethods, type PairingResult } from './backend-protocol.js';
import {
    applyTurnChange, type EngineMethods, type EngineSnapshot, type HarnessInfo, type ServedEvent,
} from './engine-protocol.js';
import { ModelCatalog } from './ModelCatalog.js';
import { ENGINE_CHANNEL, TERMINAL_CHANNEL } from './serve-engine.js';
import { ThreadCatalog, type ThreadMetaChange } from './ThreadCatalog.js';

const MAX_RETRY_DELAY_MS = 30_000;

/** Options for `connectEngine`. */
export interface RemoteEngineOptions {
    /** WebSocket URL of the backend. */
    url?: string;
    /** Opens a socket to the backend, resolving once it's open (default: a `WebSocket` to `url`).
     *  Called again when it closes. */
    connect?(): Promise<MessageSocket>;
    /** Signs this device in; `pairDevice` gets it. The backend may trust e.g. its own page without. */
    token?: string;
}

/** Connects to an engine that a backend serves (`serveEngine`). */
export async function connectEngine(options: RemoteEngineOptions): Promise<RemoteEngine> {
    const connection = await openConnection(options);
    return new RemoteEngine(options, connection);
}

/** Pairs this device, called `name`, with a backend that shows `code`, and returns the token for
 *  `connectEngine`. */
export async function pairDevice(
    { url = '', connect }: Pick<RemoteEngineOptions, 'url' | 'connect'>, code: string, name: string,
): Promise<string> {
    const socket = await (connect?.() ?? openWebSocket(url, 'backend'));
    try {
        const { call } = makeRpcClient(makeChannel(socket, ENGINE_CHANNEL), () => {});
        return (await call<PairingResult>('pair', [code, name])).token;
    } finally {
        socket.close();
    }
}

/** An open connection to a backend. */
interface Connection {
    socket: MessageSocket;
    client: RpcClient;
    snapshot: EngineSnapshot;
    /** Receives the events from now on, including those that arrived meanwhile. */
    listen(listener: (event: ServedEvent) => void): void;
}

/** The `ArcEngine` that has a backend keep the conversations and run their agents, so that they
 *  work on when the page is closed, and other pages can follow them. It mirrors the metadata of all
 *  conversations, and reconnects when the connection is lost. */
export class RemoteEngine implements ArcEngine {
    readonly settings: SettingsStore;
    readonly models: ModelCatalog;
    readonly catalog: RemoteCatalog;
    /** Opens shells on the backend's machine. */
    readonly terminals: TerminalBackend;
    /** Uses the files of the backend's machine, for a `makeRemoteWorkspacePlugin`. */
    readonly workspace: RemoteWorkspaceTransport = makeRpcWorkspace((...args) => this.call(...args));
    protected readonly state = makeReactiveState({
        isConnected: true,
        activities: {} as Readonly<Record<string, ThreadActivity>>,
        autoTitleEnabled: false,
    });
    private readonly listeners = new Set<(event: EngineEvent) => void>();
    /** Turns in progress, to which changes apply. */
    private readonly turns = new Map<string, ChatTurn>();
    private connection!: Connection;
    private harnesses: readonly HarnessInfo[];
    private reconnecting: Promise<void> | undefined;
    private isDisposed = false;

    /** Use `connectEngine`. */
    constructor(private readonly options: RemoteEngineOptions, connection: Connection) {
        const { snapshot } = connection;
        this.settings = new SettingsStore({
            load: () => snapshot.settings,
            save: (values, key) => this.callEngine('setSetting', key, values[key]),
        });
        this.harnesses = snapshot.harnesses;
        this.models = new ModelCatalog(snapshot.harnesses.map(info => this.makeHarness(info)), this.settings);
        this.catalog = new RemoteCatalog(this.makeStore(), this.settings,
            makeRemoteWorkspaceTools({ transport: this.workspace }),
            (id, changes) => this.callEngine('patchThread', id, changes));
        this.terminals = makeRemoteTerminals({
            connect: async () => {
                await this.reconnecting;
                return makeChannel(this.connection.socket, TERMINAL_CHANNEL);
            },
        });
        this.use(connection);
    }

    /** Whether the backend can be reached now. */
    get isConnected(): boolean {
        return this.state.isConnected;
    }

    get autoTitleEnabled(): boolean {
        return this.settings.get('autoTitle', this.state.autoTitleEnabled);
    }

    async init(): Promise<void> {
        await this.models.load();
    }

    /** Disconnects. The backend's agents work on. */
    async dispose(): Promise<void> {
        this.isDisposed = true;
        await this.catalog.settleWrites();
        this.connection.socket.close();
    }

    subscribe(listener: (event: EngineEvent) => void): () => void {
        this.listeners.add(listener);
        return () => this.listeners.delete(listener);
    }

    /** Manages the backend's devices and machines. */
    callBackend<K extends keyof BackendMethods>(
        method: K, ...args: Parameters<BackendMethods[K]>
    ): Promise<Awaited<ReturnType<BackendMethods[K]>>> {
        return this.call(method, args);
    }

    /** Calls a method that the backend serves besides the engine's. */
    async call<T = void>(method: string, args?: readonly unknown[], signal?: AbortSignal): Promise<T> {
        await this.reconnecting;
        return this.connection.client.call<T>(method, args, signal);
    }

    /** Connects to the backend of another machine, by its name in `listMachines`, through this one. */
    async connectMachine(name: string): Promise<RemoteEngine> {
        return connectEngine({
            connect: async () => {
                await this.reconnecting;
                return makeChannel(this.connection.socket, getMachineChannel(name));
            },
        });
    }

    getActivity(threadId: string): ThreadActivity | undefined {
        return this.state.activities[threadId];
    }

    loadWindow(threadId: string, options: { limit: number; beforeIndex?: number }): Promise<ThreadWindow> {
        return this.catalog.store.loadWindow(threadId, options);
    }

    setShown(_viewer: object, threadId: string | undefined): void {
        // The backend sees each connection as a viewer
        this.tell('setShown', threadId);
    }

    async send(threadId: string, message: UserMessage, settings: RunSettings, mode: FollowupMode): Promise<void> {
        await this.catalog.storeNow(threadId);
        await this.callEngine('send', threadId, message, settings, mode);
    }

    resume(threadId: string, settings: RunSettings): Promise<void> {
        return this.callEngine('resume', threadId, settings);
    }

    retry(threadId: string, turnId: string, settings: RunSettings): Promise<void> {
        return this.callEngine('retry', threadId, turnId, settings);
    }

    rewind(threadId: string, turnId: string): Promise<ChatTurn | undefined> {
        return this.callEngine('rewind', threadId, turnId);
    }

    stop(threadId: string): void {
        this.tell('stop', threadId);
    }

    stopAgent(threadId: string, agentId: string): void {
        this.tell('stopAgent', threadId, agentId);
    }

    answerQuestion(threadId: string, questionId: string, answer: string, selectedOptions?: string[]): Promise<void> {
        return this.callEngine('answerQuestion', threadId, questionId, answer, selectedOptions);
    }

    setFollowupSoon(threadId: string, followupId: string, soon: boolean): void {
        this.tell('setFollowupSoon', threadId, followupId, soon);
    }

    interruptWithFollowup(threadId: string, followupId: string): void {
        this.tell('interruptWithFollowup', threadId, followupId);
    }

    removeFollowup(threadId: string, followupId: string): Promise<QueuedFollowup | undefined> {
        return this.callEngine('removeFollowup', threadId, followupId);
    }

    async deleteThread(threadId: string): Promise<void> {
        if (!this.getActivity(threadId)?.isBusy) {
            await this.catalog.delete(threadId);
        }
    }

    private callEngine<K extends keyof EngineMethods>(
        method: K, ...args: Parameters<EngineMethods[K]>
    ): Promise<Awaited<ReturnType<EngineMethods[K]>>> {
        return this.call(method, args);
    }

    /** Calls a method whose failure needs no answer, as it means that the connection was lost. */
    private tell<K extends keyof EngineMethods>(method: K, ...args: Parameters<EngineMethods[K]>): void {
        void this.callEngine(method, ...args).catch(() => undefined);
    }

    /** Takes over the state of a new connection, and follows it until it closes. */
    private use(connection: Connection): void {
        const { snapshot, socket } = connection;
        const isNewHarnesses = JSON.stringify(snapshot.harnesses) !== JSON.stringify(this.harnesses);
        this.connection = connection;
        this.turns.clear();
        const deleted = this.catalog.receiveAll(snapshot.threads);
        this.state.activities = snapshot.activities;
        this.state.autoTitleEnabled = snapshot.autoTitleEnabled;
        this.state.isConnected = true;
        for (const [key, value] of Object.entries(snapshot.settings)) {
            this.settings.receive(key, value);
        }
        if (isNewHarnesses) {
            this.setHarnesses(snapshot.harnesses);
        }
        connection.listen(event => this.receive(event));
        for (const threadId of deleted) {
            if (!this.catalog.getMeta(threadId)) {
                this.emit({ kind: 'threadDeleted', threadId });
            }
        }
        socket.addEventListener('close', () => {
            if (this.connection !== connection || !this.state.isConnected) {
                return;
            }
            this.state.isConnected = false;
            if (!this.isDisposed) {
                this.reconnecting = this.reconnect();
                this.reconnecting.catch(() => undefined);
            }
        });
    }

    private async reconnect(): Promise<void> {
        for (let delay = 500; !this.isDisposed; delay = Math.min(delay * 2, MAX_RETRY_DELAY_MS)) {
            try {
                const connection = await openConnection(this.options);
                if (this.isDisposed) {
                    connection.socket.close();
                    break;
                }
                this.use(connection);
                this.reconnecting = undefined;
                this.emit({ kind: 'reconnected' });
                return;
            } catch {
                await new Promise(resolve => setTimeout(resolve, delay));
            }
        }
        throw new ConnectionLostError();
    }

    private receive(event: ServedEvent): void {
        if (event.kind === 'turn' || event.kind === 'turnChange') {
            const old = event.kind === 'turn' ? undefined : this.turns.get(event.turnId);
            const turn = event.kind === 'turn' ? event.turn : old && applyTurnChange(old, event.change);
            if (turn) {
                if (turn.completedAt === undefined && turn.role === 'assistant') {
                    this.turns.set(turn.id, turn);
                } else {
                    this.turns.delete(turn.id);
                }
                this.emit({ kind: 'turn', threadId: event.threadId, turn, isOld: event.isOld });
            }
        } else if (event.kind === 'harnesses') {
            this.setHarnesses(event.harnesses);
            this.emit({ kind: 'harnesses' });
        } else {
            if (event.kind === 'setting') {
                this.settings.receive(event.key, event.value);
            } else if (event.kind === 'thread') {
                this.catalog.receive(event.meta);
            } else if (event.kind === 'threadDeleted') {
                this.catalog.receiveDeletion(event.threadId);
            } else if (event.kind === 'activity') {
                const { [event.threadId]: _old, ...others } = this.state.activities;
                this.state.activities = event.activity ? { ...others, [event.threadId]: event.activity } : others;
            }
            this.emit(event);
        }
    }

    private emit(event: EngineEvent): void {
        for (const listener of this.listeners) {
            listener(event);
        }
    }

    private setHarnesses(harnesses: readonly HarnessInfo[]): void {
        this.harnesses = harnesses;
        void this.models.setHarnesses(harnesses.map(info => this.makeHarness(info)));
    }

    private makeHarness({ capabilities, ...info }: HarnessInfo): AgentHarness {
        return {
            ...info,
            getCapabilities: () => capabilities ?? {},
            listModels: () => this.callEngine('listModels', info.id),
            getBilling: async fresh => await this.callEngine('getBilling', info.id, fresh) ?? { kind: 'unknown' },
            openSession() {
                throw new Error('This harness runs in the backend.');
            },
        };
    }

    /** The store of the backend, for the parts that aren't mirrored. */
    private makeStore(): ThreadStore {
        const getMetas = () => this.catalog.allMetas;
        return {
            listThreads: async options => sortAndFilterThreads(getMetas(), options?.includeArchived),
            getThreadMeta: async id => getMetas().find(meta => meta.id === id),
            saveThreadMeta: meta => this.callEngine('addThread', meta),
            deleteThread: id => this.callEngine('deleteThread', id),
            loadWindow: (id, options) => this.callEngine('loadWindow', id, options),
            loadAllTurns: id => this.callEngine('loadAllTurns', id),
            saveTurns: () => Promise.reject(new Error('Only the backend saves turns.')),
            truncateFrom: (id, turnId) => this.callEngine('rewind', id, turnId),
            searchThreads: (query, options) => this.callEngine('searchThreads', query, options),
            loadAnnotations: id => this.callEngine('loadAnnotations', id),
            saveAnnotations: (id, annotations) => this.callEngine('saveAnnotations', id, annotations),
        };
    }
}

/** The metadata of a backend's conversations, which tells of each change. */
class RemoteCatalog extends ThreadCatalog {
    /** Changes made here that the backend hasn't confirmed yet, by conversation. */
    private readonly pending = new Map<string, Partial<ThreadMeta>[]>();
    /** The backend's metadata before this client's pending changes. */
    private readonly received = new Map<string, ThreadMeta>();

    constructor(
        store: ThreadStore,
        settings: SettingsStore,
        workspace: WorkspaceTools | undefined,
        private readonly sendPatch: (id: string, changes: Record<string, unknown>) => Promise<void>,
    ) {
        super(store, settings, workspace);
    }

    /** Lists the conversations again from memory, which is up to date. */
    override async refresh(): Promise<void> {
        this.relist();
    }

    override async patch(id: string, change: ThreadMetaChange): Promise<boolean> {
        if (this.isInMemory(id)) {
            return super.patch(id, change);
        }
        const meta = this.getMeta(id);
        const changes = meta && (typeof change === 'function' ? change(meta) : change);
        if (!meta || !changes) {
            return false;
        }
        const pending = [...this.pending.get(id) ?? [], changes];
        this.pending.set(id, pending);
        this.remember({ ...meta, ...changes });
        this.relist();
        try {
            // JSON leaves out undefined fields, so null tells to remove them
            const fields = Object.entries(changes).map(([key, value]) => [key, value ?? null]);
            await this.enqueueWrite(id, () => this.sendPatch(id, Object.fromEntries(fields)));
        } finally {
            const remaining = this.pending.get(id)?.filter(item => item !== changes) ?? [];
            if (remaining.length) {
                this.pending.set(id, remaining);
            } else {
                this.pending.delete(id);
            }
            const confirmed = this.received.get(id);
            if (confirmed) {
                this.receive(confirmed);
            }
        }
        return true;
    }

    override async delete(id: string): Promise<void> {
        if (this.isInMemory(id)) {
            await super.delete(id);
        } else {
            await this.settleWrites(id);
            await this.permanentStore.deleteThread(id);
        }
    }

    /** Takes over metadata from the backend, keeping changes that it hasn't seen yet. */
    receive(meta: ThreadMeta): void {
        this.received.set(meta.id, meta);
        this.remember(Object.assign({}, meta, ...this.pending.get(meta.id) ?? []) as ThreadMeta);
        this.relist();
    }

    /** Takes over all metadata, returning the ids of stored conversations that disappeared. */
    receiveAll(metas: readonly ThreadMeta[]): string[] {
        const deleted: string[] = [];
        this.received.clear();
        const known = new Set(metas.map(meta => meta.id));
        for (const { id } of this.allMetas) {
            if (!known.has(id) && !this.isInMemory(id)) {
                deleted.push(id);
                this.forget(id);
            }
        }
        for (const meta of metas) {
            this.received.set(meta.id, meta);
            this.remember(Object.assign({}, meta, ...this.pending.get(meta.id) ?? []) as ThreadMeta);
        }
        this.relist();
        return deleted;
    }

    receiveDeletion(id: string): void {
        for (const meta of this.getSubagents(id)) {
            this.received.delete(meta.id);
            this.forget(meta.id);
        }
        this.received.delete(id);
        this.forget(id);
        this.relist();
    }

    private relist(): void {
        const listed = this.allMetas.filter(meta => meta.parentId === undefined && !this.isInMemory(meta.id));
        this.setStored(sortAndFilterThreads(listed, this.showArchived));
    }
}

/** Opens a socket, makes a client for it and gets the engine's state. */
async function openConnection({ url = '', connect, token }: RemoteEngineOptions): Promise<Connection> {
    const socket = await (connect?.() ?? openWebSocket(url, 'backend'));
    let events: ServedEvent[] = [];
    let receive: (event: ServedEvent) => void = event => events.push(event);
    const client = makeRpcClient(makeChannel(socket, ENGINE_CHANNEL), event => receive(event as ServedEvent));
    try {
        if (token !== undefined) {
            await client.call('signIn', [token]);
        }
        const snapshot = await client.call<EngineSnapshot>('init');
        return {
            socket, client, snapshot,
            listen(listener) {
                receive = listener;
                for (const event of events) {
                    listener(event);
                }
                events = [];
            },
        };
    } catch (error) {
        socket.close();
        throw error;
    }
}

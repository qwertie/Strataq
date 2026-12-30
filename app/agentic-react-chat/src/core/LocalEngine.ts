import { makeApiHarness } from '../harnesses/api-harness.js';
import { makeReactiveState } from '../reactivity.js';
import { makeIndexedDBStore } from '../store/indexeddb-store.js';
import { makeMemoryStore } from '../store/memory-store.js';
import { makeLocalSettingsStorage, SettingsStore, type SettingsStorage } from '../store/settings-store.js';
import type {
    AgentHarness, ChatTurn, InferenceProvider, QueuedFollowup, RunSettings, SystemPromptConfig, ThreadAnnotations,
    ThreadStore, ThreadWindow, ToolPlugin, WorkspaceTools,
} from '../types.js';
import { ActiveConversation, COMPACT_COMMAND } from './ActiveConversation.js';
import type { ArcEngine, EngineEvent, FollowupMode, ThreadActivity, UserMessage } from './ArcEngine.js';
import { makeAutoTitleHooks } from './auto-title.js';
import { ModelCatalog } from './ModelCatalog.js';
import { ThreadCatalog } from './ThreadCatalog.js';
import { findContextTokens, getWithTurn } from './turn-recording.js';
import { isDefaultFollowupPoint, TurnRunner, type FollowupPointContext } from './TurnRunner.js';

const DEFAULT_FOLLOWUP_DELAY_MS = 10_000;
const PROMPT_TITLE_LENGTH = 50;

/** Configuration options for `LocalEngine`. */
export interface LocalEngineOptions {
    /** Run the agent turns; the user can switch between their models, even mid-conversation. The
     *  first is the default. Required unless `provider` is given. */
    harnesses?: readonly AgentHarness[];
    /** Shorthand for `harnesses: [makeApiHarness(provider)]`. */
    provider?: InferenceProvider;
    /** Where conversations are kept (default: IndexedDB if available, else memory). */
    store?: ThreadStore;
    /** Where settings are kept (default: `makeLocalSettingsStorage()`). */
    settingsStorage?: SettingsStorage;
    /** Give the agents tools. */
    plugins?: readonly ToolPlugin[];
    systemPrompt?: SystemPromptConfig;
    /** Sent with each request to the model, unless the message's `RunSettings` say otherwise. */
    temperature?: number;
    maxTokens?: number;
    /** Whether conversations are named by the model after their first prompt, unless the setting
     *  `autoTitle` says otherwise (default `true`); `'auto'` enables it only when
     *  `harness.getCapabilities().maxConcurrency > 1`. */
    autoTitle?: 'auto' | boolean;
    /** Age in ms a response must reach before a Send soon message may cut it short (default
     *  10000). */
    followupDelayMs?: number;
    /** Decides whether a Send soon message may cut the streaming response short after `ctx.event`
     *  (default `isDefaultFollowupPoint`). Messages always go after the tool results of a round. */
    isFollowupPoint?(ctx: FollowupPointContext): boolean;
    /** Called as conversations progress, after the built-in hooks (which generate titles). */
    hooks?: readonly ConversationHooks[];
    /** Makes the parts of the engine, e.g. to use subclasses of them. */
    make?: EngineFactories;
}

/** Makes the parts of a `LocalEngine` (see `LocalEngineOptions.make`). */
export interface EngineFactories {
    settings?(storage: SettingsStorage): SettingsStore;
    models?(harnesses: readonly AgentHarness[], settings: SettingsStore): ModelCatalog;
    catalog?(store: ThreadStore, settings: SettingsStore, workspace: WorkspaceTools | undefined): ThreadCatalog;
    turnRunner?(engine: LocalEngine): TurnRunner;
    conversation?(engine: LocalEngine, threadId: string): ActiveConversation;
}

/** Callbacks as conversations progress, e.g. to name them (`LocalEngineOptions.hooks`). */
export interface ConversationHooks {
    /** Called once user turns (`added`) were saved after the turns `earlier`. */
    onUserTurns?(
        engine: LocalEngine, threadId: string, added: readonly ChatTurn[], earlier: readonly ChatTurn[],
    ): void;
    /** Called once an assistant turn has ended and been saved. */
    onTurnEnd?(engine: LocalEngine, threadId: string, turn: ChatTurn): void;
}

/** The `ArcEngine` that keeps conversations and runs agents itself: in the page, in a terminal app,
 *  or in a backend that serves it to others. It has an `ActiveConversation` for each conversation
 *  whose agent is at work. */
export class LocalEngine implements ArcEngine {
    readonly settings: SettingsStore;
    readonly models: ModelCatalog;
    readonly catalog: ThreadCatalog;
    readonly runner: TurnRunner;
    readonly plugins: readonly ToolPlugin[];
    readonly systemPrompt: SystemPromptConfig | undefined;
    /** The workspace of the first plugin that has one. */
    readonly workspace: WorkspaceTools | undefined;
    readonly hooks: readonly ConversationHooks[];
    readonly temperature: number | undefined;
    readonly maxTokens: number | undefined;
    readonly followupDelayMs: number;
    readonly isFollowupPoint: (ctx: FollowupPointContext) => boolean;
    protected readonly state = makeReactiveState({
        conversations: {} as Readonly<Record<string, ActiveConversation>>,
    });
    private readonly listeners = new Set<(event: EngineEvent) => void>();
    private readonly shown = new Map<object, string>();
    /** What the `activity` events last said, by conversation. */
    private readonly activities = new Map<string, ThreadActivity>();
    private listing: Promise<void> | undefined;

    constructor(protected readonly options: LocalEngineOptions) {
        const make = options.make ?? {};
        const storage = options.settingsStorage ?? makeLocalSettingsStorage();
        this.settings = make.settings?.(storage) ?? new SettingsStore(storage);
        const harnesses = resolveHarnesses(options);
        this.models = make.models?.(harnesses, this.settings) ?? new ModelCatalog(harnesses, this.settings);
        this.plugins = [...options.plugins ?? []];
        this.workspace = this.plugins.find(plugin => plugin.workspace)?.workspace;
        const store = options.store ?? (typeof indexedDB !== 'undefined' ? makeIndexedDBStore() : makeMemoryStore());
        this.catalog = make.catalog?.(store, this.settings, this.workspace)
            ?? new ThreadCatalog(store, this.settings, this.workspace);
        this.settings.onChange = (key, value) => this.emit({ kind: 'setting', key, value });
        this.catalog.onChange = meta => this.emit({ kind: 'thread', threadId: meta.id, meta });
        this.systemPrompt = options.systemPrompt;
        this.temperature = options.temperature;
        this.maxTokens = options.maxTokens;
        this.hooks = [makeAutoTitleHooks(), ...options.hooks ?? []];
        this.followupDelayMs = options.followupDelayMs ?? DEFAULT_FOLLOWUP_DELAY_MS;
        this.isFollowupPoint = options.isFollowupPoint ?? isDefaultFollowupPoint;
        this.runner = make.turnRunner?.(this) ?? new TurnRunner(this);
    }

    async init(): Promise<void> {
        await Promise.all([this.loadThreads(), this.models.load()]);
    }

    /** Loads the settings and the list of conversations, once. */
    loadThreads(): Promise<void> {
        this.listing ??= (async () => {
            await this.settings.load();
            await this.catalog.refresh();
            void this.runner.stopLostSubagents(this.catalog.allMetas).catch(() => undefined);
        })();
        return this.listing;
    }

    async dispose(): Promise<void> {
        for (const conversation of Object.values(this.state.conversations)) {
            conversation.dispose();
        }
        await this.catalog.settleWrites();
        await this.runner.dispose();
        await Promise.all(this.models.harnesses.map(harness => harness.dispose?.()));
        for (const plugin of this.plugins) {
            await plugin.dispose?.();
        }
    }

    /** Whether conversations are named by the model after their first prompt. */
    get autoTitleEnabled(): boolean {
        const mode = this.options.autoTitle ?? true;
        const isConcurrent = (this.models.harnesses[0].getCapabilities?.().maxConcurrency ?? 1) > 1;
        return this.settings.get('autoTitle', mode === 'auto' ? isConcurrent : mode);
    }

    /** Replaces the harnesses, e.g. as their settings changed. Runs in progress go on, and so do the
     *  sessions of harnesses that stay. Dispose those that don't yourself. */
    async setHarnesses(harnesses: readonly AgentHarness[]): Promise<void> {
        const loading = this.models.setHarnesses(harnesses);
        this.emit({ kind: 'harnesses' });
        await loading;
    }

    // ---- Viewers ----

    subscribe(listener: (event: EngineEvent) => void): () => void {
        this.listeners.add(listener);
        return () => this.listeners.delete(listener);
    }

    /** Tells the viewers about `event`. */
    emit(event: EngineEvent): void {
        for (const listener of this.listeners) {
            listener(event);
        }
    }

    setShown(viewer: object, threadId: string | undefined): void {
        if (threadId === undefined) {
            this.shown.delete(viewer);
        } else {
            this.shown.set(viewer, threadId);
        }
    }

    /** Whether a viewer shows conversation `threadId`. */
    isShown(threadId: string): boolean {
        return [...this.shown.values()].includes(threadId);
    }

    async loadWindow(threadId: string, options: { limit: number; beforeIndex?: number }): Promise<ThreadWindow> {
        const win = await this.catalog.store.loadWindow(threadId, options);
        const live = this.findConversation(threadId)?.liveTurn ?? this.runner.findSubagentTurn(threadId);
        const isLatest = options.beforeIndex === undefined;
        // The turn in progress is newer than what is stored of it
        return live && (isLatest || win.turns.some(turn => turn.id === live.id))
            ? {
                ...win,
                turns: getWithTurn(win.turns, live),
                totalTurns: win.totalTurns + (win.turns.some(turn => turn.id === live.id) ? 0 : 1),
            }
            : win;
    }

    // ---- Agents' work ----

    /** Gets the agent's work in conversation `threadId`, starting it if needed. */
    getConversation(threadId: string): ActiveConversation {
        let conversation = this.state.conversations[threadId];
        if (!conversation) {
            conversation = this.options.make?.conversation?.(this, threadId) ?? new ActiveConversation(this, threadId);
            this.state.conversations = { ...this.state.conversations, [threadId]: conversation };
        }
        return conversation;
    }

    /** Gets the agent's work in conversation `threadId`, if any is going on. */
    findConversation(threadId: string): ActiveConversation | undefined {
        return this.state.conversations[threadId];
    }

    /** Forgets the `ActiveConversation` of `threadId` once it is idle. */
    releaseConversationIfIdle(threadId: string): void {
        if (this.state.conversations[threadId]?.isIdle) {
            this.forget(threadId);
        }
    }

    getActivity(threadId: string): ThreadActivity | undefined {
        return this.findConversation(threadId);
    }

    /** Gets what all agents at work are doing, by conversation. */
    getActivities(): Readonly<Record<string, ThreadActivity>> {
        return Object.fromEntries(this.activities);
    }

    /** Emits an event if what the agent of `threadId` is doing changed. */
    reportActivity(threadId: string): void {
        const { isBusy = false, isToolRunning = false, hasPendingQuestion = false } = this.getActivity(threadId) ?? {};
        const activity = isBusy || hasPendingQuestion ? { isBusy, isToolRunning, hasPendingQuestion } : undefined;
        if (JSON.stringify(activity) !== JSON.stringify(this.activities.get(threadId))) {
            if (activity) {
                this.activities.set(threadId, activity);
            } else {
                this.activities.delete(threadId);
            }
            this.emit({ kind: 'activity', threadId, activity });
        }
    }

    /** Saves annotations that the viewer `source` changed, and tells the others. */
    async saveAnnotations(threadId: string, annotations: ThreadAnnotations, source: object): Promise<void> {
        await this.catalog.store.saveAnnotations(threadId, annotations);
        this.emit({ kind: 'annotations', threadId, annotations, source });
    }

    async send(threadId: string, message: UserMessage, settings: RunSettings, mode: FollowupMode): Promise<void> {
        const conversation = this.getConversation(threadId);
        if (conversation.isBusy) {
            conversation.queueFollowup(message.text, message.pictures, settings, mode);
            return;
        }
        const meta = this.catalog.getMeta(threadId);
        const title = makePromptTitle(message.text);
        if (meta && meta.turnCount === 0 && !meta.titleManual && title && title !== COMPACT_COMMAND) {
            void this.catalog.patch(threadId, { title }).catch(() => undefined);
        }
        await conversation.run([message], settings);
    }

    async resume(threadId: string, settings: RunSettings): Promise<void> {
        const conversation = this.getConversation(threadId);
        if (conversation.isBusy) {
            return;
        }
        await (conversation.followups.length > 0 ? conversation.deliverFollowups() : conversation.run([], settings));
    }

    async retry(threadId: string, turnId: string, settings: RunSettings): Promise<void> {
        const conversation = this.getConversation(threadId);
        if (conversation.isBusy) {
            return;
        }
        await conversation.run([], settings, {
            prepare: async () => {
                const { store } = this.catalog;
                const { turns: [last] } = await store.loadWindow(threadId, { limit: 1 });
                if (last?.id === turnId && last.parts.length === 0) {
                    await store.truncateFrom(threadId, turnId);
                    this.emit({ kind: 'turnsRemoved', threadId, turnId });
                }
            },
        });
    }

    async rewind(threadId: string, turnId: string): Promise<ChatTurn | undefined> {
        if (this.getActivity(threadId)?.isBusy) {
            return undefined;
        }
        const { store } = this.catalog;
        const turns = await store.loadAllTurns(threadId);
        const index = turns.findIndex(turn => turn.id === turnId);
        const removed = index < 0 ? undefined : await store.truncateFrom(threadId, turnId);
        if (removed) {
            this.findConversation(threadId)?.cancelQuestionsForTurns(new Set(turns.slice(index).map(turn => turn.id)));
            this.emit({ kind: 'turnsRemoved', threadId, turnId });
            const contextTokens = findContextTokens(turns.slice(0, index));
            await this.catalog.update(threadId, { contextTokens, turnCount: index });
        }
        return removed;
    }

    stop(threadId: string): void {
        this.findConversation(threadId)?.stop();
    }

    stopAgent(threadId: string, agentId: string): void {
        this.runner.stopAgent(threadId, agentId);
    }

    async answerQuestion(
        threadId: string, questionId: string, answer: string, selectedOptions?: string[],
    ): Promise<void> {
        await this.findConversation(threadId)?.answerQuestion(questionId, answer, selectedOptions);
    }

    setFollowupSoon(threadId: string, followupId: string, soon: boolean): void {
        this.getConversation(threadId).setFollowupSoon(followupId, soon);
        this.releaseConversationIfIdle(threadId);
    }

    interruptWithFollowup(threadId: string, followupId: string): void {
        this.getConversation(threadId).interruptWithFollowup(followupId);
        this.releaseConversationIfIdle(threadId);
    }

    async removeFollowup(threadId: string, followupId: string): Promise<QueuedFollowup | undefined> {
        const followup = this.getConversation(threadId).removeFollowup(followupId);
        this.releaseConversationIfIdle(threadId);
        return followup;
    }

    async deleteThread(threadId: string): Promise<void> {
        const conversation = this.findConversation(threadId);
        if (conversation?.isBusy) {
            return;
        }
        conversation?.dispose();
        this.forget(threadId);
        const subagents = this.catalog.getSubagents(threadId);
        for (const subagent of subagents) {
            this.forget(subagent.id);
        }
        this.runner.closeSessions(threadId);
        const deleting = this.catalog.delete(threadId);
        for (const id of [threadId, ...subagents.map(meta => meta.id)]) {
            this.emit({ kind: 'threadDeleted', threadId: id });
        }
        await deleting;
    }

    private forget(threadId: string): void {
        const { [threadId]: _released, ...rest } = this.state.conversations;
        this.state.conversations = rest;
        this.reportActivity(threadId);
    }
}

function resolveHarnesses(options: LocalEngineOptions): readonly AgentHarness[] {
    const harnesses = options.provider
        ? [makeApiHarness(options.provider), ...options.harnesses ?? []]
        : options.harnesses ?? [];
    if (harnesses.length === 0) {
        throw new Error('An ArcEngine requires harnesses or a provider.');
    }
    return harnesses;
}

/** Makes a conversation title from the first line of `prompt`, cut at a word near 50
 *  characters. */
function makePromptTitle(prompt: string): string | undefined {
    const firstLine = prompt.trim().split(/\r?\n/, 1)[0].replace(/\s+/g, ' ');
    if (firstLine.length <= PROMPT_TITLE_LENGTH) {
        return firstLine || undefined;
    }
    const cut = firstLine.slice(0, PROMPT_TITLE_LENGTH);
    const lastSpace = cut.lastIndexOf(' ');
    return `${lastSpace > PROMPT_TITLE_LENGTH / 2 ? cut.slice(0, lastSpace) : cut}…`;
}

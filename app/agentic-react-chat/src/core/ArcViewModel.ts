import { makeApiHarness } from '../harnesses/api-harness.js';
import { t } from '../i18n.js';
import { makeReactiveState } from '../reactivity.js';
import { makeIndexedDBStore } from '../store/indexeddb-store.js';
import { makeMemoryStore } from '../store/memory-store.js';
import { makeLocalSettingsStorage, SettingsStore, type SettingsStorage } from '../store/settings-store.js';
import type { TerminalBackend } from '../terminals/terminal-types.js';
import type {
    AgentHarness, ChatTurn, InferenceProvider, SystemPromptConfig, ThreadMeta, ThreadStatus, ThreadStore, ToolPlugin,
    WorkspaceAdapter,
} from '../types.js';
import { ActiveConversation, type FollowupMode } from './ActiveConversation.js';
import { makeAutoTitleHooks } from './auto-title.js';
import { ConversationCatalog } from './ConversationCatalog.js';
import { ModelCatalog } from './ModelCatalog.js';
import { makeSubagentPane } from './panes.js';
import { DEFAULT_THREAD_TYPE, ThreadViewModel } from './ThreadViewModel.js';
import { makeId } from './turn-recording.js';
import { isDefaultFollowupPoint, TurnRunner, type FollowupPointContext } from './TurnRunner.js';

const DEFAULT_WINDOW_SIZE = 20;
const DEFAULT_FOLLOWUP_DELAY_MS = 10_000;

/** Configuration options for `ArcViewModel`. */
export interface ArcViewModelOptions {
    /** Run the agent turns; the user can switch between their models, even mid-conversation. The
     *  first is the default. Required unless `provider` is given. */
    harnesses?: readonly AgentHarness[];
    /** Shorthand for `harnesses: [makeApiHarness(provider)]`. */
    provider?: InferenceProvider;
    /** Where conversations are kept (default: IndexedDB if available, else memory). */
    store?: ThreadStore;
    /** Where settings are kept (default: `makeLocalSettingsStorage()`). */
    settingsStorage?: SettingsStorage;
    plugins?: readonly ToolPlugin[];
    systemPrompt?: SystemPromptConfig;
    /** Default of `autoTitleEnabled` (default `true`); `'auto'` enables it only when
     *  `harness.getCapabilities().maxConcurrency > 1`. */
    autoTitle?: 'auto' | boolean;
    /** Default of `groupByFolder`. */
    groupByFolder?: boolean;
    /** Number of turns loaded at a time. */
    windowSize?: number;
    /** Working folder of the first conversation. */
    initialWorkingFolder?: string;
    temperature?: number;
    maxTokens?: number;
    /** Default of `followupMode` (default `'queue'`). */
    followupMode?: FollowupMode;
    /** Age in ms a response must reach before a Send soon message may cut it short (default
     *  10000). */
    followupDelayMs?: number;
    /** Decides whether a Send soon message may cut the streaming response short after `ctx.event`
     *  (default `isDefaultFollowupPoint`). Messages always go after the tool results of a round. */
    isFollowupPoint?(ctx: FollowupPointContext): boolean;
    /** Opens shells for the user, in panes such as the bottom tray. */
    terminals?: TerminalBackend;
    /** Called as conversations progress, after the built-in hooks (which generate titles). */
    hooks?: readonly ConversationHooks[];
    /** Makes the parts of the view model, e.g. to use subclasses of them. */
    make?: ArcFactories;
}

/** Makes the parts of an `ArcViewModel` (see `ArcViewModelOptions.make`). */
export interface ArcFactories {
    settings?(storage: SettingsStorage): SettingsStore;
    models?(harnesses: readonly AgentHarness[], settings: SettingsStore): ModelCatalog;
    catalog?(store: ThreadStore, settings: SettingsStore, workspace: WorkspaceAdapter | undefined): ConversationCatalog;
    turnRunner?(vm: ArcViewModel): TurnRunner;
    thread?(vm: ArcViewModel, threadId: string): ThreadViewModel;
    conversation?(vm: ArcViewModel, threadId: string): ActiveConversation;
}

/** Callbacks as conversations progress, e.g. to name them (`ArcViewModelOptions.hooks`). */
export interface ConversationHooks {
    /** Called once user turns (`added`) were saved after the turns `earlier`. */
    onUserTurns?(vm: ArcViewModel, threadId: string, added: readonly ChatTurn[], earlier: readonly ChatTurn[]): void;
    /** Called once an assistant turn has ended and been saved. */
    onTurnEnd?(vm: ArcViewModel, threadId: string, turn: ChatTurn): void;
}

/** Options for `ArcViewModel.newThread`. */
export interface NewThreadOptions {
    /** `ThreadMeta.type` (default `'chat'`). */
    type?: string;
    title?: string;
    /** Default: that of the selected conversation. */
    workingFolder?: string;
}

/** The view model of a whole chat app: its parts (settings, models, the conversation catalog and
 *  the turn runner), a `ThreadViewModel` for each conversation used, an `ActiveConversation` for
 *  each one whose agent is at work, and which conversation is selected. */
export class ArcViewModel {
    readonly settings: SettingsStore;
    readonly models: ModelCatalog;
    readonly catalog: ConversationCatalog;
    readonly runner: TurnRunner;
    readonly plugins: readonly ToolPlugin[];
    readonly systemPrompt: SystemPromptConfig | undefined;
    /** The workspace of the first plugin that has one. */
    readonly workspace: WorkspaceAdapter | undefined;
    /** Opens shells for the user (`ArcViewModelOptions.terminals`). */
    readonly terminals: TerminalBackend | undefined;
    readonly hooks: readonly ConversationHooks[];
    readonly windowSize: number;
    readonly temperature: number | undefined;
    readonly maxTokens: number | undefined;
    readonly followupDelayMs: number;
    readonly isFollowupPoint: (ctx: FollowupPointContext) => boolean;
    protected readonly state = makeReactiveState({
        activeId: undefined as string | undefined,
        /** Conversations the user navigated away from, most recent last. */
        history: [] as readonly string[],
        threads: {} as Readonly<Record<string, ThreadViewModel>>,
        conversations: {} as Readonly<Record<string, ActiveConversation>>,
    });

    protected readonly options: ArcViewModelOptions;

    constructor(options: ArcViewModelOptions) {
        this.options = options;
        const make = options.make ?? {};
        const storage = options.settingsStorage ?? makeLocalSettingsStorage();
        this.settings = make.settings?.(storage) ?? new SettingsStore(storage);
        const harnesses = resolveHarnesses(options);
        this.models = make.models?.(harnesses, this.settings) ?? new ModelCatalog(harnesses, this.settings);
        this.plugins = [...options.plugins ?? []];
        this.workspace = this.plugins.find(plugin => plugin.workspace)?.workspace;
        const store = options.store ?? (typeof indexedDB !== 'undefined' ? makeIndexedDBStore() : makeMemoryStore());
        this.catalog = make.catalog?.(store, this.settings, this.workspace)
            ?? new ConversationCatalog(store, this.settings, this.workspace);
        this.systemPrompt = options.systemPrompt;
        this.terminals = options.terminals;
        this.hooks = [makeAutoTitleHooks(), ...options.hooks ?? []];
        this.windowSize = options.windowSize ?? DEFAULT_WINDOW_SIZE;
        this.temperature = options.temperature;
        this.maxTokens = options.maxTokens;
        this.followupDelayMs = options.followupDelayMs ?? DEFAULT_FOLLOWUP_DELAY_MS;
        this.isFollowupPoint = options.isFollowupPoint ?? isDefaultFollowupPoint;
        this.runner = make.turnRunner?.(this) ?? new TurnRunner(this);
    }

    /** Loads settings, models and conversations, and selects the conversation that was selected
     *  last time (else the latest, else a new one). */
    async init(): Promise<void> {
        await this.settings.load();
        const models = this.models.load();
        await this.catalog.refresh();
        void this.runner.recoverSubagentTurns(this.catalog.allMetas);
        await models;
        const last = this.settings.get('activeThread', '');
        const id = last && this.catalog.threads.some(meta => meta.id === last) ? last : this.catalog.threads[0]?.id;
        if (id !== undefined) {
            await this.activate(id);
        } else {
            await this.newThread();
        }
    }

    /** Ends the runs, waits for writes, and disposes the plugins. */
    async dispose(): Promise<void> {
        for (const conversation of Object.values(this.state.conversations)) {
            conversation.dispose();
        }
        await this.catalog.settleWrites();
        await this.runner.dispose();
        for (const plugin of this.plugins) {
            await plugin.dispose?.();
        }
    }

    // ---- Settings ----

    /** Whether conversations are named by the model after their first prompt. */
    get autoTitleEnabled(): boolean {
        const fallback = resolveInitialAutoTitle(this.options.autoTitle, this.models.harnesses[0]);
        return this.settings.get('autoTitle', fallback);
    }

    setAutoTitle(enabled: boolean): void {
        this.settings.set('autoTitle', enabled);
    }

    /** Whether `ThreadList` groups conversations under their working folders. */
    get groupByFolder(): boolean {
        return this.settings.get('groupByFolder', this.options.groupByFolder ?? false);
    }

    setGroupByFolder(enabled: boolean): void {
        this.settings.set('groupByFolder', enabled);
    }

    /** How a message sent while the agent works is delivered. */
    get followupMode(): FollowupMode {
        return parseFollowupMode(this.settings.get('followupMode', this.options.followupMode ?? 'queue'));
    }

    setFollowupMode(mode: FollowupMode): void {
        this.settings.set('followupMode', mode);
    }

    // ---- Conversations ----

    /** Id of the selected conversation. */
    get activeId(): string | undefined {
        return this.state.activeId;
    }

    /** The selected conversation. */
    get active(): ThreadViewModel | undefined {
        const id = this.state.activeId;
        return id === undefined ? undefined : this.state.threads[id];
    }

    /** Gets the view model of conversation `threadId`, making it on first use. Call it from
     *  actions, not while rendering (use `findThread` then). */
    getThread(threadId: string): ThreadViewModel {
        let thread = this.state.threads[threadId];
        if (!thread) {
            thread = this.options.make?.thread?.(this, threadId) ?? new ThreadViewModel(this, threadId);
            this.state.threads = { ...this.state.threads, [threadId]: thread };
        }
        return thread;
    }

    /** Gets the view model of conversation `threadId` if `getThread` made it. */
    findThread(threadId: string): ThreadViewModel | undefined {
        return this.state.threads[threadId];
    }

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
        const conversation = this.state.conversations[threadId];
        if (conversation?.isIdle) {
            const { [threadId]: _released, ...rest } = this.state.conversations;
            this.state.conversations = rest;
        }
    }

    /** What the conversation `id` is doing, or `undefined` if there's nothing to report. */
    getThreadStatus(id: string): ThreadStatus | undefined {
        const conversation = this.findConversation(id);
        if (conversation?.hasPendingQuestion) {
            return 'question';
        }
        if (conversation?.isBusy) {
            return conversation.isToolRunning ? 'waiting' : 'working';
        }
        const meta = this.catalog.getMeta(id);
        if (meta?.agent?.status === 'running') {
            return 'working';
        }
        return meta?.unread ? 'done' : undefined;
    }

    // ---- Navigation ----

    /** Selects conversation `id`, remembering the current one for `goBack`. */
    async select(id: string): Promise<void> {
        const previous = this.state.activeId;
        if (id !== previous) {
            if (previous !== undefined) {
                this.state.history = [...this.state.history, previous];
            }
            await this.activate(id);
        }
    }

    /** Creates and selects a new, empty conversation, with the model and folder of the selected
     *  one. */
    async newThread(options: NewThreadOptions = {}): Promise<ThreadViewModel> {
        const from = this.active;
        const meta: ThreadMeta = {
            ...this.makeMeta(makeId('thr'), options.title ?? t('New chat'), options.type),
            workingFolder: options.workingFolder ?? from?.workingFolder ?? this.options.initialWorkingFolder,
            harness: from?.harness.id,
            model: from?.model,
        };
        // Selected at once (the catalog knows it before it is saved), so later navigation wins
        const creating = this.catalog.create(meta);
        await Promise.all([this.select(meta.id), creating]);
        return this.getThread(meta.id);
    }

    /** Selects a conversation that is kept in memory and left out of the list, e.g. a settings
     *  page, starting it over in the current working folder. */
    async openUnlisted(meta: Pick<ThreadMeta, 'id' | 'title' | 'type'>): Promise<void> {
        const adding = this.catalog.addUnlisted(this.makeMeta(meta.id, meta.title, meta.type));
        await Promise.all([this.select(meta.id), adding]);
    }

    /** Whether `goBack` has a conversation to return to. */
    get canGoBack(): boolean {
        return this.state.history.some(id => id !== this.state.activeId);
    }

    /** Returns to the conversation the user was in before, skipping deleted ones. */
    async goBack(): Promise<void> {
        const history = [...this.state.history];
        let id = history.pop();
        while (id !== undefined && (id === this.state.activeId || !this.catalog.getMeta(id))) {
            id = history.pop();
        }
        this.state.history = history;
        if (id !== undefined) {
            await this.activate(id);
        }
    }

    /** Shows a subagent's conversation in a pane of its parent conversation, selecting the parent
     *  first. */
    async openSubagent(threadId: string): Promise<void> {
        const meta = this.catalog.getMeta(threadId);
        if (meta?.parentId !== undefined) {
            await this.select(meta.parentId);
            this.getThread(meta.parentId).panes.open(makeSubagentPane(threadId, meta.title));
        }
    }

    /** Deletes a conversation unless its agent is running. */
    async deleteThread(id: string): Promise<void> {
        const conversation = this.findConversation(id);
        if (conversation?.isBusy) {
            return;
        }
        conversation?.dispose();
        this.forget(id);
        for (const subagent of this.catalog.getSubagents(id)) {
            this.forget(subagent.id);
        }
        this.runner.closeSessions(id);
        this.state.history = this.state.history.filter(item => item !== id);
        await this.catalog.delete(id);
        if (this.state.activeId === id) {
            await this.selectNext();
        }
    }

    /** Archives or unarchives a conversation; archiving the selected one (while archived ones are
     *  hidden) selects another. */
    async archiveThread(id: string, archived: boolean): Promise<void> {
        await this.catalog.setArchived(id, archived);
        if (archived && !this.catalog.showArchived && this.state.activeId === id) {
            await this.selectNext();
        }
    }

    /** Makes the metadata of a new conversation. */
    makeMeta(id: string, title: string, type?: string): ThreadMeta {
        const now = Date.now();
        return {
            id, title, type, createdAt: now, updatedAt: now, workingFolder: this.active?.workingFolder,
            usedFolders: [], turnCount: 0,
        };
    }

    /** Shows conversation `id` without recording history. */
    protected async activate(id: string): Promise<void> {
        const previous = this.state.activeId;
        this.state.activeId = id;
        if (!this.catalog.getMeta(id) && !await this.catalog.fetchMeta(id)) {
            return;
        }
        if (this.state.activeId !== id) {
            return;
        }
        const thread = this.getThread(id);
        this.settings.set('activeThread', id);
        // An empty conversation stays while unlisted ones show, e.g. Settings, so Back returns to it
        if (previous !== undefined && previous !== id && !this.catalog.isUnlisted(id)) {
            void this.deleteIfEmpty(previous).catch(() => undefined);
        }
        await thread.load();
        await this.catalog.update(id, meta => (meta.unread ? { unread: undefined } : undefined));
    }

    /** Selects the first listed conversation, or else a new one. */
    protected async selectNext(): Promise<void> {
        const next = this.catalog.threads.find(meta => meta.id !== this.state.activeId);
        if (next) {
            await this.activate(next.id);
        } else {
            this.state.activeId = undefined;
            await this.newThread();
        }
    }

    /** Deletes conversation `id` if it never got anything: no turns, unsent prompt or follow-ups. */
    protected async deleteIfEmpty(id: string): Promise<void> {
        const meta = this.catalog.getMeta(id);
        const isEmpty = meta && meta.turnCount === 0 && !meta.draftPreview && !meta.followups?.length
            && (meta.type ?? DEFAULT_THREAD_TYPE) === DEFAULT_THREAD_TYPE && meta.parentId === undefined
            && !this.findConversation(id)?.isBusy && this.catalog.threads.some(thread => thread.id === id)
            && id !== this.state.activeId;
        // Deleting removes it from memory before awaiting anything, so the user can't return to it
        // and start using it while it is deleted
        if (isEmpty) {
            await this.deleteThread(id);
        }
    }

    private forget(id: string): void {
        this.state.threads[id]?.dispose();
        const { [id]: _thread, ...threads } = this.state.threads;
        this.state.threads = threads;
        const { [id]: _conversation, ...conversations } = this.state.conversations;
        this.state.conversations = conversations;
    }
}

/** Parses a saved `FollowupMode`, defaulting to `'queue'`. */
export function parseFollowupMode(value: string): FollowupMode {
    return value === 'soon' || value === 'now' ? value : 'queue';
}

function resolveHarnesses(options: ArcViewModelOptions): readonly AgentHarness[] {
    const harnesses = options.provider
        ? [makeApiHarness(options.provider), ...options.harnesses ?? []]
        : options.harnesses ?? [];
    if (harnesses.length === 0) {
        throw new Error('ArcViewModel requires harnesses or a provider.');
    }
    return harnesses;
}

function resolveInitialAutoTitle(mode: 'auto' | boolean = true, harness: AgentHarness): boolean {
    if (typeof mode === 'boolean') {
        return mode;
    }
    return (harness.getCapabilities?.().maxConcurrency ?? 1) > 1;
}

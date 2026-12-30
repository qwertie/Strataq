import { t } from '../translation.js';
import { makeReactiveState } from '../reactivity.js';
import {
    makeLocalSettingsStorage, SettingsStore, type SettingsStorage,
} from '../store/settings-store.js';
import { makeThreadMeta } from '../store/thread-data.js';
import type { TerminalBackend } from '../terminals/terminal-types.js';
import type { ThreadMeta, ThreadStatus, ToolPlugin, WorkspaceTools } from '../types.js';
import type { ArcEngine, EngineEvent, FollowupMode } from './ArcEngine.js';
import { LocalEngine, type EngineFactories, type LocalEngineOptions } from './LocalEngine.js';
import type { ModelCatalog } from './ModelCatalog.js';
import { makeSubagentPane } from './panes.js';
import { isEmptyThread, type ThreadCatalog } from './ThreadCatalog.js';
import { ThreadViewModel } from './ThreadViewModel.js';
import { makeId } from './turn-recording.js';

const DEFAULT_WINDOW_SIZE = 20;

/** Configuration options for `ArcViewModel`: those of the `LocalEngine` that it makes, unless
 *  `engine` is given, and its own. */
export interface ArcViewModelOptions extends Omit<LocalEngineOptions, 'make'> {
    /** Runs the agents and keeps the conversations, e.g. a `RemoteEngine`. Of the options of
     *  `LocalEngine`, only `plugins` is used then, for what they show. */
    engine?: ArcEngine;
    /** Default of `groupByFolder`. */
    groupByFolder?: boolean;
    /** Number of turns loaded at a time. */
    windowSize?: number;
    /** Working folder of the first conversation. */
    initialWorkingFolder?: string;
    /** Default of `followupMode` (default `'queue'`). */
    followupMode?: FollowupMode;
    /** Where this browser tab's own settings are kept, such as the conversation it shows (default:
     *  `sessionStorage`). */
    tabStorage?: SettingsStorage;
    /** Opens shells for the user, in panes such as the bottom tray. */
    terminals?: TerminalBackend;
    /** Makes the parts of the view model, e.g. to use subclasses of them. */
    make?: ArcFactories;
}

/** Makes the parts of an `ArcViewModel` (see `ArcViewModelOptions.make`). */
export interface ArcFactories extends EngineFactories {
    thread?(vm: ArcViewModel, threadId: string): ThreadViewModel;
}

/** Options for `ArcViewModel.newThread`. */
export interface NewThreadOptions {
    /** `ThreadMeta.type` (default `'chat'`). */
    type?: string;
    title?: string;
    /** Default: that of the selected conversation. */
    workingFolder?: string;
}

/** The view model of a whole chat app: a `ThreadViewModel` for each conversation used, and which
 *  conversation is selected. Its `engine` keeps the conversations and runs the agents. */
export class ArcViewModel {
    readonly engine: ArcEngine;
    readonly settings: SettingsStore;
    readonly models: ModelCatalog;
    readonly catalog: ThreadCatalog;
    /** Draw their tools' cards, their settings and decorations. */
    readonly plugins: readonly ToolPlugin[];
    /** The workspace of the first plugin that has one. */
    readonly workspace: WorkspaceTools | undefined;
    /** Opens shells for the user (`ArcViewModelOptions.terminals`). */
    readonly terminals: TerminalBackend | undefined;
    readonly windowSize: number;
    protected readonly state = makeReactiveState({
        activeId: undefined as string | undefined,
        /** Conversations the user navigated away from, most recent last. */
        history: [] as readonly string[],
        threads: {} as Readonly<Record<string, ThreadViewModel>>,
    });
    private readonly tabSettings: SettingsStore;
    private readonly listener = (event: EngineEvent) => this.handleEvent(event);
    private unsubscribe: () => void;
    private lifecycleVersion = 0;

    constructor(protected readonly options: ArcViewModelOptions) {
        this.engine = options.engine ?? new LocalEngine(options);
        this.settings = this.engine.settings;
        this.models = this.engine.models;
        this.catalog = this.engine.catalog;
        this.plugins = [...options.plugins ?? []];
        this.workspace = this.plugins.find(plugin => plugin.workspace)?.workspace;
        this.terminals = options.terminals;
        this.windowSize = options.windowSize ?? DEFAULT_WINDOW_SIZE;
        this.tabSettings = new SettingsStore(options.tabStorage ?? makeLocalSettingsStorage('arc.tab', 'session'));
        this.unsubscribe = this.engine.subscribe(this.listener);
    }

    /** Loads settings, models and conversations, and selects the conversation that this tab (or
     *  else any tab) selected last, else the latest, else a new one. */
    async init(): Promise<void> {
        const version = ++this.lifecycleVersion;
        this.unsubscribe = this.engine.subscribe(this.listener);
        await Promise.all([this.engine.init(), this.tabSettings.load()]);
        if (version !== this.lifecycleVersion) {
            return;
        }
        const last = this.tabSettings.get('activeThread', '') || this.settings.get('activeThread', '');
        const id = last && this.catalog.threads.some(meta => meta.id === last) ? last : this.catalog.threads[0]?.id;
        if (id !== undefined) {
            await this.activate(id);
        } else {
            await this.newThread();
        }
    }

    /** Ends the engine too, unless it was given (`ArcViewModelOptions.engine`). */
    async dispose(): Promise<void> {
        const version = ++this.lifecycleVersion;
        this.unsubscribe();
        this.engine.setShown(this, undefined);
        // React StrictMode immediately initializes the same view again.
        await Promise.resolve();
        if (!this.options.engine && version === this.lifecycleVersion) {
            await this.engine.dispose();
        }
    }

    // ---- Settings ----

    /** Whether conversations are named by the model after their first prompt. */
    get autoTitleEnabled(): boolean {
        return this.engine.autoTitleEnabled;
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

    /** What the conversation `id` is doing, or `undefined` if there's nothing to report. */
    getThreadStatus(id: string): ThreadStatus | undefined {
        const activity = this.engine.getActivity(id);
        if (activity?.hasPendingQuestion) {
            return 'question';
        }
        if (activity?.isBusy) {
            return activity.isToolRunning ? 'waiting' : 'working';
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
            ...makeThreadMeta(makeId('thr'), options.title ?? t('New chat')),
            type: options.type,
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
        const adding = this.catalog.addUnlisted(makeThreadMeta(meta.id, meta.title, {
            type: meta.type, workingFolder: this.active?.workingFolder,
        }));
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

    /** Deletes a conversation unless its agent is running. If it is selected, another one is. */
    async deleteThread(id: string): Promise<void> {
        if (this.engine.getActivity(id)?.isBusy) {
            return;
        }
        await this.engine.deleteThread(id);
        if (!this.catalog.getMeta(id)) {
            this.forget(id);
            if (this.state.activeId === id) {
                await this.selectNext();
            }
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

    /** Shows conversation `id` without recording history. */
    protected async activate(id: string): Promise<void> {
        this.state.activeId = id;
        this.engine.setShown(this, id);
        if (!this.catalog.getMeta(id) && !await this.catalog.fetchMeta(id)) {
            return;
        }
        if (this.state.activeId !== id) {
            return;
        }
        const thread = this.getThread(id);
        // Leaving an empty chat deletes it, but not for an unlisted conversation (e.g. Settings),
        // so Back can return to it; it is deleted when another listed one is selected
        if (!this.catalog.isUnlisted(id)) {
            const left = this.tabSettings.get('activeThread', '');
            this.tabSettings.set('activeThread', id);
            this.settings.set('activeThread', id);
            if (left && left !== id) {
                void this.deleteIfEmpty(left).catch(() => undefined);
            }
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

    /** Deletes conversation `id` if it is an empty chat (`isEmptyThread`) that isn't selected. */
    protected async deleteIfEmpty(id: string): Promise<void> {
        const meta = this.catalog.getMeta(id);
        const isEmpty = meta && isEmptyThread(meta) && !this.engine.getActivity(id)?.isBusy
            && !this.catalog.isUnlisted(id) && id !== this.state.activeId;
        if (isEmpty) {
            await this.deleteThread(id);
        }
    }

    private handleEvent(event: EngineEvent): void {
        if (event.kind === 'reconnected') {
            for (const loaded of Object.values(this.state.threads)) {
                void loaded.reload().catch(() => undefined);
            }
            this.engine.setShown(this, this.state.activeId);
        } else if ('threadId' in event) {
            this.handleThreadEvent(event);
        }
    }

    private handleThreadEvent(event: Extract<EngineEvent, { threadId: string }>): void {
        const thread = this.state.threads[event.threadId];
        if (event.kind === 'turn') {
            thread?.syncTurn(event.turn, event.isOld);
        } else if (event.kind === 'turnsRemoved') {
            thread?.removeTurns(event.turnId);
        } else if (event.kind === 'openPane') {
            thread?.panes.open(event.pane);
        } else if (event.kind === 'annotations') {
            thread?.receiveAnnotations(event.annotations);
        } else if (event.kind === 'threadDeleted' && thread) {
            this.forget(event.threadId);
            if (this.state.activeId === event.threadId) {
                void this.selectNext().catch(() => undefined);
            }
        }
    }

    /** Forgets conversation `id` and its subagents' conversations, which are being deleted. */
    private forget(id: string): void {
        for (const gone of [id, ...this.catalog.getSubagents(id).map(meta => meta.id)]) {
            this.state.threads[gone]?.dispose();
            const { [gone]: _thread, ...threads } = this.state.threads;
            this.state.threads = threads;
        }
        this.state.history = this.state.history.filter(item => item !== id);
    }
}

/** Parses a saved `FollowupMode`, defaulting to `'queue'`. */
export function parseFollowupMode(value: string): FollowupMode {
    return value === 'soon' || value === 'now' ? value : 'queue';
}

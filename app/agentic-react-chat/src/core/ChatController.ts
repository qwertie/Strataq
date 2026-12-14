import { t } from '../i18n.js';
import { WatchableBase } from '../reactivity.js';
import { makeIndexedDBStore } from '../store/indexeddb-store.js';
import { derivePreviewFromTurns, makeEmptyAnnotations, makeMemoryStore } from '../store/memory-store.js';
import type {
    BlockAnnotation,
    ChatTurn,
    ContextUsage,
    EffortLevel,
    HtmlFileLink,
    ImageAttachment,
    InferenceEvent,
    InferenceProvider,
    InlineHtmlBlock,
    MarginNote,
    PanelTab,
    ProviderMessage,
    ProviderToolSpec,
    QuestionRecord,
    SystemPromptConfig,
    ThreadAnnotations,
    ThreadMeta,
    ThreadSearchHit,
    ThreadStore,
    ToolCallRecord,
    ToolCallResult,
    ToolDefinition,
    ToolExecutionContext,
    ToolPlugin,
    TurnMetrics,
    TurnPart,
    WorkspaceAdapter,
} from '../types.js';
import { buildSystemPrompt } from './system-prompt.js';

const DEFAULT_WINDOW_SIZE = 20;
const DEFAULT_MAX_TOOL_ROUNDS = 20;
const MAX_RECENT_FOLDERS = 20;
const NEW_CONVERSATION_KEY = '__new__';
const DEFAULT_DRAFT_STORAGE_KEY = 'arc.drafts';
const DEFAULT_FOLLOWUP_DELAY_MS = 10_000;
const NO_FOLLOWUPS: readonly FollowupEntry[] = [];
/** Abort reason that ends a response early to deliver Send soon / Interrupt follow-ups. */
const FOLLOWUP_INTERRUPT = new Error('Interrupted to deliver a follow-up message');
const AUTO_TITLE_SYSTEM_PROMPT =
    'Generate a concise 3-6 word title for this conversation. Output only the title without quotes.';

/** Configuration options for `ChatController`. */
export interface ChatControllerOptions {
    provider: InferenceProvider;
    store?: ThreadStore;
    plugins?: readonly ToolPlugin[];
    systemPrompt?: SystemPromptConfig;
    /** `'auto'` enables auto-title when `provider.getCapabilities().maxConcurrency > 1`. */
    autoTitle?: 'auto' | boolean;
    /** Initial value of `groupByFolder`. */
    groupByFolder?: boolean;
    windowSize?: number;
    maxToolRounds?: number;
    initialWorkingFolder?: string;
    recentFolders?: readonly string[];
    temperature?: number;
    maxTokens?: number;
    /** `localStorage` key for persisting unsent drafts across tab/page reloads (`false` disables). */
    draftStorageKey?: string | false;
    /** Initial value of `followupMode` (default `'queue'`). */
    followupMode?: FollowupMode;
    /** Age in ms a response must reach before a Send soon message may cut it short (default
     *  10000). */
    followupDelayMs?: number;
    /** Decides whether a Send soon message may cut the streaming response short after `ctx.event`
     *  (default `isDefaultFollowupPoint`). Messages always go after the tool results of a round. */
    isFollowupPoint?(ctx: FollowupPointContext): boolean;
}

/** How a message sent while the agent works is delivered: when the agent stops (`'queue'`),
 *  at the next safe point (`'soon'`), or at once, interrupting tool calls (`'now'`). */
export type FollowupMode = 'queue' | 'soon' | 'now';

/** A message sent while the agent was working, waiting to be delivered. */
export interface QueuedFollowup {
    id: string;
    text: string;
    pictures?: ImageAttachment[];
    /** Delivered at the next safe point instead of when the agent stops. */
    soon: boolean;
}

/** What `isFollowupPoint` sees while a response streams and a Send soon message waits. */
export interface FollowupPointContext {
    /** The event just received. */
    event: InferenceEvent;
    /** Milliseconds since the response was requested. */
    elapsedMs: number;
    /** `ChatControllerOptions.followupDelayMs`. */
    delayMs: number;
}

/** Optional per-prompt overrides accepted by `ChatController.send`. */
export interface SendOverrides {
    effort?: EffortLevel;
    workingFolder?: string;
    temperature?: number;
    maxTokens?: number;
    /** `localStorage` key for persisting unsent drafts across tab/page reloads (`false` disables). */
    draftStorageKey?: string | false;
}

interface PendingQuestionEntry {
    threadId: string;
    turnId: string;
    record: QuestionRecord;
    async: boolean;
    resolve?: (record: QuestionRecord) => void;
    timer?: ReturnType<typeof setTimeout>;
    cleanupAbort?: () => void;
}

type UserInput = Pick<QueuedFollowup, 'text' | 'pictures'>;
/** A queued follow-up with the settings captured when it was sent. */
interface FollowupEntry extends QueuedFollowup {
    captured: CapturedRunSettings;
}
type AgentTurnOutcome = 'done' | 'failed' | 'stopped' | 'interrupted';

interface CapturedRunSettings {
    effort?: EffortLevel;
    workingFolder?: string;
    temperature?: number;
    maxTokens?: number;
    /** `localStorage` key for persisting unsent drafts across tab/page reloads (`false` disables). */
    draftStorageKey?: string | false;
}

/** Central state container and agentic tool loop orchestrator for chat UIs. */
export class ChatController extends WatchableBase {
    private readonly store: ThreadStore;
    private readonly windowSize: number;
    private readonly maxToolRounds: number;
    private readonly defaultTemperature: number | undefined;
    private readonly defaultMaxTokens: number | undefined;
    private readonly draftStorageKey: string | false;
    private readonly followupDelayMs: number;
    private readonly isFollowupPoint: (ctx: FollowupPointContext) => boolean;

    private readonly _provider: InferenceProvider;
    private readonly _plugins: readonly ToolPlugin[];
    private readonly _systemPrompt: SystemPromptConfig | undefined;
    private readonly _workspace: WorkspaceAdapter | undefined;

    private _threads: ThreadMeta[] = [];
    private _activeThreadId: string | undefined;
    private _turns: ChatTurn[] = [];
    private _windowStartIndex = 0;
    private _hasEarlierTurns = false;
    private _totalTurns = 0;
    private readonly runs = new Map<string, AbortController>();
    private readonly annotationWrites = new Map<string, Promise<void>>();
    private readonly liveTurns = new Map<string, ChatTurn>();
    private _effort: EffortLevel | undefined;
    private readonly initialFolder: string | undefined;
    private readonly suggestedFolders: readonly string[];
    private _workingFolder: string | undefined;
    private _recentFolders: string[] = [];
    private _composerDraft = '';
    private _composerPictures: ImageAttachment[] = [];
    private _annotations: ThreadAnnotations = makeEmptyAnnotations();
    private readonly panels = new Map<string, { tabs: PanelTab[]; active?: string; open: boolean }>();
    private _contextUsage: ContextUsage = { usedTokens: 0 };
    private _searchQuery = '';
    private _searchHits: ThreadSearchHit[] = [];
    private _showArchived = false;
    private _autoTitleEnabled: boolean;
    private _groupByFolder: boolean;
    private _settingsOpen = false;
    private _followupMode: FollowupMode;

    private selectSeq = 0;
    private readonly turnWireMessages = new Map<string, ProviderMessage[]>();
    private readonly pendingQuestions = new Map<string, PendingQuestionEntry>();
    private readonly queuedAsyncAnswers = new Map<string, string[]>();
    private readonly followupQueues = new Map<string, readonly FollowupEntry[]>();
    private readonly drafts = new Map<string, { text: string; pictures: ImageAttachment[] }>();
    private preferNewOnInit = false;

    constructor(options: ChatControllerOptions) {
        super();
        this._provider = options.provider;
        this._plugins = options.plugins ? [...options.plugins] : [];
        this._systemPrompt = options.systemPrompt;
        this._workspace = findFirstWorkspace(this._plugins);
        this.store = options.store ?? (typeof indexedDB !== 'undefined' ? makeIndexedDBStore() : makeMemoryStore());
        this.windowSize = options.windowSize ?? DEFAULT_WINDOW_SIZE;
        this.maxToolRounds = options.maxToolRounds ?? DEFAULT_MAX_TOOL_ROUNDS;
        this.defaultTemperature = options.temperature;
        this.defaultMaxTokens = options.maxTokens;
        this.draftStorageKey = options.draftStorageKey ?? DEFAULT_DRAFT_STORAGE_KEY;
        this.followupDelayMs = options.followupDelayMs ?? DEFAULT_FOLLOWUP_DELAY_MS;
        this.isFollowupPoint = options.isFollowupPoint ?? isDefaultFollowupPoint;
        this._followupMode = options.followupMode ?? 'queue';
        this.initialFolder = options.initialWorkingFolder;
        this.suggestedFolders = options.recentFolders ?? [];
        this._workingFolder = this.initialFolder;
        this._recentFolders = buildRecentFolders(options.initialWorkingFolder, options.recentFolders);
        this._autoTitleEnabled = resolveInitialAutoTitle(options.autoTitle, options.provider);
        this._groupByFolder = options.groupByFolder ?? false;
        this._contextUsage = { usedTokens: 0, maxTokens: this.getMaxContext() };
        this.loadPersistedDrafts();
        const initialNew = this.drafts.get(NEW_CONVERSATION_KEY);
        if (initialNew) {
            this._composerDraft = initialNew.text;
            this._composerPictures = [...initialNew.pictures];
        }
    }

    get threads(): readonly ThreadMeta[] {
        return this._threads;
    }

    get activeThreadId(): string | undefined {
        return this._activeThreadId;
    }

    get turns(): readonly ChatTurn[] {
        return this._turns;
    }

    get hasEarlierTurns(): boolean {
        return this._hasEarlierTurns;
    }

    get totalTurns(): number {
        return this._totalTurns;
    }

    get busy(): boolean {
        return this.isThreadBusy(this.currentDraftKey());
    }

    get busyThreadId(): string | undefined {
        return this.busy ? this._activeThreadId : undefined;
    }

    /** Whether a specific conversation has a pending or streaming request. */
    isThreadBusy(id: string): boolean {
        return this.runs.has(id);
    }

    get effort(): EffortLevel | undefined {
        return this._effort;
    }

    get workingFolder(): string | undefined {
        return this._workingFolder;
    }

    get recentFolders(): readonly string[] {
        return this._recentFolders;
    }

    get composerDraft(): string {
        return this._composerDraft;
    }

    get composerPictures(): readonly ImageAttachment[] {
        return this._composerPictures;
    }

    /** True when the user has unsent text or pictures in the special "new conversation" draft. */
    get hasNewConversationDraft(): boolean {
        const entry = this.drafts.get(NEW_CONVERSATION_KEY);
        return Boolean(entry && (entry.text.trim().length > 0 || entry.pictures.length > 0));
    }

    /** Short preview line for the unsent "new conversation" draft shown at the top of `ThreadList`. */
    get newConversationDraftPreview(): string {
        const entry = this.drafts.get(NEW_CONVERSATION_KEY);
        if (!entry) {
            return '';
        }
        const firstLine = entry.text.trim().split(/\r?\n/, 1)[0] ?? '';
        if (firstLine) {
            return firstLine.slice(0, 80);
        }
        return entry.pictures.length > 0 ? t('{n} picture(s)', { n: entry.pictures.length }) : '';
    }

    get annotations(): ThreadAnnotations {
        return this._annotations;
    }

    get panelTabs(): readonly PanelTab[] {
        return this.getPanel().tabs;
    }

    get activePanelTabId(): string | undefined {
        return this.getPanel().active;
    }

    get rightPanelOpen(): boolean {
        return this.getPanel().open;
    }

    get contextUsage(): ContextUsage {
        return this._contextUsage;
    }

    get searchQuery(): string {
        return this._searchQuery;
    }

    get searchHits(): readonly ThreadSearchHit[] {
        return this._searchHits;
    }

    get showArchived(): boolean {
        return this._showArchived;
    }

    get autoTitleEnabled(): boolean {
        return this._autoTitleEnabled;
    }

    /** Whether `ThreadList` groups conversations under their working folders. */
    get groupByFolder(): boolean {
        return this._groupByFolder;
    }

    /** Whether the settings replace the conversation (which then counts as unselected) until a
     *  conversation is chosen. */
    get settingsOpen(): boolean {
        return this._settingsOpen;
    }

    /** How `send` delivers messages while the agent works in the selected conversation. */
    get followupMode(): FollowupMode {
        return this._followupMode;
    }

    /** Messages sent while the agent worked in the selected conversation, awaiting delivery. */
    get followups(): readonly QueuedFollowup[] {
        return this.getFollowups(this.currentDraftKey());
    }

    get workspace(): WorkspaceAdapter | undefined {
        return this._workspace;
    }

    get provider(): InferenceProvider {
        return this._provider;
    }

    get plugins(): readonly ToolPlugin[] {
        return this._plugins;
    }

    get systemPrompt(): SystemPromptConfig | undefined {
        return this._systemPrompt;
    }

    /** Loads persisted threads and activates the unsent new-conversation draft (if active) or latest thread. */
    async init(): Promise<void> {
        await this.refreshThreads();
        if (this.preferNewOnInit && this.hasNewConversationDraft) {
            this.startNewConversation();
            return;
        }
        if (this._threads.length > 0) {
            await this.selectThread(this._threads[0].id);
        } else {
            this.resetActiveThreadState();
            this.loadDraftIntoComposer(NEW_CONVERSATION_KEY);
            this.notify();
        }
    }

    /** Switches to the unsent "new conversation" state, preserving any existing draft text/pictures. */
    startNewConversation(): void {
        this._settingsOpen = false;
        this.resetActiveThreadState();
        this.loadDraftIntoComposer(NEW_CONVERSATION_KEY);
        this.persistDrafts(NEW_CONVERSATION_KEY);
        this.notify();
    }

    /** Clears the unsent "new conversation" draft from memory and storage. */
    discardNewConversationDraft(): void {
        this.panels.delete(NEW_CONVERSATION_KEY);
        this.drafts.delete(NEW_CONVERSATION_KEY);
        if (this._activeThreadId === undefined) {
            this._composerDraft = '';
            this._composerPictures = [];
        }
        this.persistDrafts();
        this.notify();
    }

    /** Creates and selects a fresh empty thread. */
    async newThread(): Promise<ThreadMeta> {
        return this.makeThread();
    }

    private async makeThread(run?: AbortController): Promise<ThreadMeta> {
        this._settingsOpen = false;
        const seq = ++this.selectSeq;
        const now = Date.now();
        const meta: ThreadMeta = {
            id: makeId('thr'),
            title: t('New chat'),
            createdAt: now,
            updatedAt: now,
            workingFolder: this._workingFolder,
            usedFolders: [],
            turnCount: 0,
        };
        await this.store.saveThreadMeta(meta);
        await this.refreshThreads();
        if (run) {
            this.runs.set(meta.id, run);
            moveEntry(this.panels, NEW_CONVERSATION_KEY, meta.id);
            moveEntry(this.followupQueues, NEW_CONVERSATION_KEY, meta.id);
        }
        if (seq !== this.selectSeq) {
            return meta;
        }
        this._activeThreadId = meta.id;
        this._turns = [];
        this._windowStartIndex = 0;
        this._hasEarlierTurns = false;
        this._totalTurns = 0;
        this._annotations = makeEmptyAnnotations();
        this._contextUsage = { usedTokens: 0, maxTokens: this.getMaxContext() };
        this.loadDraftIntoComposer(meta.id);
        this.persistDrafts(meta.id);
        this.notify();
        return meta;
    }

    /** Selects an existing thread and loads its trailing turn window and annotations. */
    async selectThread(id: string): Promise<void> {
        this._settingsOpen = false;
        const seq = ++this.selectSeq;
        const meta = await this.store.getThreadMeta(id);
        if (!meta || seq !== this.selectSeq) {
            return;
        }
        const [win, annotations] = await Promise.all([
            this.store.loadWindow(id, { limit: this.windowSize }),
            this.loadAnnotations(id),
        ]);
        if (seq !== this.selectSeq) {
            return;
        }
        this._activeThreadId = id;
        this._turns = win.turns;
        this._windowStartIndex = win.startIndex;
        this._hasEarlierTurns = win.hasEarlier;
        this._totalTurns = win.totalTurns;
        this._annotations = annotations;
        this._workingFolder = meta.workingFolder;
        this._contextUsage = deriveContextUsage(win.turns, this.getMaxContext());
        const live = this.liveTurns.get(id);
        if (live) {
            this.syncTurnInWindow(id, live);
            this._contextUsage = deriveContextUsage(this._turns, this.getMaxContext());
        }
        if (annotations.draft) {
            this.drafts.set(id, annotations.draft);
        }
        this.loadDraftIntoComposer(id);
        this.persistDrafts(id);
        this.notify();
    }

    /** Prepends the next earlier page of turns into the active thread window. */
    async loadEarlierTurns(): Promise<void> {
        if (!this._activeThreadId || !this._hasEarlierTurns) {
            return;
        }
        const threadId = this._activeThreadId;
        const seq = this.selectSeq;
        const win = await this.store.loadWindow(threadId, {
            limit: this.windowSize,
            beforeIndex: this._windowStartIndex,
        });
        if (this._activeThreadId !== threadId || seq !== this.selectSeq) {
            return;
        }
        const existingIds = new Set(this._turns.map(turn => turn.id));
        const prepended = win.turns.filter(turn => !existingIds.has(turn.id));
        this._turns = [...prepended, ...this._turns];
        this._windowStartIndex = win.startIndex;
        this._hasEarlierTurns = win.hasEarlier;
        this._totalTurns = win.totalTurns;
        this.notify();
    }

    /** Sends a user prompt and runs the append-only agentic streaming + tool loop. While the agent
     *  works, queues the prompt as a follow-up delivered according to `followupMode`. */
    async send(
        text: string,
        pictures?: readonly ImageAttachment[],
        overrides?: SendOverrides,
    ): Promise<void> {
        const pics = pictures && pictures.length > 0 ? [...pictures] : undefined;
        if (!text.trim() && !pics) {
            return;
        }
        const captured = this.captureRunSettings(overrides);
        if (this.busy) {
            this.queueFollowup(text, pics, captured);
            return;
        }

        const key = this.currentDraftKey();
        const run = new AbortController();
        this.runs.set(key, run);
        this.notify();
        try {
            const threadId = this._activeThreadId ?? (await this.makeThread(run)).id;
            if (threadId !== key) {
                this.runs.delete(key);
            }
            this.drafts.delete(key);
            if (threadId === this._activeThreadId) {
                this.clearComposer();
            }
            await this.sendOnThread(threadId, [{ text, pictures: pics }], captured, run);
        } finally {
            if (this.runs.get(key) === run) {
                this.runs.delete(key);
            }
            this.notify();
        }
    }

    /** Aborts generation in the selected conversation, leaving queued follow-ups unsent. */
    stop(): void {
        this.runs.get(this.currentDraftKey())?.abort();
    }

    /** Sets how `send` delivers messages while the agent works. */
    setFollowupMode(mode: FollowupMode): void {
        this._followupMode = mode;
        this.notify();
    }

    /** Marks a queued follow-up for delivery at the next safe point (at once if the agent is
     *  idle), or back to waiting until the agent stops. */
    setFollowupSoon(id: string, soon: boolean): void {
        const key = this.currentDraftKey();
        this.setFollowups(key, this.getFollowups(key).map(f => (f.id === id ? { ...f, soon } : f)));
        const threadId = this._activeThreadId;
        if (soon && threadId && !this.isThreadBusy(threadId)) {
            const due = this.takeFollowups(threadId, true);
            void this.sendOnThread(threadId, due, due[due.length - 1].captured);
        }
    }

    /** Delivers a queued follow-up at once, cutting short the response or tool calls in progress. */
    interruptWithFollowup(id: string): void {
        const key = this.currentDraftKey();
        if (this.getFollowups(key).some(f => f.id === id)) {
            this.runs.get(key)?.abort(FOLLOWUP_INTERRUPT);
            this.setFollowupSoon(id, true);
        }
    }

    /** Removes a queued follow-up and puts it back in the composer, before any text there. */
    editFollowup(id: string): void {
        const key = this.currentDraftKey();
        const queue = this.getFollowups(key);
        const followup = queue.find(f => f.id === id);
        if (!followup) {
            return;
        }
        this.setFollowups(key, queue.filter(f => f !== followup));
        this._composerDraft = this._composerDraft.trim().length > 0
            ? `${followup.text}\n\n${this._composerDraft}`
            : followup.text;
        this._composerPictures = [...(followup.pictures ?? []), ...this._composerPictures];
        this.saveCurrentDraftToMap();
        this.notify();
    }

    /** Runs the agent again after `turnId`, the failed last turn of the active thread. Replaces the
     *  turn if it produced nothing; otherwise keeps its partial output and continues after it. */
    async retry(turnId: string): Promise<void> {
        const threadId = this._activeThreadId;
        const failed = this._turns[this._turns.length - 1];
        if (threadId && !this.isThreadBusy(threadId) && failed?.id === turnId && failed.error) {
            const captured = this.captureRunSettings();
            const run = new AbortController();
            this.runs.set(threadId, run);
            this.notify();
            try {
                if (!failed.content && !failed.reasoning && !failed.toolCalls?.length) {
                    await this.store.truncateFrom(threadId, turnId);
                    this.turnWireMessages.delete(turnId);
                    if (this._activeThreadId === threadId) {
                        this._turns = this._turns.filter(turn => turn.id !== turnId);
                    }
                }
                await this.sendOnThread(threadId, [], captured, run);
            } finally {
                if (this.runs.get(threadId) === run) {
                    this.runs.delete(threadId);
                    this.notify();
                }
            }
        }
    }

    /**
     * Truncates the active thread from `turnId` onward and restores its text/pictures to composer.
     */
    async rewindTo(turnId: string): Promise<void> {
        const threadId = this._activeThreadId;
        if (!threadId || this.isThreadBusy(threadId)) {
            return;
        }

        const allTurns = await this.store.loadAllTurns(threadId);
        const idx = allTurns.findIndex(turn => turn.id === turnId);
        if (idx === -1) {
            return;
        }
        const removedIds = new Set(allTurns.slice(idx).map(turn => turn.id));
        await this.annotationWrites.get(threadId)?.catch(() => undefined);
        const removed = await this.store.truncateFrom(threadId, turnId);
        if (!removed) {
            return;
        }

        for (const id of removedIds) {
            this.turnWireMessages.delete(id);
        }
        this.cancelQuestionsForTurns(removedIds);

        const [win, annotations] = await Promise.all([
            this.store.loadWindow(threadId, { limit: this.windowSize }),
            this.loadAnnotations(threadId),
        ]);
        const draft = { text: removed.content, pictures: removed.pictures ?? [] };
        this.drafts.set(threadId, draft);
        const next = { ...annotations, draft };
        if (this._activeThreadId === threadId) {
            this._turns = win.turns;
            this._windowStartIndex = win.startIndex;
            this._hasEarlierTurns = win.hasEarlier;
            this._totalTurns = win.totalTurns;
            this._annotations = next;
            this.loadDraftIntoComposer(threadId);
            this._contextUsage = deriveContextUsage(win.turns, this.getMaxContext());
        }
        this.persistDrafts();
        await this.saveAnnotations(threadId, next);
        await this.refreshThreads();
        this.notify();
    }

    /** Renames a thread and locks it against automatic title overwrites. */
    async renameThread(id: string, title: string): Promise<void> {
        const trimmed = title.trim();
        if (!trimmed) {
            return;
        }
        const meta = await this.store.getThreadMeta(id);
        if (!meta) {
            return;
        }
        await this.store.saveThreadMeta({
            ...meta,
            title: trimmed,
            titleManual: true,
            updatedAt: Date.now(),
        });
        await this.refreshThreads();
        this.notify();
    }

    /** Marks a thread as settled (sorted below active threads) or active. */
    async setSettled(id: string, settled: boolean): Promise<void> {
        const meta = await this.store.getThreadMeta(id);
        if (!meta) {
            return;
        }
        await this.store.saveThreadMeta({ ...meta, settled });
        await this.refreshThreads();
        this.notify();
    }

    /** Archives or unarchives a thread. */
    async archiveThread(id: string, archived: boolean): Promise<void> {
        const meta = await this.store.getThreadMeta(id);
        if (!meta) {
            return;
        }
        await this.store.saveThreadMeta({ ...meta, archived });
        await this.refreshThreads();
        if (archived && !this._showArchived && this._activeThreadId === id) {
            if (this._threads.length > 0) {
                await this.selectThread(this._threads[0].id);
            } else {
                this.resetActiveThreadState();
                this.notify();
            }
            return;
        }
        this.notify();
    }

    /** Deletes a thread unless it is currently generating. */
    async deleteThread(id: string): Promise<void> {
        if (this.isThreadBusy(id)) {
            return;
        }
        const allTurns = await this.store.loadAllTurns(id);
        const turnIds = new Set(allTurns.map(turn => turn.id));
        for (const turnId of turnIds) {
            this.turnWireMessages.delete(turnId);
        }
        this.cancelQuestionsForTurns(turnIds);
        this.panels.delete(id);
        this.queuedAsyncAnswers.delete(id);
        this.followupQueues.delete(id);
        this.drafts.delete(id);
        this.persistDrafts();

        await this.annotationWrites.get(id)?.catch(() => undefined);
        await this.store.deleteThread(id);
        await this.refreshThreads();
        if (this._activeThreadId === id) {
            if (this._threads.length > 0) {
                await this.selectThread(this._threads[0].id);
            } else {
                this.resetActiveThreadState();
                this.notify();
            }
            return;
        }
        this.notify();
    }

    /** Sets the default effort level for future prompts. */
    setEffort(effort: EffortLevel | undefined): void {
        this._effort = effort;
        this.notify();
    }

    /** Lists distinct folders from the current and historical turns of all surviving threads. */
    async listWorkingFolders(): Promise<string[]> {
        const threads = await this.store.listThreads({ includeArchived: true });
        const folders = new Set([this._workingFolder, this.initialFolder, ...this.suggestedFolders]);
        for (const thread of threads) {
            folders.add(thread.workingFolder);
            for (const folder of thread.usedFolders ?? []) {
                folders.add(folder);
            }
            if (!thread.usedFolders) {
                for (const turn of await this.store.loadAllTurns(thread.id)) {
                    folders.add(turn.workingFolder);
                }
            }
        }
        return [...folders].filter((folder): folder is string => Boolean(folder));
    }

    /** Sets the working folder for future prompts and records it in `recentFolders`. */
    setWorkingFolder(folder: string | undefined): void {
        this._workingFolder = folder;
        if (folder) {
            this._recentFolders = buildRecentFolders(folder, this._recentFolders);
        }
        if (this._activeThreadId) {
            const activeId = this._activeThreadId;
            void this.store.getThreadMeta(activeId).then(meta => {
                if (meta) {
                    return this.store.saveThreadMeta({ ...meta, workingFolder: folder });
                }
                return undefined;
            }).catch(() => undefined);
        }
        this.notify();
    }

    /** Enables or disables automatic thread titling. */
    setAutoTitle(enabled: boolean): void {
        this._autoTitleEnabled = enabled;
        this.notify();
    }

    /** Sets whether `ThreadList` groups conversations under their working folders. */
    setGroupByFolder(enabled: boolean): void {
        this._groupByFolder = enabled;
        this.notify();
    }

    /** Shows the settings in place of the conversation until a conversation is chosen. */
    openSettings(): void {
        this._settingsOpen = true;
        this.notify();
    }

    /** Searches stored threads and updates `searchHits`. */
    async setSearchQuery(q: string): Promise<void> {
        this._searchQuery = q;
        if (!q.trim()) {
            this._searchHits = [];
            this.notify();
            return;
        }
        const hits = await this.store.searchThreads(q, { includeArchived: this._showArchived });
        if (this._searchQuery !== q) {
            return;
        }
        this._searchHits = hits;
        this.notify();
    }

    /** Toggles whether archived threads are included in `threads` and `searchHits`. */
    async setShowArchived(show: boolean): Promise<void> {
        this._showArchived = show;
        await this.refreshThreads();
        const query = this._searchQuery;
        if (query.trim()) {
            const hits = await this.store.searchThreads(query, {
                includeArchived: show,
            });
            if (this._searchQuery === query && this._showArchived === show) {
                this._searchHits = hits;
            }
        }
        this.notify();
    }

    /** Submits a user answer to a pending blocking or non-blocking `ask_user` question. */
    async answerQuestion(
        questionId: string,
        answer: string,
        selectedOptions?: string[],
    ): Promise<void> {
        const entry = this.pendingQuestions.get(questionId);
        if (!entry || entry.record.status !== 'pending') {
            return;
        }
        this.clearQuestionEntry(questionId, entry);

        entry.record.status = 'answered';
        entry.record.answer = answer;
        if (selectedOptions) {
            entry.record.selectedOptions = [...selectedOptions];
        }
        entry.record.answeredAt = Date.now();
        await this.persistQuestionUpdate(entry.threadId, entry.turnId, entry.record);

        if (!entry.async) {
            entry.resolve?.({ ...entry.record });
            return;
        }

        const delivery = formatAsyncQuestionDelivery(entry.record);
        await this.deliverAsyncQuestionOutcome(entry.threadId, delivery);
    }

    private getPanel(id = this.currentDraftKey()) {
        let panel = this.panels.get(id);
        if (!panel) {
            panel = { tabs: [], open: false };
            this.panels.set(id, panel);
        }
        return panel;
    }

    /** Opens or focuses a tab in the conversation that owns it. */
    openPanelTab(tab: PanelTab, threadId = this.currentDraftKey()): void {
        const panel = this.getPanel(threadId);
        const existing = panel.tabs.some(item => item.id === tab.id);
        panel.tabs = existing ? panel.tabs.map(item => item.id === tab.id ? tab : item) : [...panel.tabs, tab];
        panel.active = tab.id;
        panel.open = true;
        this.notify();
    }

    /** Closes a tab in the right panel. */
    closePanelTab(tabId: string): void {
        const next = this.getPanel().tabs.filter(tab => tab.id !== tabId);
        this.getPanel().tabs = next;
        if (this.getPanel().active === tabId) {
            this.getPanel().active = next[next.length - 1]?.id;
        }
        if (next.length === 0) {
            this.getPanel().open = false;
        }
        this.notify();
    }

    /** Focuses an existing tab in the right panel. */
    selectPanelTab(tabId: string): void {
        if (!this.getPanel().tabs.some(tab => tab.id === tabId)) {
            return;
        }
        this.getPanel().active = tabId;
        this.getPanel().open = true;
        this.notify();
    }

    /** Opens or collapses the right panel without closing tabs. */
    setRightPanelOpen(open: boolean): void {
        this.getPanel().open = open;
        this.notify();
    }

    /** Updates out-of-band styling for a rendered block on the active thread. */
    async setBlockAnnotation(
        turnId: string,
        blockKey: string,
        patch: Partial<BlockAnnotation>,
    ): Promise<void> {
        const key = `${turnId}:${blockKey}`;
        const merged: BlockAnnotation = { ...this._annotations.blocks[key], ...patch };
        const nextBlocks = { ...this._annotations.blocks };
        if (merged.collapsed === undefined && !merged.size && !merged.highlight && !merged.wordWrap) {
            delete nextBlocks[key];
        } else {
            nextBlocks[key] = merged;
        }
        this._annotations = { ...this._annotations, blocks: nextBlocks };
        await this.persistActiveAnnotations();
        this.notify();
    }

    /** Adds a margin note attached to a block on the active thread. */
    async addMarginNote(turnId: string, blockKey: string, text: string): Promise<MarginNote> {
        const note: MarginNote = {
            id: makeId('note'),
            turnId,
            blockKey,
            text,
            createdAt: Date.now(),
        };
        this._annotations = {
            ...this._annotations,
            notes: [...this._annotations.notes, note],
        };
        await this.persistActiveAnnotations();
        this.notify();
        return note;
    }

    /** Updates the text of an existing margin note on the active thread. */
    async updateMarginNote(noteId: string, text: string): Promise<void> {
        const nextNotes = this._annotations.notes.map(note => (
            note.id === noteId ? { ...note, text } : note
        ));
        this._annotations = { ...this._annotations, notes: nextNotes };
        await this.persistActiveAnnotations();
        this.notify();
    }

    /** Deletes a margin note on the active thread. */
    async deleteMarginNote(noteId: string): Promise<void> {
        const nextNotes = this._annotations.notes.filter(note => note.id !== noteId);
        this._annotations = { ...this._annotations, notes: nextNotes };
        await this.persistActiveAnnotations();
        this.notify();
    }

    /** Appends a margin note's text to the composer draft and marks it as copied. */
    async copyNoteToComposer(noteId: string): Promise<void> {
        const note = this._annotations.notes.find(item => item.id === noteId);
        if (!note) {
            return;
        }
        this._composerDraft = this._composerDraft.trim().length > 0
            ? `${this._composerDraft}\n\n${note.text}`
            : note.text;
        this.saveCurrentDraftToMap();
        this._annotations = {
            ...this._annotations,
            notes: this._annotations.notes.map(item => (
                item.id === noteId ? { ...item, copiedToChat: true } : item
            )),
        };
        await this.persistActiveAnnotations();
        this.notify();
    }

    /** Sets the current composer draft text and persists it per thread (or new-conversation draft). */
    setComposerDraft(text: string): void {
        this._composerDraft = text;
        this.saveCurrentDraftToMap();
        this.notify();
    }

    /** Sets the current composer attached pictures and persists them per thread. */
    setComposerPictures(pics: readonly ImageAttachment[]): void {
        this._composerPictures = [...pics];
        this.saveCurrentDraftToMap();
        this.notify();
    }

    private currentDraftKey(): string {
        return this._activeThreadId ?? NEW_CONVERSATION_KEY;
    }

    private captureRunSettings(overrides?: SendOverrides): CapturedRunSettings {
        return {
            effort: overrides?.effort ?? this._effort,
            workingFolder: overrides?.workingFolder ?? this._workingFolder,
            temperature: overrides?.temperature ?? this.defaultTemperature,
            maxTokens: overrides?.maxTokens ?? this.defaultMaxTokens,
        };
    }

    private clearComposer(): void {
        this._composerDraft = '';
        this._composerPictures = [];
        this.saveCurrentDraftToMap();
    }

    private queueFollowup(
        text: string,
        pictures: ImageAttachment[] | undefined,
        captured: CapturedRunSettings,
    ): void {
        const key = this.currentDraftKey();
        const soon = this._followupMode !== 'queue';
        const followup: FollowupEntry = { id: makeId('followup'), text, pictures, soon, captured };
        this.setFollowups(key, [...this.getFollowups(key), followup]);
        this.clearComposer();
        if (this._followupMode === 'now') {
            this.interruptWithFollowup(followup.id);
        }
    }

    private getFollowups(key: string): readonly FollowupEntry[] {
        return this.followupQueues.get(key) ?? NO_FOLLOWUPS;
    }

    private setFollowups(key: string, queue: readonly FollowupEntry[]): void {
        if (queue.length > 0) {
            this.followupQueues.set(key, queue);
        } else {
            this.followupQueues.delete(key);
        }
        this.notify();
    }

    /** Removes and returns the queued follow-ups due for delivery. */
    private takeFollowups(key: string, soonOnly: boolean): FollowupEntry[] {
        const queue = this.getFollowups(key);
        const taken = queue.filter(f => f.soon || !soonOnly);
        this.setFollowups(key, queue.filter(f => !taken.includes(f)));
        return taken;
    }

    private hasSoonFollowups(key: string): boolean {
        return this.getFollowups(key).some(f => f.soon);
    }

    private loadDraftIntoComposer(key: string): void {
        const entry = this.drafts.get(key);
        this._composerDraft = entry?.text ?? '';
        this._composerPictures = entry ? [...entry.pictures] : [];
    }

    private saveCurrentDraftToMap(): void {
        const key = this.currentDraftKey();
        if (this._composerDraft.length > 0 || this._composerPictures.length > 0) {
            this.drafts.set(key, {
                text: this._composerDraft,
                pictures: [...this._composerPictures],
            });
        } else {
            this.drafts.delete(key);
        }
        if (this._activeThreadId) {
            this._annotations = { ...this._annotations, draft: this.drafts.get(key) };
            void this.persistActiveAnnotations().catch(() => this.persistDrafts(key));
        }
        this.persistDrafts(key);
    }

    private loadPersistedDrafts(): void {
        if (!this.draftStorageKey || typeof localStorage === 'undefined') {
            return;
        }
        try {
            const raw = localStorage.getItem(this.draftStorageKey);
            if (!raw) {
                return;
            }
            const parsed = JSON.parse(raw) as {
                activeKey?: string;
                entries?: Record<string, { text?: string; pictures?: ImageAttachment[] }>;
            };
            if (parsed.activeKey === NEW_CONVERSATION_KEY) {
                this.preferNewOnInit = true;
            }
            if (parsed.entries && typeof parsed.entries === 'object') {
                for (const [key, entry] of Object.entries(parsed.entries)) {
                    const text = typeof entry?.text === 'string' ? entry.text : '';
                    const pictures = Array.isArray(entry?.pictures) ? entry.pictures : [];
                    if (text.trim().length > 0 || pictures.length > 0) {
                        this.drafts.set(key, { text, pictures });
                    }
                }
            }
        } catch { /* ignore corrupt or unavailable storage */ }
    }

    private persistDrafts(activeKey?: string): void {
        if (!this.draftStorageKey || typeof localStorage === 'undefined') {
            return;
        }
        const entries: Record<string, { text: string; pictures: ImageAttachment[] }> = {};
        for (const [key, val] of this.drafts.entries()) {
            entries[key] = val;
        }
        const payload = { activeKey: activeKey ?? this.currentDraftKey(), entries };
        try {
            localStorage.setItem(this.draftStorageKey, JSON.stringify(payload));
        } catch {
            // Quota fallback: keep draft text without pictures
            const textOnly: Record<string, { text: string; pictures: ImageAttachment[] }> = {};
            for (const [key, val] of this.drafts.entries()) {
                if (val.text.trim().length > 0) {
                    textOnly[key] = { text: val.text, pictures: [] };
                }
            }
            try {
                localStorage.setItem(this.draftStorageKey, JSON.stringify({
                    activeKey: payload.activeKey,
                    entries: textOnly,
                }));
            } catch { /* storage full or disabled */ }
        }
    }

    /** Cancels pending operations and disposes all registered plugins. */
    async dispose(): Promise<void> {
        for (const run of this.runs.values()) {
            run.abort();
        }
        for (const [id, entry] of [...this.pendingQuestions.entries()]) {
            this.clearQuestionEntry(id, entry);
            if (entry.record.status === 'pending') {
                entry.record.status = 'cancelled';
                entry.resolve?.({ ...entry.record });
            }
        }
        await Promise.allSettled(this.annotationWrites.values());
        for (const plugin of this._plugins) {
            await plugin.dispose?.();
        }
    }

    /** Appends `inputs` as user turns and runs agent turns until no follow-up is due. */
    private async sendOnThread(
        threadId: string,
        inputs: readonly UserInput[],
        captured: CapturedRunSettings,
        run = new AbortController(),
    ): Promise<void> {
        this.runs.set(threadId, run);
        this.notify();
        try {
            do {
                const allTurns = inputs.length > 0
                    ? await this.appendUserTurns(threadId, inputs, captured)
                    : await this.store.loadAllTurns(threadId);
                const outcome = await this.runAgentTurn(threadId, allTurns, captured, run);
                if (outcome === 'interrupted') {
                    run = new AbortController();
                    this.runs.set(threadId, run);
                }
                const due = outcome === 'done' || outcome === 'interrupted'
                    ? this.takeFollowups(threadId, outcome === 'interrupted')
                    : [];
                inputs = due;
                captured = due[due.length - 1]?.captured ?? captured;
            } while (inputs.length > 0);
        } finally {
            this.runs.delete(threadId);
            this.liveTurns.delete(threadId);
            this.notify();
        }
        const queued = this.queuedAsyncAnswers.get(threadId);
        this.queuedAsyncAnswers.delete(threadId);
        if (!run.signal.aborted && queued?.length) {
            await this.sendOnThread(threadId, [{ text: queued.join('\n\n') }], captured);
        }
    }

    /** Saves `inputs` as user turns and returns all turns of the thread. */
    private async appendUserTurns(
        threadId: string,
        inputs: readonly UserInput[],
        captured: CapturedRunSettings,
    ): Promise<ChatTurn[]> {
        const existingTurns = await this.store.loadAllTurns(threadId);
        const isFirstUserPrompt = !existingTurns.some(turn => turn.role === 'user');
        const userTurns = inputs.map((input): ChatTurn => ({
            id: makeId('turn'),
            role: 'user',
            content: input.text,
            pictures: input.pictures,
            effort: captured.effort,
            workingFolder: captured.workingFolder,
            createdAt: Date.now(),
        }));
        const allTurns = [...existingTurns, ...userTurns];
        await this.store.saveTurns(threadId, userTurns);
        await this.updateThreadMetaAfterTurns(threadId, allTurns, captured.workingFolder);

        if (this._activeThreadId === threadId) {
            for (const turn of userTurns) {
                this.syncTurnInWindow(threadId, turn);
            }
            this._totalTurns = allTurns.length;
        }
        await this.refreshThreads();
        this.notify();

        const text = inputs[0].text;
        if (isFirstUserPrompt && this._autoTitleEnabled && text.trim().length > 0) {
            void this.runAutoTitle(threadId, text);
        }
        return allTurns;
    }

    private async runAgentTurn(
        threadId: string,
        priorTurns: readonly ChatTurn[],
        captured: CapturedRunSettings,
        abortController: AbortController,
    ): Promise<AgentTurnOutcome> {
        const assistantTurn: ChatTurn = {
            id: makeId('turn'),
            role: 'assistant',
            parts: [],
            content: '',
            effort: captured.effort,
            workingFolder: captured.workingFolder,
            createdAt: Date.now(),
        };

        this.liveTurns.set(threadId, assistantTurn);
        await this.store.saveTurns(threadId, [assistantTurn]);
        if (this._activeThreadId === threadId) {
            this.syncTurnInWindow(threadId, assistantTurn);
            this._totalTurns = priorTurns.length + 1;
        }
        this.notify();

        const messages = this.buildMessagesForTurns(priorTurns);
        const recordedForTurn: ProviderMessage[] = [];
        const toolSpecs = this.getToolSpecs();
        const toolMap = this.getToolMap();
        const execCtx = this.makeToolExecutionContext(threadId, assistantTurn, captured, abortController.signal);

        let reachedToolRoundLimit = false;

        try {
            for (let round = 0; round < this.maxToolRounds; round += 1) {
                if (round > 0 && this.hasSoonFollowups(threadId)) {
                    abortController.abort(FOLLOWUP_INTERRUPT);
                    break;
                }
                this.drainQueuedAnswersInto(threadId, messages, recordedForTurn);

                let roundContent = '';
                let roundReasoning = '';
                const roundToolCalls: { id: string; name: string; arguments: Record<string, unknown> }[] = [];
                let finish: 'stop' | 'length' | 'tool_calls' | 'cancel' = 'stop';
                let lastMetrics: TurnMetrics | undefined;

                const requestedAt = performance.now();
                const stream = this._provider.streamChat({
                    messages: [...messages],
                    tools: toolSpecs.length > 0 ? toolSpecs : undefined,
                    effort: captured.effort,
                    temperature: captured.temperature,
                    maxTokens: captured.maxTokens,
                    signal: abortController.signal,
                });

                let failure: { error: unknown } | undefined;
                try {
                    for await (const event of stream) {
                        if (event.kind === 'content') {
                            if (roundContent.length === 0 && assistantTurn.content.length > 0) {
                                assistantTurn.content += '\n\n';
                            }
                            roundContent += event.text;
                            assistantTurn.content += event.text;
                            recordTextPart(assistantTurn, 'content', event.text.length);
                            this.syncTurnInWindow(threadId, assistantTurn);
                            this.notify();
                        } else if (event.kind === 'reasoning') {
                            roundReasoning += event.text;
                            assistantTurn.reasoning = (assistantTurn.reasoning ?? '') + event.text;
                            recordTextPart(assistantTurn, 'reasoning', event.text.length);
                            this.syncTurnInWindow(threadId, assistantTurn);
                            this.notify();
                        } else if (event.kind === 'tool_call') {
                            pushPart(assistantTurn, {
                                kind: 'toolCalls',
                                index: (assistantTurn.toolCalls?.length ?? 0) + roundToolCalls.length,
                            });
                            roundToolCalls.push({
                                id: event.id,
                                name: event.name,
                                arguments: event.arguments,
                            });
                        } else if (event.kind === 'done') {
                            finish = event.finish;
                            lastMetrics = event.metrics;
                            assistantTurn.metrics = event.metrics;
                            if (this._activeThreadId === threadId) {
                                this._contextUsage = deriveContextUsageFromMetrics(
                                    event.metrics,
                                    this.getMaxContext(),
                                    this._contextUsage.usedTokens,
                                );
                            }
                            this.syncTurnInWindow(threadId, assistantTurn);
                            this.notify();
                        }
                        if (this.isFollowupDue(threadId, event, requestedAt)) {
                            abortController.abort(FOLLOWUP_INTERRUPT);
                            break;
                        }
                    }
                } catch (error) {
                    // Providers may throw on abort; the partial response is recorded below either way
                    if (!abortController.signal.aborted) {
                        failure = { error };
                    }
                }

                if (failure || abortController.signal.aborted || finish === 'cancel') {
                    // Omit unexecuted tool calls so wire history never has dangling tool_call IDs.
                    if (roundContent || roundReasoning) {
                        const partialMsg = makeAssistantWireMessage(roundContent, roundReasoning, []);
                        messages.push(partialMsg);
                        recordedForTurn.push(partialMsg);
                    }
                    if (failure) {
                        throw failure.error;
                    }
                    break;
                }

                const assistantMsg = makeAssistantWireMessage(roundContent, roundReasoning, roundToolCalls);
                messages.push(assistantMsg);
                recordedForTurn.push(assistantMsg);

                if (roundToolCalls.length === 0) {
                    if (this.hasQueuedAnswers(threadId) && round + 1 < this.maxToolRounds) {
                        continue;
                    }
                    break;
                }

                if (!assistantTurn.toolCalls) {
                    assistantTurn.toolCalls = [];
                }

                for (let tcIdx = 0; tcIdx < roundToolCalls.length; tcIdx += 1) {
                    const tc = roundToolCalls[tcIdx];
                    const record: ToolCallRecord = {
                        id: tc.id,
                        name: tc.name,
                        arguments: tc.arguments,
                        running: true,
                    };
                    assistantTurn.toolCalls = [...assistantTurn.toolCalls, record];
                    this.syncTurnInWindow(threadId, assistantTurn);
                    this.notify();

                    const result = await executeToolCall(toolMap.get(tc.name), tc.name, tc.arguments, execCtx);
                    record.running = false;
                    record.result = result;
                    assistantTurn.toolCalls = assistantTurn.toolCalls.map(item => (
                        item.id === record.id ? { ...record } : item
                    ));
                    this.syncTurnInWindow(threadId, assistantTurn);
                    this.notify();

                    const toolMsg: ProviderMessage = {
                        role: 'tool',
                        toolCallId: tc.id,
                        content: result.text,
                        pictures: result.pictures,
                    };
                    messages.push(toolMsg);
                    recordedForTurn.push(toolMsg);

                    if (abortController.signal.aborted) {
                        for (let rem = tcIdx + 1; rem < roundToolCalls.length; rem += 1) {
                            const cancelledMsg: ProviderMessage = {
                                role: 'tool',
                                toolCallId: roundToolCalls[rem].id,
                                content: 'Cancelled by user.',
                            };
                            messages.push(cancelledMsg);
                            recordedForTurn.push(cancelledMsg);
                        }
                        break;
                    }
                }

                if (abortController.signal.aborted) {
                    break;
                }
                if (round === this.maxToolRounds - 1) {
                    reachedToolRoundLimit = true;
                }
                if (lastMetrics) {
                    assistantTurn.metrics = lastMetrics;
                }
            }

            if (reachedToolRoundLimit) {
                assistantTurn.notice = t('Reached maximum tool rounds ({max}).', { max: this.maxToolRounds });
            }
        } catch (err) {
            if (!abortController.signal.aborted) {
                assistantTurn.error = err instanceof Error ? err.message : String(err);
            }
        } finally {
            assistantTurn.completedAt = Date.now();
            if (recordedForTurn.length > 0) {
                this.turnWireMessages.set(assistantTurn.id, recordedForTurn);
            }
            await this.store.saveTurns(threadId, [assistantTurn]);
            const updatedTurns = [...priorTurns, assistantTurn];
            await this.updateThreadMetaAfterTurns(threadId, updatedTurns, captured.workingFolder);
            this.syncTurnInWindow(threadId, assistantTurn);
            await this.refreshThreads();

            this.notify();
        }
        if (abortController.signal.aborted) {
            return abortController.signal.reason === FOLLOWUP_INTERRUPT ? 'interrupted' : 'stopped';
        }
        return assistantTurn.error ? 'failed' : 'done';
    }

    private isFollowupDue(threadId: string, event: InferenceEvent, requestedAt: number): boolean {
        return this.hasSoonFollowups(threadId) && this.isFollowupPoint({
            event,
            elapsedMs: performance.now() - requestedAt,
            delayMs: this.followupDelayMs,
        });
    }

    private makeToolExecutionContext(
        threadId: string,
        assistantTurn: ChatTurn,
        captured: CapturedRunSettings,
        signal: AbortSignal,
    ): ToolExecutionContext {
        return {
            threadId,
            turnId: assistantTurn.id,
            workingFolder: captured.workingFolder,
            signal,
            workspace: this._workspace,
            openPanelTab: tab => this.openPanelTab(tab, threadId),
            emitHtmlLink: link => {
                const full: HtmlFileLink = { ...link, id: makeId('html') };
                assistantTurn.htmlLinks = [...(assistantTurn.htmlLinks ?? []), full];
                pushPart(assistantTurn, { kind: 'htmlLinks', index: assistantTurn.htmlLinks.length - 1 });
                this.syncTurnInWindow(threadId, assistantTurn);
                this.notify();
                return full;
            },
            emitInlineHtml: (html, title) => {
                const block: InlineHtmlBlock = { id: makeId('ihtml'), html, title };
                assistantTurn.inlineHtml = [...(assistantTurn.inlineHtml ?? []), block];
                pushPart(assistantTurn, { kind: 'inlineHtml', index: assistantTurn.inlineHtml.length - 1 });
                this.syncTurnInWindow(threadId, assistantTurn);
                this.notify();
                return block;
            },
            askUser: input => this.registerQuestion(threadId, assistantTurn, input, signal),
        };
    }

    private registerQuestion(
        threadId: string,
        assistantTurn: ChatTurn,
        input: Omit<QuestionRecord, 'id' | 'createdAt' | 'status'>,
        signal: AbortSignal,
    ): Promise<QuestionRecord> {
        const now = Date.now();
        const record: QuestionRecord = {
            ...input,
            id: makeId('q'),
            createdAt: now,
            status: 'pending',
        };
        assistantTurn.questions = [...(assistantTurn.questions ?? []), record];
        pushPart(assistantTurn, { kind: 'questions', index: assistantTurn.questions.length - 1 });
        this.syncTurnInWindow(threadId, assistantTurn);
        this.notify();
        void this.store.saveTurns(threadId, [assistantTurn]).catch(() => undefined);

        const timeoutDelay = record.expiresAt !== undefined
            ? Math.max(0, record.expiresAt - now)
            : undefined;

        if (record.async) {
            const entry: PendingQuestionEntry = {
                threadId,
                turnId: assistantTurn.id,
                record,
                async: true,
            };
            if (timeoutDelay !== undefined) {
                entry.timer = setTimeout(() => {
                    void this.handleQuestionTimeout(record.id);
                }, timeoutDelay);
            }
            this.pendingQuestions.set(record.id, entry);
            return Promise.resolve({ ...record });
        }

        return new Promise<QuestionRecord>(resolve => {
            if (signal.aborted) {
                record.status = 'cancelled';
                void this.persistQuestionUpdate(threadId, assistantTurn.id, record);
                resolve({ ...record });
                return;
            }

            const entry: PendingQuestionEntry = {
                threadId,
                turnId: assistantTurn.id,
                record,
                async: false,
                resolve,
            };

            const onAbort = () => {
                if (record.status !== 'pending') {
                    return;
                }
                this.clearQuestionEntry(record.id, entry);
                record.status = 'cancelled';
                void this.persistQuestionUpdate(threadId, assistantTurn.id, record);
                resolve({ ...record });
            };
            signal.addEventListener('abort', onAbort, { once: true });
            entry.cleanupAbort = () => signal.removeEventListener('abort', onAbort);

            if (timeoutDelay !== undefined) {
                entry.timer = setTimeout(() => {
                    void this.handleQuestionTimeout(record.id);
                }, timeoutDelay);
            }

            this.pendingQuestions.set(record.id, entry);
        });
    }

    private async handleQuestionTimeout(questionId: string): Promise<void> {
        const entry = this.pendingQuestions.get(questionId);
        if (!entry || entry.record.status !== 'pending') {
            return;
        }
        this.clearQuestionEntry(questionId, entry);
        entry.record.status = 'timed_out';
        await this.persistQuestionUpdate(entry.threadId, entry.turnId, entry.record);

        if (!entry.async) {
            entry.resolve?.({ ...entry.record });
            return;
        }

        const delivery = formatAsyncQuestionDelivery(entry.record);
        await this.deliverAsyncQuestionOutcome(entry.threadId, delivery);
    }

    private async deliverAsyncQuestionOutcome(threadId: string, deliveryText: string): Promise<void> {
        const meta = await this.store.getThreadMeta(threadId);
        if (!meta) {
            return;
        }
        if (this.isThreadBusy(threadId)) {
            const queue = this.queuedAsyncAnswers.get(threadId) ?? [];
            queue.push(deliveryText);
            this.queuedAsyncAnswers.set(threadId, queue);
            return;
        }

        const captured = { ...this.captureRunSettings(), workingFolder: meta.workingFolder };
        await this.sendOnThread(threadId, [{ text: deliveryText }], captured);
    }

    private async persistQuestionUpdate(
        threadId: string,
        turnId: string,
        updatedRecord: QuestionRecord,
    ): Promise<void> {
        const allTurns = await this.store.loadAllTurns(threadId);
        const storedTurn = allTurns.find(turn => turn.id === turnId);
        if (storedTurn) {
            const existing = storedTurn.questions ?? [];
            const found = existing.some(q => q.id === updatedRecord.id);
            storedTurn.questions = found
                ? existing.map(q => (q.id === updatedRecord.id ? { ...updatedRecord } : q))
                : [...existing, { ...updatedRecord }];
            await this.store.saveTurns(threadId, [storedTurn]);
        }

        if (this._activeThreadId === threadId) {
            this._turns = this._turns.map(turn => {
                if (turn.id !== turnId) {
                    return turn;
                }
                const existing = turn.questions ?? [];
                const questions = existing.map(q => (
                    q.id === updatedRecord.id ? { ...updatedRecord } : q
                ));
                return { ...turn, questions };
            });
            this.notify();
        }
    }

    private async runAutoTitle(threadId: string, userPrompt: string): Promise<void> {
        try {
            const initialMeta = await this.store.getThreadMeta(threadId);
            if (!initialMeta || initialMeta.titleManual) {
                return;
            }

            let rawTitle = '';
            const stream = this._provider.streamChat({
                messages: [
                    { role: 'system', content: AUTO_TITLE_SYSTEM_PROMPT },
                    { role: 'user', content: userPrompt },
                ],
                maxTokens: 32,
            });
            for await (const event of stream) {
                if (event.kind === 'content') {
                    rawTitle += event.text;
                }
            }

            const cleaned = cleanGeneratedTitle(rawTitle);
            if (!cleaned) {
                return;
            }

            const latestMeta = await this.store.getThreadMeta(threadId);
            if (!latestMeta || latestMeta.titleManual) {
                return;
            }
            await this.store.saveThreadMeta({ ...latestMeta, title: cleaned });
            await this.refreshThreads();
            this.notify();
        } catch {
            // Auto-title failures are non-fatal and must never disrupt the active conversation.
        }
    }

    private buildMessagesForTurns(turns: readonly ChatTurn[]): ProviderMessage[] {
        const messages: ProviderMessage[] = [];
        const sys = buildSystemPrompt(this._systemPrompt, this._plugins, this._workspace);
        if (sys.length > 0) {
            messages.push({ role: 'system', content: sys });
        }

        for (const turn of turns) {
            if (turn.role === 'user') {
                messages.push({
                    role: 'user',
                    content: turn.content,
                    pictures: turn.pictures,
                });
                continue;
            }

            const cached = this.turnWireMessages.get(turn.id);
            if (cached && cached.length > 0) {
                messages.push(...cached);
                continue;
            }

            if (turn.toolCalls && turn.toolCalls.length > 0) {
                messages.push({
                    role: 'assistant',
                    content: '',
                    toolCalls: turn.toolCalls.map(tc => ({
                        id: tc.id,
                        name: tc.name,
                        arguments: tc.arguments,
                    })),
                });
                for (const tc of turn.toolCalls) {
                    messages.push({
                        role: 'tool',
                        toolCallId: tc.id,
                        content: tc.result?.text ?? '',
                        pictures: tc.result?.pictures,
                    });
                }
                if (turn.content || turn.reasoning) {
                    messages.push({
                        role: 'assistant',
                        content: turn.content,
                        reasoning: turn.reasoning,
                    });
                }
            } else {
                messages.push({
                    role: 'assistant',
                    content: turn.content,
                    reasoning: turn.reasoning,
                });
            }
        }
        return messages;
    }

    private drainQueuedAnswersInto(
        threadId: string,
        messages: ProviderMessage[],
        recordedForTurn: ProviderMessage[],
    ): void {
        const queued = this.queuedAsyncAnswers.get(threadId);
        if (!queued || queued.length === 0) {
            return;
        }
        this.queuedAsyncAnswers.delete(threadId);
        const msg: ProviderMessage = {
            role: 'user',
            content: queued.join('\n\n'),
        };
        messages.push(msg);
        recordedForTurn.push(msg);
    }

    private hasQueuedAnswers(threadId: string): boolean {
        const queued = this.queuedAsyncAnswers.get(threadId);
        return Boolean(queued && queued.length > 0);
    }

    private getToolSpecs(): ProviderToolSpec[] {
        const specs: ProviderToolSpec[] = [];
        for (const plugin of this._plugins) {
            for (const tool of plugin.tools) {
                specs.push({
                    name: tool.name,
                    description: tool.description,
                    parameters: tool.parameters,
                });
            }
        }
        return specs;
    }

    private getToolMap(): Map<string, ToolDefinition> {
        const map = new Map<string, ToolDefinition>();
        for (const plugin of this._plugins) {
            for (const tool of plugin.tools) {
                map.set(tool.name, tool);
            }
        }
        return map;
    }

    private async updateThreadMetaAfterTurns(
        threadId: string,
        turns: readonly ChatTurn[],
        workingFolder: string | undefined,
    ): Promise<void> {
        const meta = await this.store.getThreadMeta(threadId);
        if (!meta) {
            return;
        }
        await this.store.saveThreadMeta({
            ...meta,
            updatedAt: Date.now(),
            turnCount: turns.length,
            preview: derivePreviewFromTurns(turns),
            usedFolders: [...new Set([
                ...(meta.usedFolders ?? []),
                ...turns.flatMap(turn => turn.workingFolder ? [turn.workingFolder] : []),
                ...(workingFolder ? [workingFolder] : []),
            ])],
        });
    }

    private syncTurnInWindow(threadId: string, turn: ChatTurn): void {
        if (this._activeThreadId !== threadId) {
            return;
        }
        const idx = this._turns.findIndex(item => item.id === turn.id);
        if (idx === -1) {
            this._turns = [...this._turns, { ...turn }];
        } else {
            const next = [...this._turns];
            next[idx] = { ...turn };
            this._turns = next;
        }
    }

    private async refreshThreads(): Promise<void> {
        this._threads = await this.store.listThreads({ includeArchived: this._showArchived });
    }

    private async persistActiveAnnotations(): Promise<void> {
        if (!this._activeThreadId) {
            return;
        }
        await this.saveAnnotations(this._activeThreadId, this._annotations);
    }

    private async loadAnnotations(id: string): Promise<ThreadAnnotations> {
        await this.annotationWrites.get(id)?.catch(() => undefined);
        return this.store.loadAnnotations(id);
    }

    private async saveAnnotations(id: string, annotations: ThreadAnnotations): Promise<void> {
        const previous = this.annotationWrites.get(id);
        const write = previous
            ? previous.catch(() => undefined).then(() => this.store.saveAnnotations(id, annotations))
            : this.store.saveAnnotations(id, annotations);
        this.annotationWrites.set(id, write);
        try {
            await write;
        } finally {
            if (this.annotationWrites.get(id) === write) {
                this.annotationWrites.delete(id);
            }
        }
    }

    private resetActiveThreadState(): void {
        this.selectSeq += 1;
        this._activeThreadId = undefined;
        this.loadDraftIntoComposer(NEW_CONVERSATION_KEY);
        this._turns = [];
        this._windowStartIndex = 0;
        this._hasEarlierTurns = false;
        this._totalTurns = 0;
        this._annotations = makeEmptyAnnotations();
        this._contextUsage = { usedTokens: 0, maxTokens: this.getMaxContext() };
    }

    private getMaxContext(): number | undefined {
        return this._provider.getCapabilities?.().maxContext;
    }

    private clearQuestionEntry(questionId: string, entry: PendingQuestionEntry): void {
        this.pendingQuestions.delete(questionId);
        if (entry.timer !== undefined) {
            clearTimeout(entry.timer);
            entry.timer = undefined;
        }
        entry.cleanupAbort?.();
        entry.cleanupAbort = undefined;
    }

    private cancelQuestionsForTurns(turnIds: ReadonlySet<string>): void {
        for (const [id, entry] of [...this.pendingQuestions.entries()]) {
            if (!turnIds.has(entry.turnId)) {
                continue;
            }
            this.clearQuestionEntry(id, entry);
            entry.record.status = 'cancelled';
            entry.resolve?.({ ...entry.record });
        }
    }
}

/** Default `isFollowupPoint`: once the response is `delayMs` old, a finished thought or a newline
 *  in the reply. */
export function isDefaultFollowupPoint(ctx: FollowupPointContext): boolean {
    const { event } = ctx;
    return ctx.elapsedMs >= ctx.delayMs
        && (event.kind === 'reasoning_end' || (event.kind === 'content' && event.text.includes('\n')));
}

function moveEntry<T>(map: Map<string, T>, from: string, to: string): void {
    const entry = map.get(from);
    if (entry !== undefined) {
        map.set(to, entry);
        map.delete(from);
    }
}

function recordTextPart(turn: ChatTurn, kind: 'content' | 'reasoning', length: number): void {
    const end = turn[kind]?.length ?? 0;
    const last = turn.parts?.at(-1);
    if (last?.kind === kind) {
        last.end = end;
    } else {
        pushPart(turn, { kind, start: end - length, end });
    }
}

function pushPart(turn: ChatTurn, part: TurnPart): void {
    turn.parts?.push({ ...part, at: Date.now() });
}

async function executeToolCall(
    tool: ToolDefinition | undefined,
    name: string,
    args: Record<string, unknown>,
    ctx: ToolExecutionContext,
): Promise<ToolCallResult> {
    if (!tool) {
        return { ok: false, text: `Unknown tool: ${name}` };
    }
    const t0 = performance.now();
    try {
        const res = await tool.execute(args, ctx);
        const ms = res.ms ?? Math.max(0, Math.round(performance.now() - t0));
        return { ...res, ms };
    } catch (err) {
        const ms = Math.max(0, Math.round(performance.now() - t0));
        return {
            ok: false,
            text: err instanceof Error ? err.message : String(err),
            ms,
        };
    }
}

function makeAssistantWireMessage(
    content: string,
    reasoning: string,
    toolCalls: { id: string; name: string; arguments: Record<string, unknown> }[],
): ProviderMessage {
    const msg: ProviderMessage = { role: 'assistant', content };
    if (reasoning.length > 0) {
        msg.reasoning = reasoning;
    }
    if (toolCalls.length > 0) {
        msg.toolCalls = toolCalls;
    }
    return msg;
}

function formatAsyncQuestionDelivery(record: QuestionRecord): string {
    if (record.status === 'timed_out') {
        return `[Question "${record.question}" timed out without an answer]`;
    }
    const parts: string[] = [];
    if (record.selectedOptions && record.selectedOptions.length > 0) {
        parts.push(record.selectedOptions.join(', '));
    }
    if (record.answer && record.answer.trim().length > 0) {
        parts.push(record.answer.trim());
    }
    const response = parts.join(' — ') || '(empty)';
    return `[User answered question "${record.question}"]: ${response}`;
}

function resolveInitialAutoTitle(
    mode: 'auto' | boolean | undefined,
    provider: InferenceProvider,
): boolean {
    if (typeof mode === 'boolean') {
        return mode;
    }
    const maxConcurrency = provider.getCapabilities?.().maxConcurrency ?? 1;
    return maxConcurrency > 1;
}

function findFirstWorkspace(plugins: readonly ToolPlugin[]): WorkspaceAdapter | undefined {
    for (const plugin of plugins) {
        if (plugin.workspace) {
            return plugin.workspace;
        }
    }
    return undefined;
}

function buildRecentFolders(
    initial: string | undefined,
    existing: readonly string[] | undefined,
): string[] {
    const result: string[] = [];
    if (initial && initial.trim().length > 0) {
        result.push(initial);
    }
    if (existing) {
        for (const folder of existing) {
            if (folder && !result.includes(folder)) {
                result.push(folder);
            }
        }
    }
    return result.slice(0, MAX_RECENT_FOLDERS);
}

function deriveContextUsage(turns: readonly ChatTurn[], maxContext: number | undefined): ContextUsage {
    for (let i = turns.length - 1; i >= 0; i -= 1) {
        const metrics = turns[i].metrics;
        if (metrics && (metrics.promptTokens !== undefined || metrics.outputTokens !== undefined)) {
            return deriveContextUsageFromMetrics(metrics, maxContext, 0);
        }
    }
    return { usedTokens: 0, maxTokens: maxContext };
}

function deriveContextUsageFromMetrics(
    metrics: TurnMetrics,
    maxContext: number | undefined,
    fallbackUsed: number,
): ContextUsage {
    const hasTokens = metrics.promptTokens !== undefined || metrics.outputTokens !== undefined;
    const usedTokens = hasTokens
        ? (metrics.promptTokens ?? 0) + (metrics.outputTokens ?? 0)
        : fallbackUsed;
    return { usedTokens, maxTokens: maxContext };
}

function cleanGeneratedTitle(raw: string): string {
    const firstLine = raw
        .split(/\r?\n/)
        .map(line => line.trim())
        .find(line => line.length > 0);
    if (!firstLine) {
        return '';
    }
    const unquoted = firstLine.replace(/^["'`]+|["'`]+$/g, '').trim();
    return unquoted.length > 80 ? `${unquoted.slice(0, 80).trim()}…` : unquoted;
}

let idCounter = 0;

function makeId(prefix: string): string {
    idCounter += 1;
    const rand = Math.random().toString(36).slice(2, 8);
    return `${prefix}_${Date.now().toString(36)}_${idCounter}_${rand}`;
}

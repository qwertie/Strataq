import { FollowupInterrupt, makeApiHarness } from '../harnesses/api-harness.js';
import { t } from '../i18n.js';
import { WatchableBase } from '../reactivity.js';
import { makeIndexedDBStore } from '../store/indexeddb-store.js';
import { derivePreviewFromTurns, makeEmptyAnnotations, makeMemoryStore } from '../store/memory-store.js';
import type {
    AgentEvent,
    AgentHarness,
    AgentSession,
    BlockAnnotation,
    ChatTurn,
    ContextUsage,
    EffortLevel,
    HtmlFileLink,
    ImageAttachment,
    InferenceProvider,
    InlineHtmlBlock,
    MarginNote,
    ModelInfo,
    PanelTab,
    ProviderCapabilities,
    QuestionRecord,
    SystemPromptConfig,
    ThreadAnnotations,
    ThreadMeta,
    ThreadSearchHit,
    ThreadStore,
    ToolExecutionContext,
    SubagentRecord,
    SubagentStatus,
    ToolPlugin,
    TurnMetrics,
    TurnPart,
    WorkspaceAdapter,
} from '../types.js';
import { buildSystemPrompt } from './system-prompt.js';

const DEFAULT_WINDOW_SIZE = 20;
const NEW_CONVERSATION_KEY = '__new__';
const DEFAULT_DRAFT_STORAGE_KEY = 'arc.drafts';
const DEFAULT_FOLLOWUP_DELAY_MS = 10_000;
const NO_FOLLOWUPS: readonly FollowupEntry[] = [];
/** Abort reasons, which harnesses pass on to the agent (e.g. for tools that didn't run). */
const FOLLOWUP_INTERRUPT = new FollowupInterrupt('the user interrupted to send a new message');
const USER_STOP = new Error('the user stopped the agent');
const AUTO_TITLE_SYSTEM_PROMPT =
    'Generate a concise 3-6 word title for this conversation. Output only the title without quotes.';

/** Configuration options for `ChatController`. */
export interface ChatControllerOptions {
    /** Run the agent turns; the user can switch between their models, even mid-conversation. The
     *  first is the default. Required unless `provider` is given. */
    harnesses?: readonly AgentHarness[];
    /** Shorthand for `harnesses: [makeApiHarness(provider, { maxToolRounds })]`. */
    provider?: InferenceProvider;
    store?: ThreadStore;
    plugins?: readonly ToolPlugin[];
    systemPrompt?: SystemPromptConfig;
    /** Initial value of `autoTitleEnabled` (default `true`); `'auto'` enables it only when
     *  `harness.getCapabilities().maxConcurrency > 1`. */
    autoTitle?: 'auto' | boolean;
    /** Initial value of `groupByFolder`. */
    groupByFolder?: boolean;
    windowSize?: number;
    /** Passed to `makeApiHarness` along with `provider`. */
    maxToolRounds?: number;
    initialWorkingFolder?: string;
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

/** A model offered by one of the controller's harnesses. */
export interface HarnessModel extends ModelInfo {
    harnessId: string;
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
    event: AgentEvent;
    /** Milliseconds since the current step of the turn began. */
    elapsedMs: number;
    /** `ChatControllerOptions.followupDelayMs`. */
    delayMs: number;
}

/** Optional per-prompt overrides accepted by `ChatController.send`. */
export interface SendOverrides {
    /** `AgentHarness.id` of the harness to run the prompt with. */
    harness?: string;
    model?: string;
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
    harness?: string;
    model?: string;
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
    private readonly defaultTemperature: number | undefined;
    private readonly defaultMaxTokens: number | undefined;
    private readonly draftStorageKey: string | false;
    private readonly followupDelayMs: number;
    private readonly isFollowupPoint: (ctx: FollowupPointContext) => boolean;

    private readonly _harnesses: readonly AgentHarness[];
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
    /** Runs the user stopped, which may have been aborted earlier by an Interrupt. */
    private readonly stoppedRuns = new WeakSet<AbortController>();
    private readonly annotationWrites = new Map<string, Promise<void>>();
    private readonly liveTurns = new Map<string, ChatTurn>();
    private _models: readonly HarnessModel[] = [];
    private _harnessId: string;
    private _model: string | undefined;
    private _effort: EffortLevel | undefined;
    private readonly initialFolder: string | undefined;
    private _workingFolder: string | undefined;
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
    private readonly sessions = new Map<string, AgentSession>();
    private readonly pendingQuestions = new Map<string, PendingQuestionEntry>();
    private readonly followupQueues = new Map<string, readonly FollowupEntry[]>();
    private readonly drafts = new Map<string, { text: string; pictures: ImageAttachment[] }>();
    private preferNewOnInit = false;

    constructor(options: ChatControllerOptions) {
        super();
        this._harnesses = resolveHarnesses(options);
        this._harnessId = this._harnesses[0].id;
        this._plugins = options.plugins ? [...options.plugins] : [];
        this._systemPrompt = options.systemPrompt;
        this._workspace = findFirstWorkspace(this._plugins);
        this.store = options.store ?? (typeof indexedDB !== 'undefined' ? makeIndexedDBStore() : makeMemoryStore());
        this.windowSize = options.windowSize ?? DEFAULT_WINDOW_SIZE;
        this.defaultTemperature = options.temperature;
        this.defaultMaxTokens = options.maxTokens;
        this.draftStorageKey = options.draftStorageKey ?? DEFAULT_DRAFT_STORAGE_KEY;
        this.followupDelayMs = options.followupDelayMs ?? DEFAULT_FOLLOWUP_DELAY_MS;
        this.isFollowupPoint = options.isFollowupPoint ?? isDefaultFollowupPoint;
        this._followupMode = options.followupMode ?? 'queue';
        this.initialFolder = options.initialWorkingFolder;
        this._workingFolder = this.initialFolder;
        this._autoTitleEnabled = resolveInitialAutoTitle(options.autoTitle, this._harnesses[0]);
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

    /** Models the harnesses offer (empty until `init` lists them, or if they list none). */
    get models(): readonly HarnessModel[] {
        return this._models;
    }

    /** The harnesses the user can choose from (`ChatControllerOptions.harnesses`). */
    get harnesses(): readonly AgentHarness[] {
        return this._harnesses;
    }

    /** The harness that runs the next prompt. */
    get harness(): AgentHarness {
        return this.findHarness(this._harnessId);
    }

    /** The chosen model, or else the harness's default model (if it lists any). */
    get model(): string | undefined {
        return this._model ?? this.findDefaultModel(this._harnessId);
    }

    /** The `ModelInfo` of `model`. */
    get modelInfo(): HarnessModel | undefined {
        return this._models.find(model => model.harnessId === this._harnessId && model.id === this.model);
    }

    /** Capabilities of the harness, overridden by those of the chosen model. */
    get capabilities(): ProviderCapabilities {
        return { ...this.harness.getCapabilities?.(), ...this.modelInfo?.capabilities };
    }

    get effort(): EffortLevel | undefined {
        return this._effort;
    }

    get workingFolder(): string | undefined {
        return this._workingFolder;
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

    get plugins(): readonly ToolPlugin[] {
        return this._plugins;
    }

    get systemPrompt(): SystemPromptConfig | undefined {
        return this._systemPrompt;
    }

    /** Loads persisted threads and activates the unsent new-conversation draft (if active) or latest thread. */
    async init(): Promise<void> {
        const models = Promise.all(this._harnesses.map(async harness => {
            const listed = await harness.listModels?.().catch(() => []) ?? [];
            return listed.map(model => ({ ...model, harnessId: harness.id }));
        }));
        await this.refreshThreads();
        this._models = (await models).flat();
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
        if (meta.harness && this._harnesses.some(harness => harness.id === meta.harness)) {
            this._harnessId = meta.harness;
            this._model = meta.model;
            this._effort = meta.effort;
        }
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

    /** Aborts generation in the selected conversation and its subagents, leaving queued follow-ups
     *  unsent. */
    stop(): void {
        const run = this.runs.get(this.currentDraftKey());
        if (run) {
            this.stoppedRuns.add(run);
            run.abort(USER_STOP);
            // A run that an Interrupt already aborted spared its subagents
            for (const agentId of this.findRunningSubagents()) {
                this.stopAgent(agentId);
            }
        }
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
        this.cancelQuestionsForTurns(new Set(allTurns.map(turn => turn.id)));
        for (const harness of this._harnesses) {
            const key = makeSessionKey(id, harness.id);
            void this.sessions.get(key)?.close?.();
            this.sessions.delete(key);
        }
        this.panels.delete(id);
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

    /** Sets the harness and model for future prompts (`undefined` for the harness's default model),
     *  resetting the effort level if the model doesn't accept it. */
    setModel(model: string | undefined, harnessId = this._harnessId): void {
        this.findHarness(harnessId);
        this._harnessId = harnessId;
        this._model = model;
        if (this._effort && this.modelInfo?.efforts && !this.modelInfo.efforts.includes(this._effort)) {
            this._effort = undefined;
        }
        this._contextUsage = { ...this._contextUsage, maxTokens: this.getMaxContext() };
        this.notify();
    }

    /** Number of subagents running in the selected conversation, which `stop` also stops. */
    get runningSubagents(): number {
        return this.findRunningSubagents().length;
    }

    /** Stops one running subagent (`SubagentRecord.id`) in the selected conversation. */
    stopAgent(agentId: string): void {
        const threadId = this._activeThreadId;
        if (threadId) {
            for (const harness of this._harnesses) {
                this.sessions.get(makeSessionKey(threadId, harness.id))?.stopAgent?.(agentId);
            }
        }
    }

    /** Sets the default effort level for future prompts. */
    setEffort(effort: EffortLevel | undefined): void {
        this._effort = effort;
        this.notify();
    }

    /** Lists distinct folders from the current and historical turns of all surviving threads. */
    async listWorkingFolders(): Promise<string[]> {
        const threads = await this.store.listThreads({ includeArchived: true });
        const folders = new Set([this._workingFolder, this.initialFolder]);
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

    /** Sets the working folder for future prompts. */
    setWorkingFolder(folder: string | undefined): void {
        this._workingFolder = folder;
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
        const harness = overrides?.harness ?? this._harnessId;
        const isChosenHarness = harness === this._harnessId;
        return {
            harness,
            model: overrides?.model ?? (isChosenHarness ? this.model : this.findDefaultModel(harness)),
            effort: overrides?.effort ?? (isChosenHarness ? this._effort : undefined),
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
            run.abort(USER_STOP);
        }
        for (const [id, entry] of [...this.pendingQuestions.entries()]) {
            this.clearQuestionEntry(id, entry);
            if (entry.record.status === 'pending') {
                entry.record.status = 'cancelled';
                entry.resolve?.({ ...entry.record });
            }
        }
        await Promise.allSettled(this.annotationWrites.values());
        await Promise.allSettled([...this.sessions.values()].map(session => session.close?.()));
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
            harness: captured.harness,
            model: captured.model,
            effort: captured.effort,
            workingFolder: captured.workingFolder,
            createdAt: Date.now(),
        }));
        const allTurns = [...existingTurns, ...userTurns];
        await this.store.saveTurns(threadId, userTurns);
        await this.updateThreadMetaAfterTurns(threadId, allTurns, captured);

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
            harness: captured.harness,
            model: captured.model,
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

        let stepStartedAt = performance.now();
        let isNewStep = false;
        try {
            const events = this.getSession(threadId, captured.harness).run({
                history: priorTurns,
                model: captured.model,
                effort: captured.effort,
                temperature: captured.temperature,
                maxTokens: captured.maxTokens,
                context: this.makeToolExecutionContext(threadId, assistantTurn, captured, abortController.signal),
            });
            for await (const event of events) {
                if (event.agentId !== undefined) {
                    applySubagentEvent(assistantTurn, event.agentId, event);
                    this.syncTurnInWindow(threadId, assistantTurn);
                    this.notify();
                    continue;
                }
                if (event.kind === 'step_end') {
                    stepStartedAt = performance.now();
                    isNewStep = true;
                    if (this.hasSoonFollowups(threadId)) {
                        abortController.abort(FOLLOWUP_INTERRUPT);
                    }
                    continue;
                }
                if (event.kind === 'content') {
                    if (isNewStep && assistantTurn.content.length > 0) {
                        assistantTurn.content += '\n\n';
                    }
                    isNewStep = false;
                }
                applyAgentEvent(assistantTurn, event);
                if (event.kind === 'metrics' && this._activeThreadId === threadId) {
                    this._contextUsage = deriveContextUsageFromMetrics(
                        event.metrics,
                        this.getMaxContext(),
                        this._contextUsage.usedTokens,
                    );
                }
                this.syncTurnInWindow(threadId, assistantTurn);
                this.notify();
                // Tools of a step always finish; a Send soon message waits for `step_end`.
                if (event.kind !== 'tool_end' && this.isFollowupDue(threadId, event, stepStartedAt)) {
                    abortController.abort(FOLLOWUP_INTERRUPT);
                }
            }
        } catch (err) {
            if (!abortController.signal.aborted) {
                assistantTurn.error = err instanceof Error ? err.message : String(err);
            }
        } finally {
            assistantTurn.completedAt = Date.now();
            stopSubagents(assistantTurn);
            finishRunningTools(assistantTurn);
            await this.store.saveTurns(threadId, [assistantTurn]);
            const updatedTurns = [...priorTurns, assistantTurn];
            await this.updateThreadMetaAfterTurns(threadId, updatedTurns, captured);
            this.syncTurnInWindow(threadId, assistantTurn);
            await this.refreshThreads();

            this.notify();
        }
        if (abortController.signal.aborted) {
            const isInterrupt = abortController.signal.reason === FOLLOWUP_INTERRUPT;
            return isInterrupt && !this.stoppedRuns.has(abortController) ? 'interrupted' : 'stopped';
        }
        return assistantTurn.error ? 'failed' : 'done';
    }

    /** Gets the session of `threadId` in the harness `harnessId`, opening it on first use. */
    private getSession(threadId: string, harnessId = this._harnessId): AgentSession {
        const key = makeSessionKey(threadId, harnessId);
        let session = this.sessions.get(key);
        if (!session) {
            session = this.findHarness(harnessId).openSession({
                threadId,
                systemPrompt: buildSystemPrompt(this._systemPrompt, this._plugins, this._workspace),
                tools: this._plugins.flatMap(plugin => plugin.tools),
            });
            this.sessions.set(key, session);
        }
        return session;
    }

    private findRunningSubagents(): string[] {
        const live = this._activeThreadId === undefined ? undefined : this.liveTurns.get(this._activeThreadId);
        return (live?.toolCalls ?? []).flatMap(call => (call.agent?.status === 'running' ? [call.agent.id] : []));
    }

    private findDefaultModel(harnessId: string): string | undefined {
        const listed = this._models.filter(model => model.harnessId === harnessId);
        return (listed.find(model => model.isDefault) ?? listed[0])?.id;
    }

    private findHarness(id: string): AgentHarness {
        const harness = this._harnesses.find(item => item.id === id);
        if (!harness) {
            throw new Error(`No harness has the id '${id}'.`);
        }
        return harness;
    }

    private isFollowupDue(threadId: string, event: AgentEvent, stepStartedAt: number): boolean {
        return this.hasSoonFollowups(threadId) && this.isFollowupPoint({
            event,
            elapsedMs: performance.now() - stepStartedAt,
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
            askUser: (input, questionSignal) => this.registerQuestion(threadId, assistantTurn, input,
                questionSignal ?? signal),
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

    /** Sends the outcome of a non-blocking question as a user message, as Send soon does when
     *  the agent is busy. */
    private async deliverAsyncQuestionOutcome(threadId: string, deliveryText: string): Promise<void> {
        const meta = await this.store.getThreadMeta(threadId);
        if (!meta) {
            return;
        }
        // Answer with the thread's own settings, not those of the selected conversation
        const threadSettings = meta.harness ? { harness: meta.harness, model: meta.model, effort: meta.effort } : {};
        const captured = { ...this.captureRunSettings(), ...threadSettings, workingFolder: meta.workingFolder };
        if (this.isThreadBusy(threadId)) {
            const followup: FollowupEntry = { id: makeId('followup'), text: deliveryText, soon: true, captured };
            this.setFollowups(threadId, [...this.getFollowups(threadId), followup]);
            return;
        }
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

            const harness = [this.harness, ...this._harnesses].find(item => item.generateText);
            const rawTitle = await harness?.generateText?.({
                system: AUTO_TITLE_SYSTEM_PROMPT,
                prompt: userPrompt,
                maxTokens: 32,
            });
            const cleaned = cleanGeneratedTitle(rawTitle ?? '');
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

    private async updateThreadMetaAfterTurns(
        threadId: string,
        turns: readonly ChatTurn[],
        { harness, model, effort, workingFolder }: CapturedRunSettings,
    ): Promise<void> {
        const meta = await this.store.getThreadMeta(threadId);
        if (!meta) {
            return;
        }
        await this.store.saveThreadMeta({
            ...meta,
            harness,
            model,
            effort,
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
        return this.capabilities.maxContext;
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

/** Records an event of the main agent on its `turn`. */
function applyAgentEvent(turn: ChatTurn, event: AgentEvent): void {
    if (event.kind === 'content' || event.kind === 'reasoning') {
        const kind = event.kind === 'content' ? 'content' : 'reasoning';
        turn[kind] = (turn[kind] ?? '') + event.text;
        recordTextPart(turn, kind, event.text.length);
    } else if (event.kind === 'tool_start') {
        const { id, name, arguments: args } = event;
        turn.toolCalls = [...(turn.toolCalls ?? []), { id, name, arguments: args, running: true }];
        pushPart(turn, { kind: 'toolCalls', index: turn.toolCalls.length - 1 });
    } else if (event.kind === 'tool_end') {
        turn.toolCalls = turn.toolCalls?.map(item => (
            item.id === event.id ? { ...item, running: false, result: event.result } : item
        ));
    } else if (event.kind === 'tool_discard') {
        removeToolCall(turn, event.id);
    } else if (event.kind === 'metrics') {
        turn.metrics = event.metrics;
    } else if (event.kind === 'notice') {
        turn.notice = event.text;
    }
}

/** Records an event of the subagent `agentId` under the tool call in `turn` that started it. */
function applySubagentEvent(turn: ChatTurn, agentId: string, event: AgentEvent): void {
    if (event.kind === 'agent_start') {
        const { name, model } = event;
        const agentTurn: ChatTurn = { id: agentId, role: 'assistant', parts: [], content: '', createdAt: Date.now() };
        turn.toolCalls = turn.toolCalls?.map(call => (call.id === event.parentToolCallId
            ? { ...call, agent: { id: agentId, name, model, status: 'running', turn: agentTurn } }
            : call));
    } else if (event.kind === 'agent_end') {
        updateSubagents(turn, agent => agent.id === agentId, agent => finishSubagent(agent, event.status));
    } else if (event.kind !== 'step_end') {
        updateSubagents(turn, agent => agent.id === agentId, agent => {
            const agentTurn = { ...agent.turn };
            applyAgentEvent(agentTurn, event);
            return { ...agent, turn: agentTurn };
        });
    }
}

/** Marks the subagents of `turn` that are still running as stopped. */
function stopSubagents(turn: ChatTurn): void {
    updateSubagents(turn, agent => agent.status === 'running', agent => finishSubagent(agent, 'stopped'));
}

function finishSubagent(agent: SubagentRecord, status: SubagentStatus): SubagentRecord {
    const turn = { ...agent.turn, completedAt: Date.now() };
    finishRunningTools(turn);
    return { ...agent, status, turn };
}

/** Ends the tool calls of a finished `turn` that never reported a result. */
function finishRunningTools(turn: ChatTurn): void {
    turn.toolCalls = turn.toolCalls?.map(call => (call.running
        ? { ...call, running: false, result: call.result ?? { ok: false, text: t('Ended without a result.') } }
        : call));
}

function updateSubagents(
    turn: ChatTurn,
    matches: (agent: SubagentRecord) => boolean,
    update: (agent: SubagentRecord) => SubagentRecord,
): void {
    turn.toolCalls = turn.toolCalls?.map(call => (call.agent && matches(call.agent)
        ? { ...call, agent: update(call.agent) }
        : call));
}

function pushPart(turn: ChatTurn, part: TurnPart): void {
    turn.parts?.push({ ...part, at: Date.now() });
}

function removeToolCall(turn: ChatTurn, id: string): void {
    const index = turn.toolCalls?.findIndex(call => call.id === id) ?? -1;
    if (index < 0) {
        return;
    }
    turn.toolCalls = turn.toolCalls?.filter(call => call.id !== id);
    turn.parts = turn.parts
        ?.filter(part => part.kind !== 'toolCalls' || part.index !== index)
        .map(part => (part.kind === 'toolCalls' && part.index > index ? { ...part, index: part.index - 1 } : part));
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

function resolveHarnesses(options: ChatControllerOptions): readonly AgentHarness[] {
    const harnesses = options.provider
        ? [makeApiHarness(options.provider, { maxToolRounds: options.maxToolRounds }), ...options.harnesses ?? []]
        : options.harnesses ?? [];
    if (harnesses.length === 0) {
        throw new Error('ChatController requires harnesses or a provider.');
    }
    if (new Set(harnesses.map(harness => harness.id)).size < harnesses.length) {
        throw new Error('ChatController harnesses need distinct ids.');
    }
    return harnesses;
}

function makeSessionKey(threadId: string, harnessId: string): string {
    return `${harnessId}\n${threadId}`;
}

function resolveInitialAutoTitle(
    mode: 'auto' | boolean = true,
    harness: AgentHarness,
): boolean {
    if (typeof mode === 'boolean') {
        return mode;
    }
    const maxConcurrency = harness.getCapabilities?.().maxConcurrency ?? 1;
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

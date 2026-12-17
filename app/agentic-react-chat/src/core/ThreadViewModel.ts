import { t } from '../i18n.js';
import { makeReactiveState } from '../reactivity.js';
import { makeEmptyAnnotations } from '../store/memory-store.js';
import type {
    AgentHarness, BlockAnnotation, ChatTurn, ContextUsage, EffortLevel, ImageAttachment, MarginNote, Pane,
    ProviderCapabilities, QueuedFollowup, RunSettings, ThreadAnnotations, ThreadMeta, ThreadStatus,
} from '../types.js';
import type { ActiveConversation } from './ActiveConversation.js';
import type { ArcViewModel } from './ArcViewModel.js';
import type { HarnessModel } from './ModelCatalog.js';
import { makeTerminalPane } from './panes.js';
import { ThreadPanes } from './ThreadPanes.js';
import { findContextTokens, getWithTurn, makeId } from './turn-recording.js';

/** The `ThreadMeta.type` of conversations that don't say. */
export const DEFAULT_THREAD_TYPE = 'chat';
const PROMPT_TITLE_LENGTH = 50;
const NO_FOLLOWUPS: readonly QueuedFollowup[] = [];

/** Optional per-prompt overrides accepted by `ThreadViewModel.send`. */
export type SendOverrides = Partial<RunSettings>;

/** What one conversation shows: a window of its turns, its unsent prompt, annotations, panes, and
 *  the harness, model, effort and folder its next prompt runs with. Its agent's work is done by
 *  an `ActiveConversation` (`conversation`). `ArcViewModel.getThread` makes one per conversation
 *  on first use and keeps it; it loads its turns on `load`. */
export class ThreadViewModel {
    readonly panes: ThreadPanes;
    protected readonly state: ThreadState;
    /** What `openTerminal` types into new terminals, by pane id. */
    private readonly terminalInputs = new Map<string, string>();
    private loading: Promise<void> | undefined;
    private isDraftEdited = false;

    readonly vm: ArcViewModel;
    readonly id: string;

    constructor(vm: ArcViewModel, id: string) {
        this.vm = vm;
        this.id = id;
        this.state = makeThreadState(vm, vm.catalog.getMeta(id));
        this.panes = new ThreadPanes(pane => this.endPane(pane));
    }

    // ---- Metadata ----

    /** The conversation's stored metadata (`undefined` once it is deleted). */
    get meta(): ThreadMeta | undefined {
        return this.vm.catalog.getMeta(this.id);
    }

    /** Picks the view that shows the conversation (`ThreadMeta.type`, default `'chat'`). */
    get type(): string {
        return this.meta?.type ?? DEFAULT_THREAD_TYPE;
    }

    get title(): string {
        return this.meta?.title ?? '';
    }

    /** Whether this is a subagent's conversation, which only its agent adds to. */
    get isSubagent(): boolean {
        return this.meta?.parentId !== undefined;
    }

    /** The subagents' conversations of this one, oldest first. */
    get subagents(): readonly ThreadMeta[] {
        return this.vm.catalog.getSubagents(this.id);
    }

    /** Number of subagents running in this conversation, which `stop` also stops. */
    get runningSubagents(): number {
        return this.subagents.filter(meta => meta.agent?.status === 'running').length;
    }

    // ---- Transcript ----

    /** The loaded window of turns, ending with the latest. */
    get turns(): readonly ChatTurn[] {
        return this.state.turns;
    }

    get hasEarlierTurns(): boolean {
        return this.state.hasEarlierTurns;
    }

    get totalTurns(): number {
        return this.state.totalTurns;
    }

    /** Whether `load` has finished. */
    get isLoaded(): boolean {
        return this.state.isLoaded;
    }

    /** The annotations and margin notes, stored out-of-band from the turns. */
    get annotations(): ThreadAnnotations {
        return this.state.annotations;
    }

    /** Loads the latest turns and the annotations (once). */
    load(): Promise<void> {
        this.loading ??= this.loadCore().catch(error => {
            // A later call tries again
            this.loading = undefined;
            throw error;
        });
        return this.loading;
    }

    /** Prepends the next earlier page of turns to the window. */
    async loadEarlierTurns(): Promise<void> {
        if (!this.state.hasEarlierTurns) {
            return;
        }
        const win = await this.vm.catalog.store.loadWindow(this.id, {
            limit: this.vm.windowSize,
            beforeIndex: this.state.windowStart,
        });
        const existingIds = new Set(this.state.turns.map(turn => turn.id));
        this.state.turns = [...win.turns.filter(turn => !existingIds.has(turn.id)), ...this.state.turns];
        this.state.windowStart = win.startIndex;
        this.state.hasEarlierTurns = win.hasEarlier;
        this.state.totalTurns = win.totalTurns;
    }

    /** Puts a copy of `turn` in the window, replacing the turn of the same id or else appending
     *  it. Called by whatever adds or changes turns, e.g. the `TurnRunner`. */
    syncTurn(turn: ChatTurn): void {
        const isNew = !this.state.turns.some(item => item.id === turn.id);
        this.state.turns = getWithTurn(this.state.turns, turn);
        if (isNew) {
            this.state.totalTurns += 1;
        }
    }

    /** Replaces the turn `turnId` of the window (if loaded) with `update(turn)`. */
    updateTurn(turnId: string, update: (turn: ChatTurn) => ChatTurn): void {
        this.state.turns = this.state.turns.map(turn => (turn.id === turnId ? update(turn) : turn));
    }

    // ---- The agent's work ----

    /** The agent's work in this conversation, if any is going on. */
    get conversation(): ActiveConversation | undefined {
        return this.vm.findConversation(this.id);
    }

    /** Whether the agent is running. */
    get isBusy(): boolean {
        return !!this.conversation?.isBusy;
    }

    /** What the conversation is doing, e.g. for `ThreadList`. */
    get status(): ThreadStatus | undefined {
        return this.vm.getThreadStatus(this.id);
    }

    /** Messages sent while the agent worked, awaiting delivery. */
    get followups(): readonly QueuedFollowup[] {
        return this.meta?.followups ?? NO_FOLLOWUPS;
    }

    /** Whether `resume` has something to do: follow-ups to deliver, or a run that was cut off
     *  because the app closed. */
    get isResumable(): boolean {
        return !this.isBusy && (this.followups.length > 0 || !!this.meta?.running);
    }

    /** Sends a prompt and runs the agent. While the agent works, queues the prompt as a follow-up
     *  delivered according to `ArcViewModel.followupMode`. Clears the unsent prompt. */
    async send(text: string, pictures?: readonly ImageAttachment[], overrides?: SendOverrides): Promise<void> {
        const pics = pictures && pictures.length > 0 ? [...pictures] : undefined;
        if (!text.trim() && !pics) {
            return;
        }
        const settings = this.captureRunSettings(overrides);
        const conversation = this.vm.getConversation(this.id);
        this.clearDraft();
        if (conversation.isBusy) {
            conversation.queueFollowup(text, pics, settings, this.vm.followupMode);
            return;
        }
        const meta = this.meta;
        const title = makePromptTitle(text);
        if (meta && meta.turnCount === 0 && !meta.titleManual && title) {
            void this.vm.catalog.patch(this.id, { title }).catch(() => undefined);
        }
        await conversation.run([{ text, pictures: pics }], settings);
    }

    /** Delivers the queued follow-ups, or else continues the run that was cut off. */
    async resume(): Promise<void> {
        if (!this.isResumable) {
            return;
        }
        const conversation = this.vm.getConversation(this.id);
        if (this.followups.length > 0) {
            await conversation.deliverFollowups();
        } else {
            await conversation.run([], this.captureRunSettings());
        }
    }

    /** Stops the agent and its running subagents, leaving follow-ups queued. */
    stop(): void {
        this.conversation?.stop();
    }

    /** Stops one running subagent (`SubagentRecord.id`). */
    stopAgent(agentId: string): void {
        this.vm.runner.stopAgent(this.id, agentId);
    }

    /** Runs the agent again after `turnId`, the failed last turn. Replaces the turn if it produced
     *  nothing; otherwise keeps its partial output and continues after it. */
    async retry(turnId: string): Promise<void> {
        const failed = this.state.turns[this.state.turns.length - 1];
        if (this.isBusy || failed?.id !== turnId || !failed.error) {
            return;
        }
        const isEmpty = !failed.content && !failed.reasoning && !failed.toolCalls?.length;
        await this.vm.getConversation(this.id).run([], this.captureRunSettings(), {
            prepare: async () => {
                if (isEmpty) {
                    await this.vm.catalog.store.truncateFrom(this.id, turnId);
                    this.state.turns = this.state.turns.filter(turn => turn.id !== turnId);
                    this.state.totalTurns -= 1;
                }
            },
        });
    }

    /** Removes the turns from `turnId` on and puts the removed prompt back as the unsent prompt. */
    async rewindTo(turnId: string): Promise<void> {
        if (this.isBusy) {
            return;
        }
        const store = this.vm.catalog.store;
        const allTurns = await store.loadAllTurns(this.id);
        const index = allTurns.findIndex(turn => turn.id === turnId);
        if (index === -1) {
            return;
        }
        await this.vm.catalog.settleWrites(this.annotationsKey);
        const removed = await store.truncateFrom(this.id, turnId);
        if (!removed) {
            return;
        }
        await this.vm.catalog.patch(this.id, { contextTokens: findContextTokens(allTurns.slice(0, index)) });
        this.vm.findConversation(this.id)?.cancelQuestionsForTurns(new Set(allTurns.slice(index).map(turn => turn.id)));
        const win = await store.loadWindow(this.id, { limit: this.vm.windowSize });
        this.state.turns = win.turns;
        this.state.windowStart = win.startIndex;
        this.state.hasEarlierTurns = win.hasEarlier;
        this.state.totalTurns = win.totalTurns;
        // The store pruned the annotations of the removed turns
        this.state.annotations = await store.loadAnnotations(this.id);
        this.setDraft(removed.content, removed.pictures ?? []);
        await this.vm.catalog.update(this.id, { turnCount: win.totalTurns });
    }

    /** Submits the user's answer to a pending question of the agent. */
    async answerQuestion(questionId: string, answer: string, selectedOptions?: string[]): Promise<void> {
        await this.conversation?.answerQuestion(questionId, answer, selectedOptions);
    }

    /** Marks a queued follow-up for delivery at the next safe point (at once if the agent is
     *  idle), or back to waiting until the agent stops. */
    setFollowupSoon(id: string, soon: boolean): void {
        this.vm.getConversation(this.id).setFollowupSoon(id, soon);
    }

    /** Delivers a queued follow-up at once, cutting short the response or tool calls in progress. */
    interruptWithFollowup(id: string): void {
        this.vm.getConversation(this.id).interruptWithFollowup(id);
    }

    /** Removes a queued follow-up and puts it back in the unsent prompt, before any text there. */
    editFollowup(id: string): void {
        const followup = this.vm.getConversation(this.id).removeFollowup(id);
        this.vm.releaseConversationIfIdle(this.id);
        if (followup) {
            const text = this.state.draftText.trim().length > 0
                ? `${followup.text}\n\n${this.state.draftText}`
                : followup.text;
            this.setDraft(text, [...(followup.pictures ?? []), ...this.state.draftPictures]);
        }
    }

    // ---- Run settings ----

    /** The harness that runs the next prompt. */
    get harness(): AgentHarness {
        return this.vm.models.findHarness(this.state.harnessId);
    }

    /** The chosen model, or else the harness's default model (if it lists any). */
    get model(): string | undefined {
        return this.state.model ?? this.vm.models.getDefaultModel(this.state.harnessId);
    }

    /** The `ModelInfo` of `model`. */
    get modelInfo(): HarnessModel | undefined {
        return this.vm.models.findModelInfo(this.state.harnessId, this.model);
    }

    /** Capabilities of the harness, overridden by those of the chosen model. */
    get capabilities(): ProviderCapabilities {
        return { ...this.harness.getCapabilities?.(), ...this.modelInfo?.capabilities };
    }

    /** The chosen effort level, or else the model's `getDefaultEffort`. */
    get effort(): EffortLevel | undefined {
        return this.state.effort ?? this.vm.models.getDefaultEffort(this.state.harnessId, this.model);
    }

    /** The folder the agent works in. */
    get workingFolder(): string | undefined {
        return this.state.workingFolder;
    }

    /** How full the agent's context window is. */
    get contextUsage(): ContextUsage {
        return {
            usedTokens: findContextTokens(this.state.turns) ?? this.meta?.contextTokens ?? 0,
            maxTokens: this.capabilities.maxContext,
        };
    }

    /** Sets the harness and model for the next prompts (`undefined` for the harness's default model)
     *  and the model's default effort level. */
    setModel(model: string | undefined, harnessId = this.state.harnessId): void {
        this.vm.models.findHarness(harnessId);
        this.state.harnessId = harnessId;
        this.state.model = model;
        this.state.effort = undefined;
        this.saveRunSettings();
    }

    /** Sets the effort level for the next prompts (`undefined`: the model's default). */
    setEffort(effort: EffortLevel | undefined): void {
        this.state.effort = effort;
        this.saveRunSettings();
    }

    /** Sets the working folder for the next prompts. */
    setWorkingFolder(folder: string | undefined): void {
        this.state.workingFolder = folder;
        void this.vm.catalog.patch(this.id, { workingFolder: folder }).catch(() => undefined);
    }

    /** Gets the settings the next prompt runs with, optionally with another harness (whose
     *  default model and effort then apply) or other overrides. */
    captureRunSettings(overrides?: SendOverrides): RunSettings {
        const models = this.vm.models;
        const harness = overrides?.harness ?? this.state.harnessId;
        const isChosenHarness = harness === this.state.harnessId;
        const model = overrides?.model ?? (isChosenHarness ? this.model : models.getDefaultModel(harness));
        const isChosenModel = isChosenHarness && model === this.model;
        return {
            harness,
            model,
            effort: overrides?.effort ?? (isChosenModel ? this.effort : models.getDefaultEffort(harness, model)),
            workingFolder: overrides?.workingFolder ?? this.state.workingFolder,
            temperature: overrides?.temperature ?? this.vm.temperature,
            maxTokens: overrides?.maxTokens ?? this.vm.maxTokens,
        };
    }

    // ---- Unsent prompt ----

    get draftText(): string {
        return this.state.draftText;
    }

    get draftPictures(): readonly ImageAttachment[] {
        return this.state.draftPictures;
    }

    /** Whether the unsent prompt has text or pictures. */
    get hasDraft(): boolean {
        return this.state.draftText.trim().length > 0 || this.state.draftPictures.length > 0;
    }

    setDraftText(text: string): void {
        this.setDraft(text, this.state.draftPictures);
    }

    setDraftPictures(pictures: readonly ImageAttachment[]): void {
        this.setDraft(this.state.draftText, pictures);
    }

    /** Sets the unsent prompt and saves it with the conversation. */
    setDraft(text: string, pictures: readonly ImageAttachment[]): void {
        this.isDraftEdited = true;
        this.state.draftText = text;
        this.state.draftPictures = [...pictures];
        const draft = text.length > 0 || pictures.length > 0 ? { text, pictures: [...pictures] } : undefined;
        this.saveAnnotations({ ...this.state.annotations, draft });
        const draftPreview = draft ? getDraftPreview(draft.text, draft.pictures.length) : undefined;
        if (this.meta && this.meta.draftPreview !== draftPreview) {
            void this.vm.catalog.patch(this.id, { draftPreview }).catch(() => undefined);
        }
    }

    // ---- Annotations ----

    /** Updates the out-of-band styling of a rendered block. */
    setBlockAnnotation(turnId: string, blockKey: string, patch: Partial<BlockAnnotation>): void {
        const key = `${turnId}:${blockKey}`;
        const annotations = this.state.annotations;
        const merged: BlockAnnotation = { ...annotations.blocks[key], ...patch };
        const blocks = { ...annotations.blocks };
        if (merged.collapsed === undefined && !merged.size && !merged.highlight && !merged.wordWrap) {
            delete blocks[key];
        } else {
            blocks[key] = merged;
        }
        this.saveAnnotations({ ...annotations, blocks });
    }

    /** Adds a margin note beside a block. */
    addMarginNote(turnId: string, blockKey: string, text: string): MarginNote {
        const note: MarginNote = { id: makeId('note'), turnId, blockKey, text, createdAt: Date.now() };
        this.saveAnnotations({ ...this.state.annotations, notes: [...this.state.annotations.notes, note] });
        return note;
    }

    updateMarginNote(noteId: string, text: string): void {
        this.changeNotes(notes => notes.map(note => (note.id === noteId ? { ...note, text } : note)));
    }

    deleteMarginNote(noteId: string): void {
        this.changeNotes(notes => notes.filter(note => note.id !== noteId));
    }

    /** Appends a margin note's text to the unsent prompt and marks it as copied. */
    copyNoteToDraft(noteId: string): void {
        const note = this.state.annotations.notes.find(item => item.id === noteId);
        if (note) {
            const text = this.state.draftText.trim().length > 0 ? `${this.state.draftText}\n\n${note.text}` : note.text;
            this.changeNotes(notes => notes.map(item => (item.id === noteId ? { ...item, copiedToChat: true } : item)));
            this.setDraftText(text);
        }
    }

    // ---- Panes ----

    /** Whether the bottom tray (the `'bottom'` panes) is shown. */
    get isBottomTrayOpen(): boolean {
        return this.panes.isOpen('bottom');
    }

    /** Shows or hides the bottom tray. Showing an empty one opens the conversation's terminal in it
     *  (if the view model has `terminals`). */
    setBottomTrayOpen(open: boolean): void {
        if (open && this.panes.getPanes('bottom').length === 0 && this.vm.terminals) {
            this.panes.open(makeTerminalPane(`${this.id}:terminal`, t('Terminal'), this.state.workingFolder, 'bottom'));
        } else {
            this.panes.setOpen('bottom', open);
        }
    }

    /** Opens a new terminal in a pane (whose id names the terminal), and types `input` into it once
     *  it starts, e.g. `"codex login\r"`. */
    openTerminal(title = t('Terminal'), input?: string, placement = 'right'): void {
        const id = makeId('terminal');
        if (input) {
            this.terminalInputs.set(id, input);
        }
        this.panes.open(makeTerminalPane(id, title, this.state.workingFolder, placement));
    }

    /** Gets and forgets what `openTerminal` would type into terminal `id`. */
    takeTerminalInput(id: string): string | undefined {
        const input = this.terminalInputs.get(id);
        this.terminalInputs.delete(id);
        return input;
    }

    /** Ends what this view model keeps running, e.g. its terminals, as the conversation is going
     *  away. */
    dispose(): void {
        const trayId = `${this.id}:terminal`;
        const hasTrayPane = !!this.panes.find(trayId);
        this.panes.closeAll();
        if (!hasTrayPane) {
            // A saved conversation's tray terminal may still run even if this page has never shown it
            this.vm.terminals?.kill(trayId);
        }
    }

    /** The key under which annotation writes are ordered. */
    protected get annotationsKey(): string {
        return `annotations:${this.id}`;
    }

    protected saveAnnotations(annotations: ThreadAnnotations): void {
        this.state.annotations = annotations;
        const catalog = this.vm.catalog;
        // Until they load, only the unsent prompt can change; `loadCore` saves it with them
        if (this.meta && this.state.isLoaded) {
            void catalog.enqueueWrite(this.annotationsKey, () => catalog.store.saveAnnotations(this.id, annotations))
                .catch(() => undefined);
        }
    }

    private async loadCore(): Promise<void> {
        const catalog = this.vm.catalog;
        await catalog.settleWrites(this.annotationsKey);
        const [win, annotations] = await Promise.all([
            catalog.store.loadWindow(this.id, { limit: this.vm.windowSize }),
            catalog.store.loadAnnotations(this.id),
        ]);
        // Turns added while loading are newer than the window's
        const added = this.state.turns.filter(turn => !win.turns.some(item => item.id === turn.id));
        this.state.turns = [...win.turns, ...added];
        this.state.windowStart = win.startIndex;
        this.state.hasEarlierTurns = win.hasEarlier;
        this.state.totalTurns = win.totalTurns + added.length;
        const live = this.vm.findConversation(this.id)?.liveTurn ?? this.vm.runner.findSubagentTurn(this.id);
        if (live) {
            this.syncTurn(live);
        }
        this.state.isLoaded = true;
        if (this.isDraftEdited) {
            this.saveAnnotations({ ...annotations, draft: this.state.annotations.draft });
        } else {
            this.state.annotations = annotations;
            this.state.draftText = annotations.draft?.text ?? '';
            this.state.draftPictures = annotations.draft?.pictures ?? [];
        }
    }

    private changeNotes(change: (notes: readonly MarginNote[]) => MarginNote[]): void {
        this.saveAnnotations({ ...this.state.annotations, notes: change(this.state.annotations.notes) });
    }

    private clearDraft(): void {
        if (this.hasDraft) {
            this.setDraft('', []);
        }
    }

    private saveRunSettings(): void {
        const { harnessId, model, effort } = this.state;
        void this.vm.catalog.patch(this.id, { harness: harnessId, model, effort }).catch(() => undefined);
    }

    private endPane(pane: Pane): void {
        this.terminalInputs.delete(pane.id);
        if (pane.kind === 'terminal') {
            this.vm.terminals?.kill(pane.id);
        }
    }
}

type ThreadState = ReturnType<typeof makeThreadState>;

function makeThreadState(vm: ArcViewModel, meta: ThreadMeta | undefined) {
    const harness = vm.models.harnesses.find(item => item.id === meta?.harness) ?? vm.models.harnesses[0];
    const isOwnHarness = harness.id === meta?.harness;
    return makeReactiveState({
        turns: [] as readonly ChatTurn[],
        windowStart: 0,
        hasEarlierTurns: false,
        totalTurns: meta?.turnCount ?? 0,
        isLoaded: false,
        annotations: makeEmptyAnnotations(),
        draftText: '',
        draftPictures: [] as readonly ImageAttachment[],
        harnessId: harness.id,
        model: isOwnHarness ? meta?.model : undefined,
        effort: isOwnHarness ? meta?.effort : undefined,
        workingFolder: meta?.workingFolder,
    });
}

/** Gets a short preview line for an unsent prompt, e.g. for `ThreadList`. */
export function getDraftPreview(text: string, pictureCount: number): string | undefined {
    const firstLine = text.trim().split(/\r?\n/, 1)[0] ?? '';
    if (firstLine) {
        return firstLine.slice(0, 80);
    }
    return pictureCount > 0 ? t('{n} picture(s)', { n: pictureCount }) : undefined;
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

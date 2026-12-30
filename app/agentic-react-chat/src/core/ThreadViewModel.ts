import { t } from '../translation.js';
import { makeReactiveState } from '../reactivity.js';
import { makeEmptyAnnotations, pruneAnnotationsForTurns } from '../store/thread-data.js';
import type {
    AgentHarness, BlockAnnotation, ChatTurn, ContextUsage, EffortLevel, ImageAttachment, MarginNote, Pane,
    ProviderCapabilities, QueuedFollowup, RunSettings, ThreadAnnotations, ThreadDamage, ThreadMeta, ThreadStatus,
    ThreadWindow,
} from '../types.js';
import { ConnectionLostError } from '../rpc.js';
import { getTurnText } from '../turns.js';
import type { ArcViewModel } from './ArcViewModel.js';
import { getRunSettings } from './run-settings.js';
import { DEFAULT_THREAD_TYPE, getAnnotationsKey } from './ThreadCatalog.js';
import type { HarnessModel } from './ModelCatalog.js';
import { makeTerminalPane } from './panes.js';
import { ThreadPanes } from './ThreadPanes.js';
import { findContextTokens, getWithTurn, makeId } from './turn-recording.js';

const NO_FOLLOWUPS: readonly QueuedFollowup[] = [];

/** Optional per-prompt overrides accepted by `ThreadViewModel.send`. */
export type SendOverrides = Partial<RunSettings>;

/** What one conversation shows: a window of its turns, its unsent prompt, annotations, panes, and
 *  the harness, model, effort and folder its next prompt runs with. Its agent's work is done by
 *  the `ArcEngine`. `ArcViewModel.getThread` makes one per conversation
 *  on first use and keeps it; it loads its turns on `load`. */
export class ThreadViewModel {
    readonly panes: ThreadPanes;
    protected readonly state: ThreadState;
    /** What `openTerminal` types into new terminals, by pane id. */
    private readonly terminalInputs = new Map<string, string>();
    private loading: Promise<void> | undefined;
    private isDraftEdited = false;
    private removalVersion = 0;

    constructor(readonly vm: ArcViewModel, readonly id: string) {
        this.state = makeThreadState(vm.catalog.getMeta(id));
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

    /** The index in the conversation of the first loaded turn, `turns[0]`. */
    get firstTurnIndex(): number {
        return this.state.windowStart;
    }

    get totalTurns(): number {
        return this.state.totalTurns;
    }

    /** Whether `load` has finished. */
    get isLoaded(): boolean {
        return this.state.isLoaded;
    }

    /** What is wrong with the conversation's stored data, if some of it couldn't be read. */
    get damage(): ThreadDamage | undefined {
        return this.state.damage;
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
            this.state.damage = { problems: [error instanceof Error ? error.message : String(error)] };
            throw error;
        });
        return this.loading;
    }

    /** Loads the window again if it was loaded, as changes to it may have been missed. */
    async reload(): Promise<void> {
        if (this.loading) {
            const version = this.removalVersion;
            const outdated = this.state.turns;
            const limit = Math.max(this.vm.windowSize, outdated.length);
            const [win, annotations] = await Promise.all([
                this.vm.engine.loadWindow(this.id, { limit }),
                this.vm.catalog.store.loadAnnotations(this.id),
            ]);
            if (version !== this.removalVersion) {
                return this.reload();
            }
            this.receiveAnnotations(annotations);
            const changed = this.state.turns.filter(turn => !outdated.includes(turn));
            this.showWindow(win, changed.reduce(getWithTurn, win.turns));
        }
    }

    /** Takes over annotations that another viewer changed, except for a prompt being written here. */
    receiveAnnotations(annotations: ThreadAnnotations): void {
        if (this.isDraftEdited) {
            this.state.annotations = { ...annotations, draft: this.state.annotations.draft };
        } else {
            this.showAnnotations(annotations);
        }
    }

    /** Prepends the next earlier page of turns to the window. */
    async loadEarlierTurns(): Promise<void> {
        if (!this.state.hasEarlierTurns) {
            return;
        }
        const version = this.removalVersion;
        const win = await this.vm.engine.loadWindow(this.id, {
            limit: this.vm.windowSize,
            beforeIndex: this.state.windowStart,
        });
        if (version !== this.removalVersion) {
            return;
        }
        const existingIds = new Set(this.state.turns.map(turn => turn.id));
        this.showWindow(win, [...win.turns.filter(turn => !existingIds.has(turn.id)), ...this.state.turns]);
    }

    /** Puts a copy of `turn` in the window, replacing the turn of the same id or else appending
     *  it, unless `isOld` says that it precedes the window. */
    syncTurn(turn: ChatTurn, isOld = false): void {
        const isKnown = this.state.turns.some(item => item.id === turn.id);
        if (isKnown || !isOld) {
            this.state.turns = getWithTurn(this.state.turns, turn);
            this.state.totalTurns += isKnown ? 0 : 1;
        }
    }

    /** Removes the turn `turnId` and all later ones, which the engine removed, from the window. */
    removeTurns(turnId: string): void {
        this.removalVersion += 1;
        const { turns, windowStart, hasEarlierTurns } = this.state;
        const index = turns.findIndex(turn => turn.id === turnId);
        const removed = new Set(turns.slice(Math.max(0, index)).map(turn => turn.id));
        this.state.turns = turns.slice(0, Math.max(0, index));
        this.state.annotations = pruneAnnotationsForTurns(this.state.annotations, removed);
        if (index >= 0) {
            this.state.totalTurns = windowStart + index;
        }
        if (index <= 0 && hasEarlierTurns) {
            void this.loadEarlierTurns().catch(() => undefined);
        }
    }

    // ---- The agent's work ----

    /** Whether the agent is running. */
    get isBusy(): boolean {
        return !!this.vm.engine.getActivity(this.id)?.isBusy;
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
        this.clearDraft();
        try {
            await this.vm.engine.send(this.id, { text, pictures: pics }, settings, this.vm.followupMode);
        } catch (error) {
            if (error instanceof ConnectionLostError && !this.hasDraft) {
                // It may not have arrived
                this.setDraft(text, pics ?? []);
            }
            throw error;
        }
    }

    /** Delivers the queued follow-ups, or else continues the run that was cut off. */
    async resume(): Promise<void> {
        if (this.isResumable) {
            await this.vm.engine.resume(this.id, this.captureRunSettings());
        }
    }

    /** Stops the agent and its running subagents, leaving follow-ups queued. */
    stop(): void {
        this.vm.engine.stop(this.id);
    }

    /** Stops one running subagent (`SubagentRecord.id`). */
    stopAgent(agentId: string): void {
        this.vm.engine.stopAgent(this.id, agentId);
    }

    /** Runs the agent again after `turnId`, the failed last turn. Replaces the turn if it produced
     *  nothing; otherwise keeps its partial output and continues after it. */
    async retry(turnId: string): Promise<void> {
        const failed = this.state.turns.at(-1);
        if (!this.isBusy && failed?.id === turnId && failed.error) {
            await this.vm.engine.retry(this.id, turnId, this.captureRunSettings());
        }
    }

    /** Removes the turns from `turnId` on and puts the removed prompt back as the unsent prompt. */
    async rewindTo(turnId: string): Promise<void> {
        await this.vm.catalog.settleWrites(getAnnotationsKey(this.id));
        const removed = await this.vm.engine.rewind(this.id, turnId);
        if (removed) {
            this.setDraft(getTurnText(removed), removed.pictures ?? []);
        }
    }

    /** Submits the user's answer to a pending question of the agent. */
    async answerQuestion(questionId: string, answer: string, selectedOptions?: string[]): Promise<void> {
        await this.vm.engine.answerQuestion(this.id, questionId, answer, selectedOptions);
    }

    /** Marks a queued follow-up for delivery at the next safe point (at once if the agent is
     *  idle), or back to waiting until the agent stops. */
    setFollowupSoon(id: string, soon: boolean): void {
        this.vm.engine.setFollowupSoon(this.id, id, soon);
    }

    /** Delivers a queued follow-up at once, cutting short the response or tool calls in progress. */
    interruptWithFollowup(id: string): void {
        this.vm.engine.interruptWithFollowup(this.id, id);
    }

    /** Removes a queued follow-up and puts it back in the unsent prompt, before any text there. */
    async editFollowup(id: string): Promise<void> {
        const followup = await this.vm.engine.removeFollowup(this.id, id);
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
        return this.vm.models.findHarness(this.runSettings.harness);
    }

    /** The chosen model, or else the harness's default model (if it lists any). */
    get model(): string | undefined {
        return this.runSettings.model;
    }

    /** The `ModelInfo` of `model`. */
    get modelInfo(): HarnessModel | undefined {
        return this.vm.models.findModelInfo(this.runSettings.harness, this.model);
    }

    /** Capabilities of the harness, overridden by those of the chosen model. */
    get capabilities(): ProviderCapabilities {
        return this.vm.models.getCapabilities(this.runSettings.harness, this.model);
    }

    /** The chosen effort level, or else the model's `getDefaultEffort`. */
    get effort(): EffortLevel | undefined {
        return this.runSettings.effort;
    }

    /** The folder the agent works in. */
    get workingFolder(): string | undefined {
        return this.meta?.workingFolder;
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
    setModel(model: string | undefined, harnessId = this.runSettings.harness): void {
        this.vm.models.findHarness(harnessId);
        this.patchMeta({ harness: harnessId, model, effort: undefined });
    }

    /** Sets the effort level for the next prompts (`undefined`: the model's default). */
    setEffort(effort: EffortLevel | undefined): void {
        const { harness } = this.runSettings;
        this.patchMeta({ harness, effort, ...this.meta?.harness !== harness && { model: undefined } });
    }

    /** Sets the working folder for the next prompts. */
    setWorkingFolder(folder: string | undefined): void {
        this.patchMeta({ workingFolder: folder });
    }

    /** Gets the settings the next prompt runs with, optionally with another harness (whose
     *  default model and effort then apply) or other overrides. */
    captureRunSettings(overrides?: SendOverrides): RunSettings {
        return getRunSettings(this.meta, this.vm.models, overrides);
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
            this.patchMeta({ draftPreview });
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
            this.panes.open(makeTerminalPane(`${this.id}:terminal`, t('Terminal'), this.workingFolder, 'bottom'));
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
        this.panes.open(makeTerminalPane(id, title, this.workingFolder, placement));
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

    private get runSettings() {
        return getRunSettings(this.meta, this.vm.models);
    }

    private patchMeta(changes: Partial<ThreadMeta>): void {
        void this.vm.catalog.patch(this.id, changes).catch(() => undefined);
    }

    protected saveAnnotations(annotations: ThreadAnnotations): void {
        this.state.annotations = annotations;
        const catalog = this.vm.catalog;
        // Until they load, only the unsent prompt can change; `loadCore` saves it with them
        if (this.meta && this.state.isLoaded) {
            void catalog.enqueueWrite(getAnnotationsKey(this.id), () => catalog.store.saveAnnotations(this.id, annotations))
                .catch(() => undefined);
        }
    }

    private async loadCore(): Promise<void> {
        const catalog = this.vm.catalog;
        await catalog.settleWrites(getAnnotationsKey(this.id));
        const version = this.removalVersion;
        const [win, annotations] = await Promise.all([
            this.vm.engine.loadWindow(this.id, { limit: this.vm.windowSize }),
            catalog.store.loadAnnotations(this.id),
        ]);
        if (version !== this.removalVersion) {
            return this.loadCore();
        }
        // Turns added while loading are newer than the window's
        const added = this.state.turns.filter(turn => !win.turns.some(item => item.id === turn.id));
        const loaded = win.turns.map(turn => this.state.turns.find(item => item.id === turn.id) ?? turn);
        this.showWindow(win, [...loaded, ...added]);
        this.state.isLoaded = true;
        if (this.isDraftEdited) {
            this.saveAnnotations({ ...annotations, draft: this.state.annotations.draft });
        } else {
            this.showAnnotations(annotations);
        }
    }

    private showAnnotations(annotations: ThreadAnnotations): void {
        this.state.annotations = annotations;
        this.state.draftText = annotations.draft?.text ?? '';
        this.state.draftPictures = annotations.draft?.pictures ?? [];
    }

    /** Shows `turns`, the first of which is the first of `win`. */
    private showWindow(win: ThreadWindow, turns: readonly ChatTurn[]): void {
        this.state.turns = turns;
        this.state.windowStart = win.startIndex;
        this.state.hasEarlierTurns = win.hasEarlier;
        this.state.totalTurns = Math.max(win.totalTurns, win.startIndex + turns.length);
        this.state.damage = win.damage;
    }

    private changeNotes(change: (notes: readonly MarginNote[]) => MarginNote[]): void {
        this.saveAnnotations({ ...this.state.annotations, notes: change(this.state.annotations.notes) });
    }

    private clearDraft(): void {
        if (this.hasDraft) {
            this.setDraft('', []);
        }
    }

    private endPane(pane: Pane): void {
        this.terminalInputs.delete(pane.id);
        if (pane.kind === 'terminal') {
            this.vm.terminals?.kill(pane.id);
        }
    }
}

type ThreadState = ReturnType<typeof makeThreadState>;

function makeThreadState(meta: ThreadMeta | undefined) {
    return makeReactiveState({
        turns: [] as readonly ChatTurn[],
        windowStart: 0,
        hasEarlierTurns: false,
        totalTurns: meta?.turnCount ?? 0,
        isLoaded: false,
        damage: undefined as ThreadDamage | undefined,
        annotations: makeEmptyAnnotations(),
        draftText: '',
        draftPictures: [] as readonly ImageAttachment[],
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

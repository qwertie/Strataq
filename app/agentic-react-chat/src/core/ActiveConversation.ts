import { FollowupInterrupt } from '../harnesses/api-harness.js';
import { makeReactiveState } from '../reactivity.js';
import { derivePreviewFromTurns } from '../store/thread-data.js';
import { getToolCalls } from '../turns.js';
import type {
    AgentWake, ChatTurn, ImageAttachment, QueuedFollowup, QuestionRecord, RunSettings, ThreadMeta,
} from '../types.js';
import type { FollowupMode } from './ArcEngine.js';
import { getFolders, makeFolderNote } from './folders.js';
import type { LocalEngine } from './LocalEngine.js';
import { getRunSettings } from './run-settings.js';
import { findContextTokens, finishRunningParts, makeId, recordPart } from './turn-recording.js';

/** What a run sends: a message from the user, or a notice from the harness (`ChatTurn.sender`). */
export type UserInput = Pick<QueuedFollowup, 'text' | 'pictures'> & Pick<ChatTurn, 'sender'> & {
    /** The queued follow-up this delivers, which leaves the queue once its turn is saved. */
    followupId?: string;
};

/** How a `TurnRunner` turn ended: normally, with an error, by Stop, or by an interrupt that
 *  delivers follow-ups. */
export type AgentTurnOutcome = 'done' | 'failed' | 'stopped' | 'interrupted';

/** Options for `ActiveConversation.run`. */
export interface RunOptions {
    /** A turn the agent started on its own, which supplies the first assistant turn. */
    wake?: AgentWake;
    /** Runs once the conversation is busy, before the inputs are added, e.g. to remove a failed
     *  turn. */
    prepare?(): Promise<void>;
}

/** A message that has the agent compact the conversation rather than reply. */
export const COMPACT_COMMAND = '/compact';

/** Abort reasons, which harnesses pass on to the agent (e.g. for tools that didn't run). */
export const FOLLOWUP_INTERRUPT = new FollowupInterrupt('the user interrupted to send a new message');
export const USER_STOP = new Error('the user stopped the agent');
const NO_FOLLOWUPS: readonly QueuedFollowup[] = [];

/** A question the agent asked, awaiting the user's answer. */
interface PendingQuestion {
    turnId: string;
    record: QuestionRecord;
    resolve?: (record: QuestionRecord) => void;
    timer?: ReturnType<typeof setTimeout>;
    cleanupAbort?: () => void;
}

/** A conversation whose agent is at work: it runs turns (through the `TurnRunner`), delivers
 *  follow-ups and turns the agent starts on its own, and holds the agent's open questions. It
 *  exists while it has any of these, whether or not the conversation is shown
 *  (`LocalEngine.getConversation`). Follow-ups are stored with the conversation
 *  (`ThreadMeta.followups`), so they outlive it. */
export class ActiveConversation {
    protected readonly state = makeReactiveState({
        run: undefined as AbortController | undefined,
        isToolRunning: false,
        questions: [] as readonly PendingQuestion[],
    });
    /** The assistant turn being filled, if any. */
    liveTurn: ChatTurn | undefined;
    /** Turns the agent started on its own while it was busy. */
    private readonly wakes: { harnessId: string; wake: AgentWake }[] = [];
    /** Runs the user stopped, which may have been aborted earlier by an interrupt. */
    private readonly stoppedRuns = new WeakSet<AbortController>();

    constructor(protected readonly engine: LocalEngine, readonly threadId: string) {}

    /** Whether the agent is running (or about to). */
    get isBusy(): boolean {
        return this.state.run !== undefined;
    }

    /** The current run, which a `TurnRunner` stops by aborting it. */
    get currentRun(): AbortController | undefined {
        return this.state.run;
    }

    /** Whether a tool (other than a subagent) runs in the current turn. */
    get isToolRunning(): boolean {
        return this.state.isToolRunning;
    }

    /** Whether a question of the agent awaits an answer. */
    get hasPendingQuestion(): boolean {
        return this.state.questions.length > 0;
    }

    /** Whether nothing keeps this object needed: no run, wake or question. */
    get isIdle(): boolean {
        return !this.isBusy && this.wakes.length === 0 && !this.hasPendingQuestion;
    }

    /** Messages sent while the agent worked, awaiting delivery. */
    get followups(): readonly QueuedFollowup[] {
        return this.engine.catalog.getMeta(this.threadId)?.followups ?? NO_FOLLOWUPS;
    }

    /** Called by the `TurnRunner` as the live turn changes. */
    setLiveTurn(turn: ChatTurn | undefined): void {
        this.liveTurn = turn;
        this.state.isToolRunning = !!turn && getToolCalls(turn).some(call => call.running && !call.agent);
        this.engine.reportActivity(this.threadId);
    }

    /** Adds `inputs` as user turns and runs the agent, then runs the turns the agent started on its
     *  own meanwhile, then delivers the follow-ups due, until none are left. The conversation is
     *  busy from the call on. */
    async run(
        inputs: readonly UserInput[],
        settings: RunSettings | Promise<RunSettings>,
        options: RunOptions = {},
    ): Promise<void> {
        let run = new AbortController();
        this.state.run = run;
        this.engine.reportActivity(this.threadId);
        let wake = options.wake;
        const catalog = this.engine.catalog;
        void catalog.patch(this.threadId, { running: true }).catch(() => undefined);
        try {
            let captured = await settings;
            await options.prepare?.();
            do {
                const compact = inputs.some(isCompactCommand);
                if (compact) {
                    this.removeDelivered(inputs);
                }
                const allTurns = inputs.length > 0 && !compact
                    ? await this.appendUserTurns(inputs, captured)
                    : await this.loadHistory();
                const outcome = await this.engine.runner.runTurn(this, allTurns, captured, run, { wake, compact });
                const next = this.wakes.shift();
                if (outcome === 'interrupted' || (next && run.signal.aborted)) {
                    run = new AbortController();
                    this.state.run = run;
                }
                // The agent's own turns already happened, so they come first, even after a Stop
                if (next) {
                    wake = next.wake;
                    inputs = makeNoticeInputs(wake);
                    captured = this.getSettings(next.harnessId);
                    continue;
                }
                wake = undefined;
                const due = outcome === 'done' || outcome === 'interrupted'
                    ? this.findDueFollowups(outcome === 'interrupted')
                    : [];
                inputs = due.map(makeFollowupInput);
                captured = due[due.length - 1]?.settings ?? captured;
            } while (wake || inputs.length > 0);
        } finally {
            this.state.run = undefined;
            this.setLiveTurn(undefined);
            const isShown = this.engine.isShown(this.threadId);
            await catalog.update(this.threadId, { running: undefined, ...!isShown && { unread: true } })
                .catch(() => undefined);
            this.engine.releaseConversationIfIdle(this.threadId);
        }
    }

    /** Does `action` while no run can start, e.g. to replace the turns. Messages sent meanwhile are
     *  delivered afterwards. Throws if a run is in progress. */
    async hold<T>(action: () => Promise<T>): Promise<T> {
        if (this.isBusy) {
            throw new Error('The agent is running in this conversation.');
        }
        const waitingCount = this.followups.length;
        this.state.run = new AbortController();
        this.engine.reportActivity(this.threadId);
        try {
            return await action();
        } finally {
            this.state.run = undefined;
            for (const { harnessId, wake } of this.wakes.splice(0)) {
                this.acceptWake(harnessId, wake);
            }
            if (!this.isBusy && this.followups.length > waitingCount) {
                void this.deliverFollowups().catch(() => undefined);
            }
            this.engine.reportActivity(this.threadId);
            this.engine.releaseConversationIfIdle(this.threadId);
        }
    }

    /** Aborts the run and the conversation's running subagents, leaving follow-ups queued. */
    stop(): void {
        const run = this.state.run;
        if (run) {
            this.stoppedRuns.add(run);
            run.abort(USER_STOP);
            // A run that an interrupt already aborted spared its subagents
            for (const meta of this.engine.catalog.getSubagents(this.threadId)) {
                if (meta.agent?.status === 'running') {
                    this.engine.runner.stopAgent(this.threadId, meta.agent.id);
                }
            }
        }
    }

    /** Whether `run` was stopped by `stop`, rather than by an interrupt. */
    isStopped(run: AbortController): boolean {
        return this.stoppedRuns.has(run);
    }

    /** Runs a turn the agent started on its own, once the conversation is idle. */
    acceptWake(harnessId: string, wake: AgentWake): void {
        if (this.isBusy) {
            this.wakes.push({ harnessId, wake });
            return;
        }
        const settings = this.getSettings(harnessId);
        void this.run(makeNoticeInputs(wake), settings, { wake }).catch(() => undefined);
    }

    // ---- Follow-ups ----

    /** Queues a message to deliver according to `mode`. */
    queueFollowup(text: string, pictures: ImageAttachment[] | undefined, settings: RunSettings, mode: FollowupMode):
        void {
        const followup: QueuedFollowup = { id: makeId('followup'), text, pictures, soon: mode !== 'queue', settings };
        this.setFollowups([...this.followups, followup]);
        if (mode === 'now') {
            this.interruptWithFollowup(followup.id);
        }
    }

    /** Marks a queued follow-up for delivery at the next safe point (at once if the agent is
     *  idle), or back to waiting until the agent stops. */
    setFollowupSoon(id: string, soon: boolean): void {
        this.setFollowups(this.followups.map(f => (f.id === id ? { ...f, soon } : f)));
        if (soon && !this.isBusy) {
            const due = this.findDueFollowups(true);
            void this.run(due.map(makeFollowupInput), due[due.length - 1].settings).catch(() => undefined);
        }
    }

    /** Delivers a queued follow-up at once, cutting short the response or tool calls in progress. */
    interruptWithFollowup(id: string): void {
        if (this.followups.some(f => f.id === id)) {
            this.state.run?.abort(FOLLOWUP_INTERRUPT);
            this.setFollowupSoon(id, true);
        }
    }

    /** Removes a queued follow-up and returns it, e.g. to edit it. */
    removeFollowup(id: string): QueuedFollowup | undefined {
        const followup = this.followups.find(f => f.id === id);
        if (followup) {
            this.setFollowups(this.followups.filter(f => f !== followup));
        }
        return followup;
    }

    /** Delivers all queued follow-ups now (the agent must be idle). */
    deliverFollowups(): Promise<void> {
        const due = this.findDueFollowups(false);
        return due.length > 0 ? this.run(due.map(makeFollowupInput), due[due.length - 1].settings) : Promise.resolve();
    }

    /** Whether a follow-up waits for the next safe point. */
    hasSoonFollowups(): boolean {
        return this.followups.some(f => f.soon);
    }

    /** Finds the queued follow-ups to deliver next (of all, or only of the Send soon ones): those up
     *  to a `COMPACT_COMMAND`, which is delivered by itself. They stay queued until `run` has saved
     *  them as turns. */
    findDueFollowups(soonOnly: boolean): QueuedFollowup[] {
        const due = this.followups.filter(f => f.soon || !soonOnly);
        const index = due.findIndex(isCompactCommand);
        return index < 0 ? due : due.slice(0, Math.max(1, index));
    }

    // ---- Questions ----

    /** Adds a question of the agent to `turn` and returns its answer: at once (as pending) if it
     *  is non-blocking, whose answer is then delivered as a follow-up; otherwise once answered,
     *  cancelled (when `signal` aborts) or timed out. */
    registerQuestion(
        turn: ChatTurn,
        input: Omit<QuestionRecord, 'id' | 'createdAt' | 'status'>,
        signal: AbortSignal,
    ): Promise<QuestionRecord> {
        const now = Date.now();
        const record: QuestionRecord = { ...input, id: makeId('q'), createdAt: now, status: 'pending' };
        recordPart(turn, { kind: 'question', question: { ...record } });
        this.engine.emit({ kind: 'turn', threadId: this.threadId, turn });
        void this.engine.catalog.store.saveTurns(this.threadId, [turn]).catch(() => undefined);

        const entry: PendingQuestion = { turnId: turn.id, record };
        if (record.expiresAt !== undefined) {
            entry.timer = setTimeout(() => {
                void this.settleQuestion(record.id, 'timed_out');
            }, Math.max(0, record.expiresAt - now));
        }
        if (record.async) {
            this.setQuestions([...this.state.questions, entry]);
            return Promise.resolve({ ...record });
        }
        return new Promise<QuestionRecord>(resolve => {
            if (signal.aborted) {
                clearTimeout(entry.timer);
                record.status = 'cancelled';
                void this.persistQuestion(entry);
                resolve({ ...record });
                return;
            }
            entry.resolve = resolve;
            const onAbort = () => void this.settleQuestion(record.id, 'cancelled');
            signal.addEventListener('abort', onAbort, { once: true });
            entry.cleanupAbort = () => signal.removeEventListener('abort', onAbort);
            this.setQuestions([...this.state.questions, entry]);
        });
    }

    /** Submits the user's answer to a pending question. */
    async answerQuestion(questionId: string, answer: string, selectedOptions?: string[]): Promise<void> {
        await this.settleQuestion(questionId, 'answered', record => {
            record.answer = answer;
            if (selectedOptions) {
                record.selectedOptions = [...selectedOptions];
            }
            record.answeredAt = Date.now();
        });
    }

    /** Cancels the pending questions asked in the turns `turnIds`, e.g. when they're removed. */
    cancelQuestionsForTurns(turnIds: ReadonlySet<string>): void {
        for (const entry of this.state.questions) {
            if (turnIds.has(entry.turnId)) {
                this.dropQuestion(entry);
                entry.record.status = 'cancelled';
                entry.resolve?.({ ...entry.record });
            }
        }
        this.engine.releaseConversationIfIdle(this.threadId);
    }

    /** Aborts the run and cancels the pending questions. */
    dispose(): void {
        this.state.run?.abort(USER_STOP);
        for (const entry of this.state.questions) {
            this.dropQuestion(entry);
            entry.record.status = 'cancelled';
            entry.resolve?.({ ...entry.record });
        }
    }

    /** Ends a pending question with `status`, saves it, and gives the outcome to the agent: as the
     *  answer of a blocking question, or else as a message. */
    private async settleQuestion(
        questionId: string,
        status: QuestionRecord['status'],
        update?: (record: QuestionRecord) => void,
    ): Promise<void> {
        const entry = this.state.questions.find(item => item.record.id === questionId);
        if (!entry || entry.record.status !== 'pending') {
            return;
        }
        this.dropQuestion(entry);
        entry.record.status = status;
        update?.(entry.record);
        await this.persistQuestion(entry);
        if (entry.resolve) {
            entry.resolve({ ...entry.record });
        } else if (status !== 'cancelled' && this.engine.catalog.getMeta(this.threadId)) {
            const text = formatAsyncQuestionOutcome(entry.record);
            const settings = this.getSettings();
            if (this.isBusy) {
                this.setFollowups([...this.followups, { id: makeId('followup'), text, soon: true, settings }]);
            } else {
                await this.run([{ text }], settings);
            }
        }
        this.engine.releaseConversationIfIdle(this.threadId);
    }

    private dropQuestion(entry: PendingQuestion): void {
        clearTimeout(entry.timer);
        entry.cleanupAbort?.();
        this.setQuestions(this.state.questions.filter(item => item !== entry));
    }

    private setQuestions(questions: readonly PendingQuestion[]): void {
        this.state.questions = questions;
        this.engine.reportActivity(this.threadId);
    }

    private async persistQuestion({ turnId, record }: PendingQuestion): Promise<void> {
        const store = this.engine.catalog.store;
        const replace = (turn: ChatTurn): ChatTurn => ({
            ...turn,
            parts: turn.parts.map(part => (part.kind === 'question' && part.question.id === record.id
                ? { ...part, question: { ...record } }
                : part)),
        });
        const live = this.liveTurn?.id === turnId ? this.liveTurn : undefined;
        if (live) {
            live.parts = replace(live).parts;
            this.engine.emit({ kind: 'turn', threadId: this.threadId, turn: live });
            await store.saveTurns(this.threadId, [live]);
        } else {
            const stored = (await store.loadAllTurns(this.threadId)).find(turn => turn.id === turnId);
            if (stored) {
                const turn = replace(stored);
                this.engine.emit({ kind: 'turn', threadId: this.threadId, turn, isOld: true });
                await store.saveTurns(this.threadId, [turn]);
            }
        }
    }

    /** Removes the follow-ups that `inputs` deliver from the queue. */
    private removeDelivered(inputs: readonly UserInput[]): void {
        const delivered = new Set(inputs.flatMap(input => input.followupId ?? []));
        if (delivered.size > 0) {
            this.setFollowups(this.followups.filter(f => !delivered.has(f.id)));
        }
    }

    /** Gets the settings of a run that the user doesn't start, with the chosen harness or another. */
    private getSettings(harness?: string): RunSettings {
        const { catalog, models } = this.engine;
        return getRunSettings(catalog.getMeta(this.threadId), models, { harness });
    }

    private setFollowups(followups: readonly QueuedFollowup[]): void {
        void this.engine.catalog.patch(this.threadId, { followups: followups.length > 0 ? [...followups] : undefined })
            .catch(() => undefined);
    }

    /** Loads all turns before a run, ending the last one if the app closed during it. */
    private async loadHistory(): Promise<ChatTurn[]> {
        const { store } = this.engine.catalog;
        const turns = await store.loadAllTurns(this.threadId);
        const last = turns.at(-1);
        if (last?.role === 'assistant' && last.completedAt === undefined) {
            last.completedAt = Math.max(last.createdAt, ...last.parts.map(part => part.at ?? 0));
            finishRunningParts(last);
            await store.saveTurns(this.threadId, [last]);
            this.engine.emit({ kind: 'turn', threadId: this.threadId, turn: last });
        }
        return turns;
    }

    /** Saves `inputs` as user turns and returns all turns of the conversation. */
    private async appendUserTurns(inputs: readonly UserInput[], settings: RunSettings): Promise<ChatTurn[]> {
        const store = this.engine.catalog.store;
        const existingTurns = await this.loadHistory();
        const folderNote = inputs[0].sender ? undefined : makeFolderNote(
            existingTurns, getFolders(this.engine.catalog.getMeta(this.threadId), settings.workingFolder)[0]);
        const userTurns = inputs.map((input, index): ChatTurn => ({
            id: makeId('turn'),
            role: 'user',
            sender: input.sender,
            parts: [{ kind: 'text', text: index === 0 && folderNote ? `${folderNote}\n\n${input.text}` : input.text }],
            pictures: input.pictures,
            harness: settings.harness,
            model: settings.model,
            effort: settings.effort,
            workingFolder: settings.workingFolder,
            createdAt: Date.now(),
        }));
        const allTurns = [...existingTurns, ...userTurns];
        await store.saveTurns(this.threadId, userTurns);
        this.removeDelivered(inputs);
        await this.engine.catalog.update(this.threadId, makeMetaAfterTurns(allTurns, settings));
        for (const turn of userTurns) {
            this.engine.emit({ kind: 'turn', threadId: this.threadId, turn });
        }
        for (const hooks of this.engine.hooks) {
            hooks.onUserTurns?.(this.engine, this.threadId, userTurns, existingTurns);
        }
        return allTurns;
    }
}

/** Gets the metadata changes after `turns` were saved with `settings`. The harness, model and
 *  effort are recorded only if none were chosen yet (`ThreadViewModel.setModel`), so that a run
 *  never undoes a choice made while it ran. */
export function makeMetaAfterTurns(turns: readonly ChatTurn[], settings: RunSettings) {
    const { harness, model, effort, workingFolder } = settings;
    return (meta: Pick<ThreadMeta, 'usedFolders' | 'harness'>) => ({
        ...meta.harness === undefined && { harness, model, effort },
        contextTokens: findContextTokens(turns),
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

function isCompactCommand({ text }: Pick<UserInput, 'text'>): boolean {
    return text.trim() === COMPACT_COMMAND;
}

function makeFollowupInput(followup: QueuedFollowup): UserInput {
    return { text: followup.text, pictures: followup.pictures, followupId: followup.id };
}

/** The user turn that says what woke the agent for `wake`, if anything. */
function makeNoticeInputs(wake: AgentWake): UserInput[] {
    return wake.notice ? [{ text: wake.notice, sender: 'harness' }] : [];
}

function formatAsyncQuestionOutcome(record: QuestionRecord): string {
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
    return `[User answered question "${record.question}"]: ${parts.join(' — ') || '(empty)'}`;
}

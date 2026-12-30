import { getContextTokens } from '../harnesses/tool-result-limit.js';
import { derivePreviewFromTurns, makeThreadMeta } from '../store/thread-data.js';
import { t } from '../translation.js';
import { getToolCalls, mapToolCalls } from '../turns.js';
import type {
    AgentEvent, AgentHarness, AgentSession, AgentWake, ChatTurn, HtmlFileLink, InlineHtmlBlock, RunSettings,
    SubagentStatus, ThreadMeta, ToolCallRecord, ToolExecutionContext,
} from '../types.js';
import {
    FOLLOWUP_INTERRUPT, makeMetaAfterTurns, type ActiveConversation, type AgentTurnOutcome,
} from './ActiveConversation.js';
import { getFolders } from './folders.js';
import type { LocalEngine } from './LocalEngine.js';
import { buildSystemPrompt } from './system-prompt.js';
import { finishRunningParts, makeId, recordAgentEvent, recordPart } from './turn-recording.js';

/** What decides whether a Send soon message may cut the streaming response short. */
export interface FollowupPointContext {
    /** The event just received. */
    event: AgentEvent;
    /** Milliseconds since the current step of the turn began. */
    elapsedMs: number;
    /** `LocalEngineOptions.followupDelayMs`. */
    delayMs: number;
}

interface OpenSession {
    /** The harness that opened it, which may have been replaced since. */
    harness: AgentHarness;
    session: AgentSession;
}

/** Options for `TurnRunner.runTurn`. */
export interface TurnOptions {
    /** Supplies the turn, which the agent started on its own. */
    wake?: AgentWake;
    /** Just compacts the conversation. */
    compact?: boolean;
}

/** Runs single agent turns through the harnesses: it keeps each conversation's sessions (one per
 *  harness), streams a turn's events into its assistant turn, gives tools their context, records
 *  the conversations of subagents, and interrupts at safe points to deliver follow-ups. An app can
 *  replace it (`LocalEngineOptions.make.turnRunner`), e.g. to run turns elsewhere. */
export class TurnRunner {
    /** The open sessions of each conversation, by harness id. */
    protected readonly sessions = new Map<string, Map<string, OpenSession>>();
    /** The turns in progress of subagents' conversations, by conversation id. */
    protected readonly subagentTurns = new Map<string, ChatTurn>();
    /** Those of `subagentTurns` whose next text starts a new response of the model. */
    private readonly subagentNewSteps = new WeakSet<ChatTurn>();
    /** How long a change to a turn in progress may stay unsaved, in case the app is closed. */
    protected readonly saveDelayMs: number = 5000;
    private readonly saveTimers = new Map<ChatTurn, ReturnType<typeof setTimeout>>();

    constructor(protected readonly engine: LocalEngine) {}

    /** Runs one agent turn of `conversation` after `priorTurns`, adding and saving its assistant
     *  turn. Never throws: errors end up on the turn. */
    async runTurn(
        conversation: ActiveConversation,
        priorTurns: readonly ChatTurn[],
        settings: RunSettings,
        run: AbortController,
        { wake, compact }: TurnOptions = {},
    ): Promise<AgentTurnOutcome> {
        const threadId = conversation.threadId;
        const catalog = this.engine.catalog;
        const harnessId = settings.harness ?? this.engine.models.harnesses[0].id;
        const turn: ChatTurn = {
            id: makeId('turn'),
            role: 'assistant',
            parts: [],
            harness: settings.harness,
            model: settings.model,
            effort: settings.effort,
            workingFolder: settings.workingFolder,
            createdAt: Date.now(),
        };
        const sync = () => {
            conversation.setLiveTurn(turn);
            this.engine.emit({ kind: 'turn', threadId, turn });
            this.saveSoon(threadId, turn);
        };
        conversation.setLiveTurn(turn);
        await catalog.store.saveTurns(threadId, [turn]);
        sync();

        let stepStartedAt = performance.now();
        let isNewStep = false;
        try {
            const context = this.makeToolContext(conversation, turn, settings, run.signal, sync);
            const notice = wake?.notice ? [priorTurns[priorTurns.length - 1].id] : [];
            const events = wake
                ? wake.run(context, [...notice, turn.id])
                : this.getSession(threadId, harnessId, settings.workingFolder).run({
                    history: priorTurns,
                    maxContext: this.engine.models.getCapabilities(harnessId, settings.model).maxContext,
                    model: settings.model,
                    effort: settings.effort,
                    temperature: settings.temperature ?? this.engine.temperature,
                    maxTokens: settings.maxTokens ?? this.engine.maxTokens,
                    compact,
                    context,
                });
            for await (const event of events) {
                if (event.agentId !== undefined) {
                    this.recordSubagentEvent(threadId, { ...event, agentId: event.agentId }, turn);
                    continue;
                }
                if (event.kind === 'step_end') {
                    stepStartedAt = performance.now();
                    isNewStep = true;
                    if (conversation.hasSoonFollowups()) {
                        run.abort(FOLLOWUP_INTERRUPT);
                    }
                    continue;
                }
                recordAgentEvent(turn, event, isNewStep);
                if ((event.kind === 'content' || event.kind === 'reasoning') && event.text) {
                    isNewStep = false;
                }
                sync();
                // Tools of a step always finish; a Send soon message waits for `step_end`
                if (event.kind !== 'tool_end' && this.isFollowupDue(conversation, event, stepStartedAt)) {
                    run.abort(FOLLOWUP_INTERRUPT);
                }
            }
        } catch (err) {
            if (!run.signal.aborted) {
                turn.error = err instanceof Error ? err.message : String(err);
            }
        } finally {
            turn.completedAt = Date.now();
            // Subagents in the background outlive the turn
            for (const call of getToolCalls(turn)) {
                if (call.agent?.status === 'running' && !call.agent.background) {
                    this.recordSubagentEvent(threadId, { kind: 'agent_end', agentId: call.agent.id, status: 'stopped' },
                        turn);
                }
            }
            finishRunningParts(turn);
            sync();
            this.cancelSave(turn);
            await catalog.store.saveTurns(threadId, [turn]);
            await catalog.update(threadId, makeMetaAfterTurns([...priorTurns, turn], settings));
            for (const hooks of this.engine.hooks) {
                hooks.onTurnEnd?.(this.engine, threadId, turn);
            }
        }
        if (run.signal.aborted) {
            const isInterrupt = run.signal.reason === FOLLOWUP_INTERRUPT;
            return isInterrupt && !conversation.isStopped(run) ? 'interrupted' : 'stopped';
        }
        return turn.error ? 'failed' : 'done';
    }

    /** Gets the turn in progress of a subagent's conversation, if any. */
    findSubagentTurn(threadId: string): ChatTurn | undefined {
        return this.subagentTurns.get(threadId);
    }

    /** Stops one running subagent (`SubagentRecord.id`) of conversation `threadId`. */
    stopAgent(threadId: string, agentId: string): void {
        for (const { session } of this.sessions.get(threadId)?.values() ?? []) {
            session.stopAgent?.(agentId);
        }
    }

    /** Closes the sessions of conversation `threadId`, e.g. when it is deleted. */
    closeSessions(threadId: string): void {
        for (const { session } of this.sessions.get(threadId)?.values() ?? []) {
            void session.close?.();
        }
        this.sessions.delete(threadId);
    }

    /** Marks the subagents that ran when the app was last closed as stopped. */
    async stopLostSubagents(metas: readonly ThreadMeta[]): Promise<void> {
        for (const { id, parentId, agent } of metas) {
            if (parentId !== undefined && agent?.status === 'running' && !this.subagentTurns.has(id)) {
                const { turns: [turn] } = await this.engine.catalog.store.loadWindow(id, { limit: 1 });
                if (this.subagentTurns.has(id) || this.engine.catalog.getMeta(id)?.agent?.status !== 'running') {
                    continue;
                }
                if (turn?.role === 'assistant' && turn.completedAt === undefined) {
                    turn.completedAt = Date.now();
                    finishRunningParts(turn);
                }
                this.finishSubagentRun(parentId, id, 'stopped', undefined, turn);
            }
        }
    }

    async dispose(): Promise<void> {
        for (const turn of [...this.saveTimers.keys()]) {
            this.cancelSave(turn);
        }
        const open = [...this.sessions.values()].flatMap(sessions => [...sessions.values()]);
        await Promise.allSettled(open.map(({ session }) => session.close?.()));
        this.sessions.clear();
    }

    /** Gets the session of `threadId` in the harness `harnessId`, opening it on first use. */
    protected getSession(threadId: string, harnessId: string, workingFolder: string | undefined): AgentSession {
        const { engine } = this;
        const harness = engine.models.findHarness(harnessId);
        const sessions = this.sessions.get(threadId) ?? new Map<string, OpenSession>();
        this.sessions.set(threadId, sessions);
        const known = sessions.get(harnessId);
        let session = known?.session;
        if (!session || known?.harness !== harness) {
            void session?.close?.();
            session = harness.openSession({
                threadId,
                saved: engine.catalog.getMeta(threadId)?.sessions?.[harnessId],
                onSave: saved => void engine.catalog.patch(threadId, meta => ({
                    sessions: { ...meta.sessions, [harnessId]: saved },
                })).catch(() => undefined),
                systemPrompt: buildSystemPrompt(engine.systemPrompt, engine.plugins, {
                    workspace: engine.workspace, folders: getFolders(engine.catalog.getMeta(threadId), workingFolder),
                }),
                tools: engine.plugins.flatMap(plugin => plugin.tools),
                onEvent: event => {
                    if (event.agentId !== undefined) {
                        this.recordSubagentEvent(threadId, { ...event, agentId: event.agentId },
                            engine.findConversation(threadId)?.liveTurn);
                    }
                },
                onWake: wake => engine.getConversation(threadId).acceptWake(harnessId, wake),
            });
            sessions.set(harnessId, { harness, session });
        }
        return session;
    }

    protected makeToolContext(
        conversation: ActiveConversation,
        turn: ChatTurn,
        settings: RunSettings,
        signal: AbortSignal,
        sync: () => void,
    ): ToolExecutionContext {
        const { threadId } = conversation;
        const { catalog } = this.engine;
        return {
            threadId,
            turnId: turn.id,
            workingFolder: settings.workingFolder,
            get folders() {
                return getFolders(catalog.getMeta(threadId), settings.workingFolder);
            },
            setOpenFolders(folders) {
                void catalog.update(threadId, { openFolders: folders.length ? [...folders] : undefined })
                    .catch(() => undefined);
            },
            signal,
            workspace: this.engine.workspace,
            openPane: pane => this.engine.emit({ kind: 'openPane', threadId, pane }),
            emitHtmlLink: link => {
                const full: HtmlFileLink = { ...link, id: makeId('html') };
                recordPart(turn, { kind: 'html-link', link: full });
                sync();
                return full;
            },
            emitInlineHtml: (html, title) => {
                const block: InlineHtmlBlock = { id: makeId('ihtml'), html, title };
                recordPart(turn, { kind: 'inline-html', html: block });
                sync();
                return block;
            },
            askUser: (input, questionSignal) => conversation.registerQuestion(turn, input, questionSignal ?? signal),
        };
    }

    /** Records an event of a subagent of the conversation `parentId` in the subagent's own
     *  conversation, and its status on the tool call that started its run: in `parentTurn`, the
     *  parent's turn in progress, or else in a stored turn. */
    protected recordSubagentEvent(
        parentId: string,
        event: AgentEvent & { agentId: string },
        parentTurn: ChatTurn | undefined,
    ): void {
        const threadId = makeSubagentThreadId(parentId, event.agentId);
        if (event.kind === 'agent_start') {
            this.startSubagentRun(parentId, threadId, event, parentTurn);
        } else if (event.kind === 'agent_end') {
            const turn = this.subagentTurns.get(threadId);
            if (turn) {
                this.subagentTurns.delete(threadId);
                turn.completedAt = Date.now();
                finishRunningParts(turn);
                this.engine.emit({ kind: 'turn', threadId, turn });
                this.cancelSave(turn);
            }
            this.finishSubagentRun(parentId, threadId, event.status, parentTurn, turn);
        } else {
            const turn = this.subagentTurns.get(threadId);
            if (turn) {
                if (event.kind === 'step_end') {
                    this.subagentNewSteps.add(turn);
                    return;
                }
                recordAgentEvent(turn, event, this.subagentNewSteps.has(turn));
                if ((event.kind === 'content' || event.kind === 'reasoning') && event.text) {
                    this.subagentNewSteps.delete(turn);
                }
                this.engine.emit({ kind: 'turn', threadId, turn });
                this.saveSoon(threadId, turn);
            }
            const meta = this.engine.catalog.getMeta(threadId);
            const contextTokens = event.kind === 'metrics' ? getContextTokens(event.metrics) : undefined;
            if (meta && contextTokens !== undefined) {
                // In memory only: saved when the run finishes
                this.engine.catalog.setSubagentMeta({ ...meta, contextTokens });
            }
        }
    }

    private startSubagentRun(
        parentId: string,
        threadId: string,
        event: Extract<AgentEvent, { kind: 'agent_start' }> & { agentId: string },
        parentTurn: ChatTurn | undefined,
    ): void {
        const catalog = this.engine.catalog;
        const { agentId, name, model, prompt, background } = event;
        const now = Date.now();
        const userTurn: ChatTurn | undefined = prompt === undefined
            ? undefined
            : { id: makeId('turn'), role: 'user', parts: [{ kind: 'text', text: prompt }], model, createdAt: now };
        const turn: ChatTurn = { id: makeId('turn'), role: 'assistant', parts: [], model, createdAt: now };
        const added = userTurn ? [userTurn, turn] : [turn];
        const previous = catalog.getMeta(threadId);
        const meta: ThreadMeta = {
            ...previous ?? makeThreadMeta(threadId, name ?? t('Subagent')),
            parentId,
            agent: { id: agentId, name: name ?? previous?.agent?.name, model, status: 'running' },
            updatedAt: now,
            turnCount: (previous?.turnCount ?? 0) + added.length,
        };
        catalog.setSubagentMeta(meta);
        this.subagentTurns.set(threadId, turn);
        for (const item of added) {
            this.engine.emit({ kind: 'turn', threadId, turn: item });
        }
        void catalog.enqueueWrite(threadId, () => catalog.store.saveTurns(threadId, added)).catch(() => undefined);
        if (parentTurn) {
            const record = { id: agentId, threadId, name: meta.agent?.name, model, status: 'running' as const,
                background };
            parentTurn.parts = mapToolCalls(parentTurn.parts, call => (call.id === event.parentToolCallId
                ? { ...call, agent: record }
                : call));
            this.engine.emit({ kind: 'turn', threadId: parentId, turn: parentTurn });
        }
    }

    /** Saves the subagent's status and its finished `turn`, and sets the status on the parent's
     *  tool call of its run. */
    private finishSubagentRun(
        parentId: string,
        threadId: string,
        status: SubagentStatus,
        parentTurn: ChatTurn | undefined,
        turn: ChatTurn | undefined,
    ): void {
        const catalog = this.engine.catalog;
        const previous = catalog.getMeta(threadId);
        if (!previous?.agent) {
            return;
        }
        catalog.setSubagentMeta({
            ...previous,
            agent: { ...previous.agent, status },
            updatedAt: Date.now(),
            preview: (turn && derivePreviewFromTurns([turn])) ?? previous.preview,
        });
        const isRunOf = (call: ToolCallRecord) => call.agent?.threadId === threadId && call.agent.status === 'running';
        const setStatus = (call: ToolCallRecord): ToolCallRecord => (isRunOf(call) && call.agent
            ? { ...call, agent: { ...call.agent, status } }
            : call);
        const isInParentTurn = parentTurn && getToolCalls(parentTurn).some(isRunOf);
        if (parentTurn && isInParentTurn) {
            parentTurn.parts = mapToolCalls(parentTurn.parts, setStatus);
            this.engine.emit({ kind: 'turn', threadId: parentId, turn: parentTurn });
        }
        void catalog.enqueueWrite(threadId, async () => {
            if (turn) {
                await catalog.store.saveTurns(threadId, [turn]);
            }
            if (isInParentTurn && parentTurn?.completedAt !== undefined) {
                // A completion can arrive after the parent's final turn save, during its metadata write
                await catalog.store.saveTurns(parentId, [parentTurn]);
            } else if (!isInParentTurn) {
                // The call is in an earlier turn of the parent, e.g. a background subagent's
                const changed = (await catalog.store.loadAllTurns(parentId))
                    .filter(item => getToolCalls(item).some(isRunOf))
                    .map(item => ({ ...item, parts: mapToolCalls(item.parts, setStatus) }));
                await catalog.store.saveTurns(parentId, changed);
                for (const item of changed) {
                    this.engine.emit({ kind: 'turn', threadId: parentId, turn: item, isOld: true });
                }
            }
        }).catch(() => undefined);
    }

    /** Saves `turn`, which is in progress, within `saveDelayMs`. */
    private saveSoon(threadId: string, turn: ChatTurn): void {
        if (!this.saveTimers.has(turn)) {
            this.saveTimers.set(turn, setTimeout(() => {
                this.saveTimers.delete(turn);
                // The final save reports errors
                void this.engine.catalog.store.saveTurns(threadId, [turn]).catch(() => undefined);
            }, this.saveDelayMs));
        }
    }

    private cancelSave(turn: ChatTurn): void {
        clearTimeout(this.saveTimers.get(turn));
        this.saveTimers.delete(turn);
    }

    private isFollowupDue(conversation: ActiveConversation, event: AgentEvent, stepStartedAt: number): boolean {
        return conversation.hasSoonFollowups() && this.engine.isFollowupPoint({
            event,
            elapsedMs: performance.now() - stepStartedAt,
            delayMs: this.engine.followupDelayMs,
        });
    }
}

/** Default `isFollowupPoint`: once the response is `delayMs` old, a finished thought or a newline
 *  in the reply. */
export function isDefaultFollowupPoint(ctx: FollowupPointContext): boolean {
    const { event } = ctx;
    return ctx.elapsedMs >= ctx.delayMs
        && (event.kind === 'reasoning_end' || (event.kind === 'content' && event.text.includes('\n')));
}

/** Gets the id of the conversation of the subagent `agentId` of the conversation `parentId`, which
 *  stays the same across the subagent's runs. */
export function makeSubagentThreadId(parentId: string, agentId: string): string {
    return `${parentId}--${agentId.replace(/[^\w-]/g, '_')}`;
}


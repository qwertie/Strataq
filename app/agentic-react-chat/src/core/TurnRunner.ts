import { t } from '../i18n.js';
import { derivePreviewFromTurns } from '../store/memory-store.js';
import type {
    AgentEvent, AgentSession, AgentWake, ChatTurn, HtmlFileLink, InlineHtmlBlock, RunSettings, SubagentStatus,
    ThreadMeta, ToolCallRecord, ToolExecutionContext,
} from '../types.js';
import {
    FOLLOWUP_INTERRUPT, makeMetaAfterTurns, type ActiveConversation, type AgentTurnOutcome,
} from './ActiveConversation.js';
import type { ArcViewModel } from './ArcViewModel.js';
import { buildSystemPrompt } from './system-prompt.js';
import { finishRunningTools, getContextTokens, makeId, recordAgentEvent, recordPart } from './turn-recording.js';

/** What decides whether a Send soon message may cut the streaming response short. */
export interface FollowupPointContext {
    /** The event just received. */
    event: AgentEvent;
    /** Milliseconds since the current step of the turn began. */
    elapsedMs: number;
    /** `ArcViewModelOptions.followupDelayMs`. */
    delayMs: number;
}

/** Runs single agent turns through the harnesses: it keeps each conversation's sessions (one per
 *  harness), streams a turn's events into its assistant turn, gives tools their context, records
 *  the conversations of subagents, and interrupts at safe points to deliver follow-ups. An app can
 *  replace it (`ArcViewModelOptions.make.turnRunner`), e.g. to run turns elsewhere. */
export class TurnRunner {
    protected readonly sessions = new Map<string, AgentSession>();
    /** The turns in progress of subagents' conversations, by conversation id. */
    protected readonly subagentTurns = new Map<string, ChatTurn>();

    protected readonly vm: ArcViewModel;

    constructor(vm: ArcViewModel) {
        this.vm = vm;
    }

    /** Runs one agent turn of `conversation` after `priorTurns`, adding and saving its assistant
     *  turn; `wake`, if given, supplies the turn. Never throws: errors end up on the turn. */
    async runTurn(
        conversation: ActiveConversation,
        priorTurns: readonly ChatTurn[],
        settings: RunSettings,
        run: AbortController,
        wake?: AgentWake,
    ): Promise<AgentTurnOutcome> {
        const threadId = conversation.threadId;
        const catalog = this.vm.catalog;
        const turn: ChatTurn = {
            id: makeId('turn'),
            role: 'assistant',
            parts: [],
            content: '',
            harness: settings.harness,
            model: settings.model,
            effort: settings.effort,
            workingFolder: settings.workingFolder,
            createdAt: Date.now(),
        };
        const sync = () => {
            conversation.setLiveTurn(turn);
            this.vm.findThread(threadId)?.syncTurn(turn);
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
                : this.getSession(threadId, settings.harness).run({
                    history: priorTurns,
                    model: settings.model,
                    effort: settings.effort,
                    temperature: settings.temperature,
                    maxTokens: settings.maxTokens,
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
                if (event.kind === 'content') {
                    if (isNewStep && turn.content.length > 0) {
                        turn.content += '\n\n';
                    }
                    isNewStep = false;
                }
                recordAgentEvent(turn, event);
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
            for (const call of turn.toolCalls ?? []) {
                if (call.agent?.status === 'running' && !call.agent.background) {
                    this.recordSubagentEvent(threadId, { kind: 'agent_end', agentId: call.agent.id, status: 'stopped' },
                        turn);
                }
            }
            finishRunningTools(turn);
            await catalog.store.saveTurns(threadId, [turn]);
            await catalog.update(threadId, makeMetaAfterTurns([...priorTurns, turn], settings));
            sync();
            for (const hooks of this.vm.hooks) {
                hooks.onTurnEnd?.(this.vm, threadId, turn);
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
        for (const harness of this.vm.models.harnesses) {
            this.sessions.get(makeSessionKey(threadId, harness.id))?.stopAgent?.(agentId);
        }
    }

    /** Closes the sessions of conversation `threadId`, e.g. when it is deleted. */
    closeSessions(threadId: string): void {
        for (const harness of this.vm.models.harnesses) {
            const key = makeSessionKey(threadId, harness.id);
            void this.sessions.get(key)?.close?.();
            this.sessions.delete(key);
        }
    }

    /** Resumes following the subagents that ran when the page was loaded, whose events may still
     *  arrive (e.g. from a harness on a server). */
    async recoverSubagentTurns(metas: readonly ThreadMeta[]): Promise<void> {
        for (const meta of metas) {
            if (meta.parentId !== undefined && meta.agent?.status === 'running' && !this.subagentTurns.has(meta.id)) {
                const turns = await this.vm.catalog.store.loadAllTurns(meta.id);
                const turn = turns[turns.length - 1];
                if (turn?.role === 'assistant' && turn.completedAt === undefined) {
                    this.subagentTurns.set(meta.id, turn);
                }
            }
        }
    }

    async dispose(): Promise<void> {
        await Promise.allSettled([...this.sessions.values()].map(session => session.close?.()));
        this.sessions.clear();
    }

    /** Gets the session of `threadId` in the harness `harnessId`, opening it on first use. */
    protected getSession(threadId: string, harnessId = this.vm.models.harnesses[0].id): AgentSession {
        const key = makeSessionKey(threadId, harnessId);
        let session = this.sessions.get(key);
        if (!session) {
            const vm = this.vm;
            session = vm.models.findHarness(harnessId).openSession({
                threadId,
                systemPrompt: buildSystemPrompt(vm.systemPrompt, vm.plugins, vm.workspace),
                tools: vm.plugins.flatMap(plugin => plugin.tools),
                onEvent: event => {
                    if (event.agentId !== undefined) {
                        this.recordSubagentEvent(threadId, { ...event, agentId: event.agentId },
                            vm.findConversation(threadId)?.liveTurn);
                    }
                },
                onWake: wake => vm.getConversation(threadId).acceptWake(harnessId, wake),
            });
            this.sessions.set(key, session);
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
        const vm = this.vm;
        const threadId = conversation.threadId;
        return {
            threadId,
            turnId: turn.id,
            workingFolder: settings.workingFolder,
            signal,
            workspace: vm.workspace,
            openPane: pane => vm.getThread(threadId).panes.open(pane),
            emitHtmlLink: link => {
                const full: HtmlFileLink = { ...link, id: makeId('html') };
                turn.htmlLinks = [...(turn.htmlLinks ?? []), full];
                recordPart(turn, { kind: 'htmlLinks', index: turn.htmlLinks.length - 1 });
                sync();
                return full;
            },
            emitInlineHtml: (html, title) => {
                const block: InlineHtmlBlock = { id: makeId('ihtml'), html, title };
                turn.inlineHtml = [...(turn.inlineHtml ?? []), block];
                recordPart(turn, { kind: 'inlineHtml', index: turn.inlineHtml.length - 1 });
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
                finishRunningTools(turn);
                this.vm.findThread(threadId)?.syncTurn(turn);
            }
            this.finishSubagentRun(parentId, threadId, event.status, parentTurn, turn);
        } else if (event.kind !== 'step_end') {
            const turn = this.subagentTurns.get(threadId);
            if (turn) {
                recordAgentEvent(turn, event);
                this.vm.findThread(threadId)?.syncTurn(turn);
            }
            const meta = this.vm.catalog.getMeta(threadId);
            const contextTokens = event.kind === 'metrics' ? getContextTokens(event.metrics) : undefined;
            if (meta && contextTokens !== undefined) {
                // In memory only: saved when the run finishes
                this.vm.catalog.setSubagentMeta({ ...meta, contextTokens });
            }
        }
    }

    private startSubagentRun(
        parentId: string,
        threadId: string,
        event: Extract<AgentEvent, { kind: 'agent_start' }> & { agentId: string },
        parentTurn: ChatTurn | undefined,
    ): void {
        const catalog = this.vm.catalog;
        const { agentId, name, model, prompt, background } = event;
        const now = Date.now();
        const userTurn: ChatTurn | undefined = prompt === undefined
            ? undefined
            : { id: makeId('turn'), role: 'user', content: prompt, model, createdAt: now };
        const turn: ChatTurn = { id: makeId('turn'), role: 'assistant', parts: [], content: '', model, createdAt: now };
        const added = userTurn ? [userTurn, turn] : [turn];
        const previous = catalog.getMeta(threadId);
        const meta: ThreadMeta = {
            ...previous ?? this.vm.makeMeta(threadId, name ?? t('Subagent')),
            parentId,
            agent: { id: agentId, name: name ?? previous?.agent?.name, model, status: 'running' },
            updatedAt: now,
            turnCount: (previous?.turnCount ?? 0) + added.length,
        };
        catalog.setSubagentMeta(meta);
        this.subagentTurns.set(threadId, turn);
        const thread = this.vm.findThread(threadId);
        for (const item of added) {
            thread?.syncTurn(item);
        }
        void catalog.enqueueWrite(threadId, () => catalog.store.saveTurns(threadId, added)).catch(() => undefined);
        if (parentTurn) {
            const record = { id: agentId, threadId, name: meta.agent?.name, model, status: 'running' as const,
                background };
            parentTurn.toolCalls = parentTurn.toolCalls?.map(call => (call.id === event.parentToolCallId
                ? { ...call, agent: record }
                : call));
            this.vm.findThread(parentId)?.syncTurn(parentTurn);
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
        const catalog = this.vm.catalog;
        const previous = catalog.getMeta(threadId);
        if (!previous?.agent) {
            return;
        }
        catalog.setSubagentMeta({
            ...previous,
            agent: { ...previous.agent, status },
            updatedAt: Date.now(),
            preview: turn?.content ? derivePreviewFromTurns([turn]) : previous.preview,
        });
        const isRunOf = (call: ToolCallRecord) => call.agent?.threadId === threadId && call.agent.status === 'running';
        const setStatus = (call: ToolCallRecord): ToolCallRecord => (isRunOf(call) && call.agent
            ? { ...call, agent: { ...call.agent, status } }
            : call);
        const isInParentTurn = parentTurn?.toolCalls?.some(isRunOf);
        if (parentTurn && isInParentTurn) {
            parentTurn.toolCalls = parentTurn.toolCalls?.map(setStatus);
            this.vm.findThread(parentId)?.syncTurn(parentTurn);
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
                    .filter(item => item.toolCalls?.some(isRunOf))
                    .map(item => ({ ...item, toolCalls: item.toolCalls?.map(setStatus) }));
                await catalog.store.saveTurns(parentId, changed);
                const parent = this.vm.findThread(parentId);
                for (const item of changed) {
                    parent?.updateTurn(item.id, () => item);
                }
            }
        }).catch(() => undefined);
    }

    private isFollowupDue(conversation: ActiveConversation, event: AgentEvent, stepStartedAt: number): boolean {
        return conversation.hasSoonFollowups() && this.vm.isFollowupPoint({
            event,
            elapsedMs: performance.now() - stepStartedAt,
            delayMs: this.vm.followupDelayMs,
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

function makeSessionKey(threadId: string, harnessId: string): string {
    return `${harnessId}\n${threadId}`;
}


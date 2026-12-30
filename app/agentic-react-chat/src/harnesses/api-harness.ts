import { getLastPrompts, getTurnReasoning, getTurnsSinceSummary, getTurnText } from '../turns.js';
import type {
    AgentEvent,
    AgentHarness,
    AgentRunRequest,
    AgentSession,
    AgentSessionOptions,
    ChatTurn,
    HarnessBilling,
    InferenceProvider,
    ProviderMessage,
    ToolCallRecord,
    ToolCallResult,
    ToolDefinition,
    ToolExecutionContext,
    TurnPart,
} from '../types.js';
import {
    fitMessages, getCompactionThreshold, getMaxSummaryTokens, isContextOverflow, SUMMARY_PROMPT,
} from './compaction.js';
import { CLAUDE_API_ICON, OPENAI_API_ICON } from './harness-icons.js';
import {
    DEFAULT_TOOL_RESULT_BUDGET,
    estimateMessageTokens,
    estimateTokens,
    getContextTokens,
    getToolResultBudget,
    limitToolResult,
    type ToolResultBudget,
} from './tool-result-limit.js';

const SPAWN_AGENT_TOOL = {
    name: 'spawn_agent',
    description: 'Runs a task in a subagent: a fresh agent with your tools but none of this conversation, '
        + 'which works on the task and returns its report. Use it for self-contained work whose details would '
        + 'clutter this conversation.',
    parameters: {
        type: 'object',
        properties: {
            name: { type: 'string', description: 'Short name for the subagent, e.g. "test runner".' },
            task: { type: 'string', description: 'Complete instructions; the subagent sees nothing else.' },
        },
        required: ['task'],
    },
};

/** Least share of the context window that messages since a compaction must take before another, so
 *  that a long summary or prompt doesn't cause one after every step. */
const MIN_COMPACTED_SHARE = 1 / 8;
/** How much shorter each attempt to summarize is after one that was too long. */
const OVERFLOW_RETRY_SHARE = 0.6;
const MIN_SUMMARIZED_TOKENS = 500;

/** Default icons by provider id. */
const DEFAULT_ICONS: Partial<Record<string, string>> = { openai: OPENAI_API_ICON, anthropic: CLAUDE_API_ICON };

/** Options for `makeApiHarness`. */
export interface ApiHarnessOptions {
    /** Display name in the model picker and harness settings (default: the provider's id). */
    name?: string;
    /** `AgentHarness.icon` (default: `OPENAI_API_ICON` or `CLAUDE_API_ICON` for the provider ids
     *  `openai` and `anthropic`). */
    icon?: string;
    /** Offers the model a `spawn_agent` tool that runs a task in a subagent, which gets a conversation
     *  of its own. */
    subagents?: boolean;
    /** `AgentHarness.getBilling`'s answer, e.g. `{ kind: 'unmetered' }` for a local server. */
    billing?: HarnessBilling;
}

/** Abort reason of a run interrupted to deliver a follow-up message: subagents finish first. */
export class FollowupInterrupt extends Error {}

type WireToolCall = NonNullable<ProviderMessage['toolCalls']>[number];

/** Wraps an inference API in an `AgentHarness` that runs the tool loop itself, keeping each
 *  conversation's wire history append-only so servers can reuse their KV cache. */
export function makeApiHarness(provider: InferenceProvider, options: ApiHarnessOptions = {}): AgentHarness {
    const { billing } = options;
    const subagents = !!options.subagents;
    return {
        id: provider.id,
        name: options.name,
        icon: options.icon ?? DEFAULT_ICONS[provider.id],
        getCapabilities: () => provider.getCapabilities?.() ?? {},
        listModels: provider.listModels?.bind(provider),
        ...billing && { getBilling: async () => billing },
        openSession: session => makeApiSession(provider, session, subagents),
        async generateText(request) {
            let text = '';
            const stream = provider.streamChat({
                messages: [
                    { role: 'system', content: request.system },
                    { role: 'user', content: request.prompt },
                ],
                maxTokens: request.maxTokens,
                signal: request.signal,
            });
            for await (const event of stream) {
                if (event.kind === 'content') {
                    text += event.text;
                }
            }
            return text;
        },
    };
}

function makeApiSession(
    provider: InferenceProvider,
    options: AgentSessionOptions,
    subagents: boolean,
): AgentSession {
    const toolSpecs = [
        ...options.tools.map(({ name, description, parameters }) => ({ name, description, parameters })),
        ...subagents ? [SPAWN_AGENT_TOOL] : [],
    ];
    const toolMap = new Map(options.tools.map(tool => [tool.name, tool]));
    /** The exact messages each assistant turn sent and received, replayed to keep the prefix. */
    let turnWireMessages = new Map<string, ProviderMessage[]>();
    const subagentStops = new Map<string, AbortController>();

    return {
        run,
        stopAgent: agentId => subagentStops.get(agentId)?.abort(new Error('the user stopped this subagent')),
    };

    async function* run(request: AgentRunRequest): AsyncGenerator<AgentEvent> {
        const { context } = request;
        const { signal } = context;
        const messages = buildMessages(request.history);
        const recorded: ProviderMessage[] = [];
        /** The context size the provider last reported, and the length of `messages` it covers. */
        let measured: { tokens: number; messageCount: number } | undefined;
        /** How many of `messages` a compaction made. */
        let compactedCount = 0;

        if (request.compact) {
            if (canCompact()) {
                yield* compact();
            } else {
                yield { kind: 'notice', text: 'There is nothing to compact yet.' };
            }
            return;
        }
        try {
            for (let round = 0; ; round += 1) {
                if (round > 0) {
                    yield { kind: 'step_end' };
                    if (signal.aborted) {
                        break;
                    }
                }
                if (isFilling() && canCompact()) {
                    yield* compact();
                    if (signal.aborted) {
                        break;
                    }
                }

                let content = '';
                let reasoning = '';
                const toolCalls: WireToolCall[] = [];
                let finish = 'stop';
                let reportedTokens: number | undefined;
                try {
                    const stream = provider.streamChat({
                        messages: [...messages],
                        tools: toolSpecs.length > 0 ? toolSpecs : undefined,
                        model: request.model,
                        effort: request.effort,
                        temperature: request.temperature,
                        maxTokens: request.maxTokens,
                        signal,
                    });
                    for await (const event of stream) {
                        if (event.kind === 'tool_call') {
                            const call = { id: event.id, name: event.name, arguments: event.arguments };
                            toolCalls.push(call);
                            yield { kind: 'tool_start', ...call };
                        } else if (event.kind === 'done') {
                            finish = event.finish;
                            reportedTokens = getContextTokens(event.metrics);
                            yield { kind: 'metrics', metrics: event.metrics };
                        } else {
                            if (event.kind === 'content') {
                                content += event.text;
                            } else if (event.kind === 'reasoning') {
                                reasoning += event.text;
                            }
                            yield event;
                        }
                        if (signal.aborted) {
                            break;
                        }
                    }
                } catch (error) {
                    // Providers may throw on abort, which stops the run like a cancelled response.
                    if (!signal.aborted) {
                        const hasOutput = content || reasoning || toolCalls.length > 0;
                        if (!hasOutput && isContextOverflow(error) && canCompact()) {
                            // The window is smaller, or the messages are longer, than was thought
                            yield* compact(error);
                            continue;
                        }
                        // Retry redoes this failed response, so drop the calls it never ran.
                        if (content || reasoning) {
                            push(makeAssistantWireMessage(content, reasoning, []));
                        }
                        for (const call of toolCalls) {
                            yield { kind: 'tool_discard', id: call.id };
                        }
                        throw error;
                    }
                }

                const cancelled = finish === 'cancel';
                if (content || reasoning || toolCalls.length > 0) {
                    push(makeAssistantWireMessage(content, reasoning, toolCalls));
                }
                if (reportedTokens !== undefined) {
                    measured = { tokens: reportedTokens, messageCount: messages.length };
                }
                for (const [index, call] of toolCalls.entries()) {
                    const budget = getToolResultBudget(request.maxContext, estimateContextTokens(), request.maxTokens,
                        toolCalls.length - index);
                    const result = cancelled || signal.aborted
                        ? limitToolResult(makeNotRunResult(signal), budget)
                        : yield* runToolCall(call, request, budget);
                    yield { kind: 'tool_end', id: call.id, result };
                    push({ role: 'tool', toolCallId: call.id, content: result.text, pictures: result.pictures });
                }
                if (cancelled || signal.aborted || toolCalls.length === 0) {
                    break;
                }
            }
        } finally {
            if (recorded.length > 0) {
                turnWireMessages.set(context.turnId, recorded);
            }
        }

        function push(message: ProviderMessage): void {
            messages.push(message);
            recorded.push(message);
        }

        /** Whether too little room is left in the context window, unless a compaction just now left
         *  no more than this. */
        function isFilling(): boolean {
            const { maxContext, maxTokens } = request;
            return maxContext !== undefined
                && estimateContextTokens() > getCompactionThreshold(maxContext, maxTokens)
                && (compactedCount === 0
                    || estimateMessageTokens(messages.slice(compactedCount)) > maxContext * MIN_COMPACTED_SHARE);
        }

        /** Whether the model did anything since the last compaction. */
        function canCompact(): boolean {
            return messages.slice(compactedCount).some(message => message.role === 'assistant');
        }

        /** Replaces `messages` by a summary, keeping the user's latest messages. */
        async function* compact(overflow?: unknown): AsyncGenerator<AgentEvent> {
            yield { kind: 'compaction', running: true };
            const isStart = messages.at(-1)?.role === 'user';
            const end = messages.findLastIndex(message => message.role !== 'user') + 1;
            const summary = yield* summarize(messages.slice(0, end), !!overflow);
            if (signal.aborted) {
                return;
            }
            yield { kind: 'compaction', summary };
            const prompts = getLastPrompts(request.history).flatMap(turn => convertTurn(turn, provider.id));
            const system = messages.filter(message => message.role === 'system');
            messages.length = 0;
            // In the order of `getTurnsSinceSummary`, for later runs
            messages.push(...system, ...isStart
                ? [makeSummaryMessage(summary), ...prompts]
                : [...prompts, makeSummaryMessage(summary)]);
            compactedCount = messages.length;
            recorded.length = 0;
            measured = undefined;
            yield { kind: 'metrics', metrics: { contextTokens: estimateContextTokens() } };
        }

        /** Has the model summarize `old`, the start of `messages`. */
        async function* summarize(
            old: readonly ProviderMessage[],
            didOverflow: boolean,
        ): AsyncGenerator<AgentEvent, string> {
            const { maxContext, model, effort, temperature } = request;
            const maxTokens = getMaxSummaryTokens(maxContext);
            const question: ProviderMessage = { role: 'user', content: SUMMARY_PROMPT };
            const estimate = estimateMessageTokens(old);
            /** How much the model's tokens and our estimates differ. */
            const density = estimateContextTokens() / Math.max(1, estimateMessageTokens(messages));
            const room = maxContext === undefined
                ? estimate
                : (maxContext - maxTokens - estimateMessageTokens([question])) / density;
            // Short enough at first, usually whole, so that the server can reuse what it has cached
            for (let limit = Math.min(estimate, room) * (didOverflow ? OVERFLOW_RETRY_SHARE : 1); ;
                limit *= OVERFLOW_RETRY_SHARE) {
                try {
                    let text = '';
                    const stream = provider.streamChat({
                        messages: [...fitMessages(old, limit), question],
                        tools: toolSpecs.length > 0 ? toolSpecs : undefined,
                        model, effort, temperature, maxTokens, signal,
                    });
                    for await (const event of stream) {
                        if (event.kind === 'content') {
                            text += event.text;
                        } else if (event.kind === 'done') {
                            yield { kind: 'metrics', metrics: event.metrics };
                        }
                    }
                    if (text.trim() || signal.aborted) {
                        return text.trim();
                    }
                    throw new Error('The model gave no summary when the conversation had to be compacted.');
                } catch (error) {
                    if (signal.aborted) {
                        return '';
                    }
                    if (!isContextOverflow(error) || limit < MIN_SUMMARIZED_TOKENS) {
                        throw error;
                    }
                }
            }
        }

        /** Estimates the tokens in `messages`, from the size the provider last reported if any. */
        function estimateContextTokens(): number {
            return measured
                ? measured.tokens + estimateMessageTokens(messages.slice(measured.messageCount))
                : estimateMessageTokens(messages) + estimateTokens(JSON.stringify(toolSpecs));
        }
    }

    /** Runs `call`, shortening its result to fit `budget`. */
    async function* runToolCall(
        call: WireToolCall,
        request: AgentRunRequest,
        budget: ToolResultBudget,
    ): AsyncGenerator<AgentEvent, ToolCallResult> {
        return subagents && call.name === SPAWN_AGENT_TOOL.name
            ? limitToolResult(yield* runSubagent(call, request), budget)
            : await executeToolCall(toolMap.get(call.name), call, request.context, budget);
    }

    /** Runs a `spawn_agent` call in a fresh session, reporting its events as those of `call.id`. */
    async function* runSubagent(
        call: WireToolCall,
        request: AgentRunRequest,
    ): AsyncGenerator<AgentEvent, ToolCallResult> {
        const agentId = call.id;
        const name = typeof call.arguments.name === 'string' ? call.arguments.name : undefined;
        const task: ChatTurn = { id: `${agentId}/task`, role: 'user',
            parts: [{ kind: 'text', text: String(call.arguments.task ?? '') }], createdAt: Date.now() };
        const stop = new AbortController();
        subagentStops.set(agentId, stop);
        const { signal } = request.context;
        const removeAbortListener = makeAbortListener(signal, () => {
            if (!(signal.reason instanceof FollowupInterrupt)) {
                stop.abort(signal.reason);
            }
        });
        const child = makeApiSession(provider, { ...options, threadId: `${options.threadId}/${agentId}` }, false);
        let report = '';
        let failure: unknown;
        const { model } = request;
        yield { kind: 'agent_start', agentId, parentToolCallId: call.id, name, model, prompt: getTurnText(task) };
        try {
            const context = makeChildContext(request.context, stop.signal, agentId);
            for await (const event of child.run({ ...request, history: [task], context })) {
                report += event.kind === 'content' ? event.text : '';
                yield { ...event, agentId };
            }
        } catch (error) {
            failure = error;
        } finally {
            removeAbortListener();
            subagentStops.delete(agentId);
        }
        const status = stop.signal.aborted ? 'stopped' : failure ? 'failed' : 'done';
        yield { kind: 'agent_end', agentId, status };
        if (status === 'done') {
            return { ok: true, text: report };
        }
        const why = status === 'stopped' ? describeStop(stop.signal) : String(failure);
        return { ok: false, text: `The subagent ${status}: ${why}. Its partial report: ${report || '(none)'}` };
    }

    /** Builds wire messages for `history`, forgetting cached turns that are no longer in it. */
    function buildMessages(history: readonly ChatTurn[]): ProviderMessage[] {
        const messages: ProviderMessage[] = [];
        if (options.systemPrompt.length > 0) {
            messages.push({ role: 'system', content: options.systemPrompt });
        }
        const kept = new Map<string, ProviderMessage[]>();
        const { prompts, summary, turns } = getTurnsSinceSummary(history);
        messages.push(...prompts.flatMap(turn => convertTurn(turn, provider.id)));
        if (summary) {
            messages.push(makeSummaryMessage(summary));
        }
        for (const turn of turns) {
            const cached = turnWireMessages.get(turn.id);
            if (cached && cached.length > 0) {
                kept.set(turn.id, cached);
                messages.push(...cached);
            } else {
                messages.push(...convertTurn(turn, provider.id));
            }
        }
        turnWireMessages = kept;
        return messages;
    }
}

/** Converts `turn` to wire messages: for an assistant turn, a message for each stretch of text,
 *  reasoning and tool calls, followed by the calls' results. Leaves out reasoning that another
 *  harness than `harnessId` did. */
function convertTurn(turn: ChatTurn, harnessId: string): ProviderMessage[] {
    if (turn.role === 'user') {
        return [{ role: 'user', content: getTurnText(turn), pictures: turn.pictures }];
    }
    const seesReasoning = turn.harness === undefined || turn.harness === harnessId;
    const messages: ProviderMessage[] = [];
    let said: TurnPart[] = [];
    let calls: ToolCallRecord[] = [];
    for (const part of turn.parts) {
        if (part.kind === 'tool') {
            calls.push(part.call);
        } else if (part.kind === 'text' || (part.kind === 'reasoning' && seesReasoning)) {
            if (calls.length > 0) {
                flush();
            }
            said.push(part);
        }
    }
    flush();
    return messages;

    function flush() {
        const content = getTurnText({ parts: said });
        const reasoning = getTurnReasoning({ parts: said });
        if (content || reasoning || calls.length > 0) {
            messages.push(makeAssistantWireMessage(content, reasoning, 
                calls.map(({ id, name, arguments: args }) => ({ id, name, arguments: args }))));
        }
        for (const call of calls) {
            const { text = '', note, pictures } = call.result ?? {};
            messages.push({ role: 'tool', toolCallId: call.id, content: text, pictures, ...note && { note } });
        }
        said = [];
        calls = [];
    }
}

/** Runs `call` with `tool`, timing it, turning a missing tool or an exception into a failed
 *  result, and shortening the result to fit its estimated token budget. */
export async function executeToolCall(
    tool: ToolDefinition | undefined,
    call: Pick<WireToolCall, 'name' | 'arguments'>,
    ctx: ToolExecutionContext,
    budget = DEFAULT_TOOL_RESULT_BUDGET,
): Promise<ToolCallResult> {
    if (!tool) {
        return limitToolResult({ ok: false, text: `Unknown tool: ${call.name}` }, budget);
    }
    const t0 = performance.now();
    let result: ToolCallResult;
    try {
        const res = await tool.execute(call.arguments, ctx);
        const ms = res.ms ?? Math.max(0, Math.round(performance.now() - t0));
        result = { ...res, ms };
    } catch (err) {
        const ms = Math.max(0, Math.round(performance.now() - t0));
        result = {
            ok: false,
            text: err instanceof Error ? err.message : String(err),
            ms,
        };
    }
    return limitToolResult(result, budget);
}

/** Copies `context` for work with its own `signal`, which also cancels the questions it asks. */
export function makeChildContext(
    context: ToolExecutionContext,
    signal: AbortSignal,
    turnId = context.turnId,
): ToolExecutionContext {
    const askUser: ToolExecutionContext['askUser'] = (input, questionSignal) => (
        context.askUser(input, questionSignal ?? signal)
    );
    return { ...context, turnId, signal, askUser };
}

/** Calls `onAbort` when `signal` aborts (now, if it has), returning a function that stops it. */
export function makeAbortListener(signal: AbortSignal, onAbort: () => void): () => void {
    if (signal.aborted) {
        onAbort();
    }
    signal.addEventListener('abort', onAbort, { once: true });
    return () => signal.removeEventListener('abort', onAbort);
}

/** The result of a tool call that `signal` stopped before it ran. */
export function makeNotRunResult(signal: AbortSignal): ToolCallResult {
    return { ok: false, text: `Not run: ${describeStop(signal)}.` };
}

/** Explains to the agent why `signal` stopped its run, from the abort reason when it is an `Error`. */
export function describeStop(signal: AbortSignal): string {
    return signal.reason instanceof Error ? signal.reason.message : 'the run was stopped before this tool started';
}

function makeSummaryMessage(summary: string): ProviderMessage {
    return { role: 'user', content: `[This summary replaces the conversation so far, which filled your context `
        + `window. Go on from here without mentioning it.]\n\n${summary}` };
}

function makeAssistantWireMessage(content: string, reasoning: string, toolCalls: WireToolCall[]): ProviderMessage {
    const msg: ProviderMessage = { role: 'assistant', content };
    if (reasoning.length > 0) {
        msg.reasoning = reasoning;
    }
    if (toolCalls.length > 0) {
        msg.toolCalls = toolCalls;
    }
    return msg;
}

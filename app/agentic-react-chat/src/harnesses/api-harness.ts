import { t } from '../i18n.js';
import type {
    AgentEvent,
    AgentHarness,
    AgentRunRequest,
    AgentSession,
    AgentSessionOptions,
    ChatTurn,
    InferenceProvider,
    ProviderMessage,
    ToolCallResult,
    ToolDefinition,
    ToolExecutionContext,
} from '../types.js';

const DEFAULT_MAX_TOOL_ROUNDS = 20;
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

/** Options for `makeApiHarness`. */
export interface ApiHarnessOptions {
    /** Most model calls in one turn before it stops with a notice (default 20). */
    maxToolRounds?: number;
    /** Offers the model a `spawn_agent` tool that runs a task in a subagent, shown under the call. */
    subagents?: boolean;
}

/** Abort reason of a run interrupted to deliver a follow-up message: subagents finish first. */
export class FollowupInterrupt extends Error {}

type WireToolCall = NonNullable<ProviderMessage['toolCalls']>[number];

/** Wraps an inference API in an `AgentHarness` that runs the tool loop itself, keeping each
 *  conversation's wire history append-only so servers can reuse their KV cache. */
export function makeApiHarness(provider: InferenceProvider, options: ApiHarnessOptions = {}): AgentHarness {
    const settings = {
        maxToolRounds: options.maxToolRounds ?? DEFAULT_MAX_TOOL_ROUNDS,
        subagents: !!options.subagents,
    };
    return {
        id: provider.id,
        getCapabilities: () => provider.getCapabilities?.() ?? {},
        listModels: provider.listModels?.bind(provider),
        openSession: session => makeApiSession(provider, session, settings),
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
    settings: { maxToolRounds: number; subagents: boolean },
): AgentSession {
    const { maxToolRounds } = settings;
    const toolSpecs = [
        ...options.tools.map(({ name, description, parameters }) => ({ name, description, parameters })),
        ...settings.subagents ? [SPAWN_AGENT_TOOL] : [],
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
        let reachedToolRoundLimit = false;

        try {
            for (let round = 0; round < maxToolRounds; round += 1) {
                if (round > 0) {
                    yield { kind: 'step_end' };
                    if (signal.aborted) {
                        break;
                    }
                }

                let content = '';
                let reasoning = '';
                const toolCalls: WireToolCall[] = [];
                let finish = 'stop';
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
                for (const call of toolCalls) {
                    const result = cancelled || signal.aborted
                        ? makeNotRunResult(signal)
                        : yield* runToolCall(call, request);
                    yield { kind: 'tool_end', id: call.id, result };
                    push({ role: 'tool', toolCallId: call.id, content: result.text, pictures: result.pictures });
                }
                if (cancelled || signal.aborted || toolCalls.length === 0) {
                    break;
                }
                reachedToolRoundLimit = round === maxToolRounds - 1;
            }

            if (reachedToolRoundLimit) {
                yield { kind: 'notice', text: t('Reached maximum tool rounds ({max}).', { max: maxToolRounds }) };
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
    }

    async function* runToolCall(
        call: WireToolCall,
        request: AgentRunRequest,
    ): AsyncGenerator<AgentEvent, ToolCallResult> {
        return settings.subagents && call.name === SPAWN_AGENT_TOOL.name
            ? yield* runSubagent(call, request)
            : await executeToolCall(toolMap.get(call.name), call, request.context);
    }

    /** Runs a `spawn_agent` call in a fresh session, reporting its events as those of `call.id`. */
    async function* runSubagent(
        call: WireToolCall,
        request: AgentRunRequest,
    ): AsyncGenerator<AgentEvent, ToolCallResult> {
        const agentId = call.id;
        const name = typeof call.arguments.name === 'string' ? call.arguments.name : undefined;
        const task: ChatTurn = { id: `${agentId}/task`, role: 'user', content: String(call.arguments.task ?? ''),
            createdAt: Date.now() };
        const stop = new AbortController();
        subagentStops.set(agentId, stop);
        const { signal } = request.context;
        const removeAbortListener = makeAbortListener(signal, () => {
            if (!(signal.reason instanceof FollowupInterrupt)) {
                stop.abort(signal.reason);
            }
        });
        const child = makeApiSession(provider, { ...options, threadId: `${options.threadId}/${agentId}` },
            { maxToolRounds, subagents: false });
        let report = '';
        let failure: unknown;
        yield { kind: 'agent_start', agentId, parentToolCallId: call.id, name, model: request.model };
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
        for (const turn of history) {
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

/** Converts `turn` to wire messages, without reasoning that another harness than `harnessId` did. */
function convertTurn(turn: ChatTurn, harnessId: string): ProviderMessage[] {
    if (turn.role === 'user') {
        return [{ role: 'user', content: turn.content, pictures: turn.pictures }];
    }
    const reasoning = turn.harness === undefined || turn.harness === harnessId ? turn.reasoning : undefined;
    const reply: ProviderMessage = { role: 'assistant', content: turn.content, reasoning };
    if (!turn.toolCalls?.length) {
        return [reply];
    }
    const messages: ProviderMessage[] = [
        {
            role: 'assistant',
            content: '',
            toolCalls: turn.toolCalls.map(({ id, name, arguments: args }) => ({ id, name, arguments: args })),
        },
        ...turn.toolCalls.map((call): ProviderMessage => ({
            role: 'tool',
            toolCallId: call.id,
            content: call.result?.text ?? '',
            pictures: call.result?.pictures,
        })),
    ];
    if (turn.content || reasoning) {
        messages.push(reply);
    }
    return messages;
}

/** Runs `call` with `tool`, timing it and turning a missing tool or an exception into a failed
 *  result. */
export async function executeToolCall(
    tool: ToolDefinition | undefined,
    call: Pick<WireToolCall, 'name' | 'arguments'>,
    ctx: ToolExecutionContext,
): Promise<ToolCallResult> {
    if (!tool) {
        return { ok: false, text: `Unknown tool: ${call.name}` };
    }
    const t0 = performance.now();
    try {
        const res = await tool.execute(call.arguments, ctx);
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

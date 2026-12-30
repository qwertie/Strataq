import type {
    AccountInfo,
    CanUseTool,
    EffortLevel as ClaudeEffort,
    Options,
    PermissionMode,
    Query,
    SDKControlInitializeResponse,
    SDKMessage,
    SDKUserMessage,
} from '@anthropic-ai/claude-agent-sdk';
import type { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';

import { executeToolCall, makeAbortListener, makeNotRunResult } from '../harnesses/api-harness.js';
import { makeAsyncQueue, type AsyncQueue } from '../harnesses/async-queue.js';
import type {
    AgentEvent,
    AgentHarness,
    AgentRunRequest,
    AgentSession,
    AgentSessionOptions,
    EffortLevel,
    HarnessBilling,
    ImageAttachment,
    ModelInfo,
    SavedSession,
    SubagentStatus,
    ToolCallResult,
    ToolExecutionContext,
} from '../types.js';
import { findSeenTurnIds, planHarnessInput } from './handoff.js';
import {
    askPermission, assertSubscription, formatPlanName, getEnvWithout, getLocalFolder, NOTHING_TO_COMPACT,
    toRecord,
} from './harness-utils.js';

const TOOL_SERVER = 'arc';
const CLAUDE_EFFORTS: readonly ClaudeEffort[] = ['low', 'medium', 'high', 'xhigh', 'max'];
/** Claude Code's tools that start or resume subagents (it also reports long-running commands as
 *  tasks). */
const AGENT_TOOLS = ['Agent', 'Task', 'SendMessage'];
const CLAUDE_SIGN_IN = 'claude auth login';
/** Variables that make Claude Code bill an API key instead of the signed-in subscription. */
const API_KEY_VARIABLES = ['ANTHROPIC_API_KEY', 'ANTHROPIC_AUTH_TOKEN'];
const CLOUD_NAMES: Partial<Record<NonNullable<AccountInfo['apiProvider']>, string>> = {
    bedrock: 'Amazon Bedrock',
    vertex: 'Google Vertex AI',
    foundry: 'Microsoft Foundry',
};

/** Options for `makeClaudeCodeHarness`. */
export interface ClaudeCodeHarnessOptions {
    /** Default `'claude-code'`. */
    id?: string;
    /** Default `'Claude Code'`. */
    name?: string;
    /** Working folder for runs without one (default: the process's). */
    cwd?: string;
    /** Claude Code's permission mode (default `'default'`, which asks the user in a question card
     *  before using tools that need permission). */
    permissionMode?: PermissionMode;
    /** Refuses to run unless Claude Code uses a subscription (e.g. Claude Max) rather than an API
     *  key or a cloud; also hides `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` from it. */
    requireSubscription?: boolean;
    /** More Agent SDK options, e.g. `settingSources` or `pathToClaudeCodeExecutable`. */
    sdkOptions?: Partial<Options>;
    /** Replaces the Agent SDK's `query` (for tests). */
    query?: ClaudeQueryFunction;
}

/** The part of the Agent SDK's `query` that the harness uses. */
export type ClaudeQueryFunction = (params: { prompt: AsyncIterable<SDKUserMessage>; options?: Options }) => ClaudeQuery;

/** The part of the Agent SDK's `Query` that the harness uses. */
export type ClaudeQuery = AsyncIterable<SDKMessage>
    & Pick<Query, 'interrupt' | 'setModel' | 'applyFlagSettings' | 'initializationResult' | 'stopTask' | 'close'>;

/** Wraps Claude Code (through the Claude Agent SDK, an optional peer dependency) in an
 *  `AgentHarness`. Each conversation keeps a Claude Code process with its own session, which runs
 *  Claude Code's own tools; the chat's tools are offered as the MCP server `arc`. */
export function makeClaudeCodeHarness(options: ClaudeCodeHarnessOptions = {}): AgentHarness {
    const name = options.name ?? 'Claude Code';
    const sdkOptions: Partial<Options> = options.requireSubscription
        ? { ...options.sdkOptions, env: getEnvWithout(options.sdkOptions?.env ?? process.env, API_KEY_VARIABLES) }
        : options.sdkOptions ?? {};
    /** Claude Code's reply to `initialize`, which lists the models and describes the account. */
    let init: Promise<SDKControlInitializeResponse> | undefined;
    return {
        id: options.id ?? 'claude-code',
        name,
        signInCommand: CLAUDE_SIGN_IN,
        async listModels(): Promise<ModelInfo[]> {
            const { models: listed } = await probeClaude();
            return listed.map((model, index) => ({
                id: model.value,
                name: model.displayName,
                isDefault: model.value === 'default' || (index === 0 && !listed.some(m => m.value === 'default')),
                efforts: model.supportedEffortLevels,
            }));
        },
        async getBilling(fresh) {
            if (fresh) {
                init = undefined;
            }
            return toClaudeBilling((await probeClaude()).account);
        },
        openSession: session => makeClaudeSession(session),
    };

    /** Starts Claude Code just to read its reply to `initialize` (once, until `getBilling(true)`). */
    function probeClaude(): Promise<SDKControlInitializeResponse> {
        init ??= (async () => {
            const probe = (await loadQuery())({
                prompt: makeAsyncQueue<SDKUserMessage>(),
                options: { ...sdkOptions, cwd: options.cwd ?? sdkOptions.cwd },
            });
            try {
                return await probe.initializationResult();
            } finally {
                probe.close();
            }
        })().catch(error => {
            init = undefined;
            throw error;
        });
        return init;
    }

    async function loadQuery(): Promise<ClaudeQueryFunction> {
        return options.query ?? (await import('@anthropic-ai/claude-agent-sdk')).query;
    }

    function makeClaudeSession(session: AgentSessionOptions): AgentSession {
        let live: LiveQuery | undefined;
        /** The turns that Claude Code's session has. */
        let seen: string[] = [];
        /** Claude Code's session, which a new process can resume. */
        let { saved } = session;
        let sessionId = saved?.id;
        /** The context of the latest turn, which answers tool calls and permission requests. */
        let context: ToolExecutionContext | undefined;

        return {
            run,
            stopAgent(agentId) {
                void live?.query.stopTask(agentId);
            },
            close() {
                live?.query.close();
                live = undefined;
            },
        };

        async function* run(request: AgentRunRequest): AsyncGenerator<AgentEvent> {
            context = request.context;
            const cwd = getLocalFolder(request.context.workingFolder) ?? options.cwd ?? process.cwd();
            const resumed = live ? undefined : findSeenTurnIds(saved, request.history);
            const resume = resumed && saved;
            seen = live ? seen : resumed ?? [];
            const input = planHarnessInput(seen, request.history);
            if (request.compact && input.fresh) {
                yield NOTHING_TO_COMPACT;
                return;
            }
            // A compaction doesn't tell the session about turns that it missed
            if (!request.compact || seen.length === request.history.length) {
                seen = [...request.history.map(turn => turn.id), request.context.turnId];
            }
            let hasOutput = false;
            try {
                const current = await prepareQuery(input.fresh, cwd, request, resume);
                // A turn the agent started on its own ends first
                await current.pump.whenIdle();
                const turn = current.pump.beginTurn();
                current.input.push(request.compact
                    ? makeUserMessage('/compact', [])
                    : makeUserMessage(input.text, input.pictures));
                save();
                const events = readTurn(turn, request.context.signal, () => void current.query.interrupt());
                for await (const event of events) {
                    hasOutput = true;
                    yield event;
                }
            } catch (error) {
                // The next run starts a new Claude Code process
                live?.query.close();
                live = undefined;
                if (resume) {
                    saved = undefined;
                    if (!hasOutput && !request.context.signal.aborted) {
                        // The session may be gone, so start another one with a transcript
                        yield* run(request);
                        return;
                    }
                }
                throw error;
            }
        }

        /** Has the session saved with the turns it has seen, once Claude Code told its id. */
        function save(id = sessionId): void {
            sessionId = id;
            const lastTurnId = seen.at(-1);
            if (live && id && lastTurnId) {
                saved = { id, cwd: live.cwd, turnCount: seen.length, lastTurnId };
                session.onSave?.(saved);
            }
        }

        /** Gets a query with `request`'s model and effort, starting one if `fresh` or none runs. */
        async function prepareQuery(
            fresh: boolean, cwd: string, request: AgentRunRequest, resume: SavedSession | undefined,
        ): Promise<LiveQuery> {
            const { model } = request;
            const effort = toClaudeEffort(request.effort);
            if (fresh || !live) {
                live?.query.close();
                if (!resume) {
                    saved = undefined;
                }
                sessionId = resume?.id;
                // Claude Code finds a session only in the folder where it began
                live = await start(resume?.cwd ?? cwd, model, effort, resume?.id);
                await addFolderIfNew(live, cwd);
            } else {
                if (model !== live.model) {
                    await live.query.setModel(model);
                }
                if (effort !== live.effort) {
                    await live.query.applyFlagSettings({ effortLevel: effort ?? null });
                }
                await addFolderIfNew(live, cwd);
            }
            return Object.assign(live, { model, effort });
        }

        async function start(
            cwd: string,
            model: string | undefined,
            effort: ClaudeEffort | undefined,
            resume: string | undefined,
        ): Promise<LiveQuery> {
            const input = makeAsyncQueue<SDKUserMessage>();
            const query = (await loadQuery())({
                prompt: input,
                options: {
                    ...sdkOptions,
                    cwd,
                    model,
                    effort,
                    resume,
                    includePartialMessages: true,
                    forwardSubagentText: true,
                    thinking: { type: 'adaptive', display: 'summarized' },
                    systemPrompt: { type: 'preset', preset: 'claude_code', append: session.systemPrompt },
                    permissionMode: options.permissionMode ?? 'default',
                    canUseTool,
                    ...session.tools.length > 0 && {
                        mcpServers: {
                            [TOOL_SERVER]: { type: 'sdk', name: TOOL_SERVER, instance: await makeToolServer() },
                        },
                    },
                },
            });
            const pump = startMessagePump(query, {
                onSessionId: save,
                onEvent: event => session.onEvent?.(event),
                onWake: (turn, notice) => session.onWake?.({
                    notice,
                    run(wakeContext, turnIds) {
                        context = wakeContext;
                        seen = [...seen, ...turnIds];
                        save();
                        return readTurn(turn, wakeContext.signal, () => void query.interrupt());
                    },
                }),
            });
            if (options.requireSubscription) {
                try {
                    const { account } = await query.initializationResult();
                    assertSubscription(toClaudeBilling(account), name, CLAUDE_SIGN_IN);
                } catch (error) {
                    query.close();
                    throw error;
                }
            }
            return { query, input, pump, cwd, addedFolders: [], model, effort };
        }

        /** Lets a running process work in `folder` too, since it can't change its own folder. The
         *  chat tells the agent about the change in the user's message. */
        async function addFolderIfNew(current: LiveQuery, folder: string): Promise<void> {
            if (folder === current.cwd || current.addedFolders.includes(folder)) {
                return;
            }
            const addedFolders = [...current.addedFolders, folder];
            // This replaces the flag settings' `permissions`, so it keeps the ones the harness
            // started with (a settings file named by `sdkOptions.settings` keeps its own).
            const started = typeof sdkOptions.settings === 'object' ? sdkOptions.settings.permissions : undefined;
            const additionalDirectories = [...started?.additionalDirectories ?? [], ...addedFolders];
            await current.query.applyFlagSettings({ permissions: { ...started, additionalDirectories } });
            current.addedFolders = addedFolders;
        }

        function getContext(): ToolExecutionContext {
            if (!context) {
                throw new Error('Claude Code called a tool outside a run.');
            }
            return context;
        }

        async function canUseTool(...[toolName, input, details]: Parameters<CanUseTool>): ReturnType<CanUseTool> {
            // The chat's own tools need no permission
            if (toolName.startsWith(`mcp__${TOOL_SERVER}__`)) {
                return { behavior: 'allow', updatedInput: input };
            }
            const answer = await askPermission(getContext(), {
                question: details.title ?? `Claude Code wants to use ${details.displayName ?? toolName}`,
                detail: details.description ?? JSON.stringify(input, null, 2),
            });
            if (!answer.allow) {
                return { behavior: 'deny', message: answer.reason };
            }
            const updatedPermissions = answer.always ? details.suggestions : undefined;
            return { behavior: 'allow', updatedInput: input, updatedPermissions };
        }

        /** Serves the chat's tools to Claude Code as an in-process MCP server. */
        async function makeToolServer(): Promise<McpServer> {
            const { McpServer: Server } = await import('@modelcontextprotocol/sdk/server/mcp.js');
            const { CallToolRequestSchema, ListToolsRequestSchema } = await import(
                '@modelcontextprotocol/sdk/types.js'
            );
            const server = new Server({ name: TOOL_SERVER, version: '1.0.0' }, { capabilities: { tools: {} } });
            server.server.setRequestHandler(ListToolsRequestSchema, async () => ({
                tools: session.tools.map(tool => ({
                    name: tool.name,
                    description: tool.description,
                    inputSchema: { type: 'object' as const, ...tool.parameters },
                })),
            }));
            server.server.setRequestHandler(CallToolRequestSchema, async ({ params }) => {
                const tool = session.tools.find(item => item.name === params.name);
                const call = { name: params.name, arguments: params.arguments ?? {} };
                const result = await executeToolCall(tool, call, getContext());
                return { content: toMcpContent(result), isError: !result.ok };
            });
            return server;
        }
    }
}

interface LiveQuery {
    query: ClaudeQuery;
    input: AsyncQueue<SDKUserMessage>;
    pump: MessagePump;
    /** The folder the process started in. */
    cwd: string;
    /** Folders the process was allowed to work in after it started. */
    addedFolders: string[];
    model: string | undefined;
    effort: ClaudeEffort | undefined;
}

/** What a turn of Claude Code yields: events, then the end of the turn. */
type TurnItem = { event: AgentEvent } | { end: TurnEnd };
/** The end of a turn: the main agent's tool calls that never got a result, and the error that
 *  ended it, if any. */
interface TurnEnd {
    unfinished: string[];
    error?: string;
}
/** What `makeTranslator` makes of a message, including notices of what woke the agent. */
type TranslatedItem = TurnItem | { notice: string };

/** Reads a Claude Code process's messages for its whole life, since it acts between runs too. */
interface MessagePump {
    /** Starts a turn for a message about to be sent; the turn's items go to the returned queue. */
    beginTurn(): AsyncQueue<TurnItem>;
    /** Resolves when no turn is in progress. */
    whenIdle(): Promise<void>;
}

/** Starts reading `query`'s messages. Those of the turn in progress go to its queue. Between
 *  turns, subagents' events go to `onEvent`, and the main agent's start a turn of its own, which
 *  goes to `onWake` with the notices of what woke it. */
function startMessagePump(query: ClaudeQuery, handlers: {
    /** Tells the id of Claude Code's session when it begins, and when it changes. */
    onSessionId(id: string): void;
    onEvent(event: AgentEvent): void;
    onWake(turn: AsyncQueue<TurnItem>, notice: string | undefined): void;
}): MessagePump {
    const translator = makeTranslator();
    let turn: AsyncQueue<TurnItem> | undefined;
    let idle = Promise.resolve();
    let markIdle = () => {};
    let notices: string[] = [];
    let stopped: { error: unknown } | undefined;
    let sessionId: string | undefined;
    void pump();
    return {
        beginTurn() {
            if (stopped) {
                throw stopped.error;
            }
            turn = startTurn();
            return turn;
        },
        whenIdle: () => idle,
    };

    async function pump(): Promise<void> {
        let failure: unknown = new Error('Claude Code stopped unexpectedly.');
        try {
            for await (const message of query) {
                if (message.type === 'system' && message.subtype === 'init' && message.session_id !== sessionId) {
                    sessionId = message.session_id;
                    handlers.onSessionId(sessionId);
                }
                for (const item of translator.translate(message)) {
                    route(item);
                }
            }
        } catch (error) {
            failure = error;
        }
        stopped = { error: failure };
        for (const event of translator.stopAgents()) {
            route({ event });
        }
        turn?.fail(failure);
        endTurn();
    }

    function route(item: TranslatedItem): void {
        if ('notice' in item) {
            // Only a turn the agent starts on its own needs to say what woke it
            if (!turn) {
                notices.push(item.notice);
            }
        } else if ('end' in item) {
            turn?.push(item);
            turn?.end();
            endTurn();
        } else if (item.event.agentId !== undefined && !turn) {
            handlers.onEvent(item.event);
        } else {
            if (!turn) {
                turn = startTurn();
                handlers.onWake(turn, notices.join('\n\n') || undefined);
                notices = [];
            }
            turn.push(item);
        }
    }

    function startTurn(): AsyncQueue<TurnItem> {
        idle = new Promise(resolve => {
            markIdle = resolve;
        });
        return makeAsyncQueue<TurnItem>();
    }

    function endTurn(): void {
        turn = undefined;
        markIdle();
    }
}

/** Yields the events of a turn until it ends, interrupting Claude Code when `signal` aborts. */
async function* readTurn(
    turn: AsyncIterable<TurnItem>,
    signal: AbortSignal,
    interrupt: () => void,
): AsyncGenerator<AgentEvent> {
    const removeAbortListener = makeAbortListener(signal, interrupt);
    try {
        for await (const item of turn) {
            if ('event' in item) {
                yield item.event;
                continue;
            }
            for (const id of item.end.unfinished) {
                yield { kind: 'tool_end', id, result: makeNotRunResult(signal) };
            }
            if (item.end.error !== undefined && !signal.aborted) {
                throw new Error(item.end.error);
            }
        }
    } finally {
        removeAbortListener();
    }
}

/** Translates Claude Code's messages into `AgentEvent`s. A subagent's `agentId` is its task id,
 *  which stays the same when SendMessage resumes it; its messages carry the id of the tool call
 *  that started its run. */
function makeTranslator() {
    /** Inputs of the Agent, Task and SendMessage calls, by call id. */
    const agentCalls = new Map<string, unknown>();
    /** Task ids of subagents, by the id of a call that started one of their runs. */
    const callTasks = new Map<string, string>();
    const agents = new Map<string, { name: string; background: boolean; running: boolean }>();
    /** Subagents whose text streams, whose messages' text is then a copy. */
    const streamingAgents = new Set<string>();
    // The main agent's turn in progress
    const thinkingBlocks = new Set<string>();
    const unfinishedTools = new Set<string>();
    let usage: ResponseUsage | undefined;
    /** Whether the next message that Claude Code makes up is the summary of a compaction. */
    let isSummaryNext = false;

    return { translate, stopAgents };

    function* translate(message: SDKMessage): Generator<TranslatedItem> {
        const parentId = ('parent_tool_use_id' in message && message.parent_tool_use_id) || undefined;
        const ownId = 'agent_id' in message && typeof message.agent_id === 'string' ? message.agent_id : undefined;
        const agentId = ownId || (parentId && (callTasks.get(parentId) ?? parentId)) || undefined;
        const agent = agentId ? { agentId } : {};
        if (message.type === 'stream_event') {
            const { event } = message;
            if (agentId) {
                streamingAgents.add(agentId);
            }
            if (event.type === 'content_block_start' && event.content_block.type === 'thinking') {
                thinkingBlocks.add(`${agentId}:${event.index}`);
            } else if (event.type === 'content_block_delta') {
                if (event.delta.type === 'text_delta') {
                    yield { event: { kind: 'content', text: event.delta.text, ...agent } };
                } else if (event.delta.type === 'thinking_delta') {
                    yield { event: { kind: 'reasoning', text: event.delta.thinking, ...agent } };
                }
            } else if (event.type === 'content_block_stop' && thinkingBlocks.delete(`${agentId}:${event.index}`)) {
                yield { event: { kind: 'reasoning_end', ...agent } };
            }
        } else if (message.type === 'assistant') {
            if (agentId) {
                // Only the size of a subagent's context: its messages may repeat a response's usage
                const contextTokens = sumContextTokens(message.message.usage);
                yield { event: { kind: 'metrics', metrics: { contextTokens }, agentId } };
            } else {
                usage = message.message.usage;
            }
            // Subagents' text comes whole rather than streamed
            const hasText = agentId !== undefined && !streamingAgents.has(agentId);
            for (const block of message.message.content) {
                if (hasText && block.type === 'text') {
                    yield { event: { kind: 'content', text: block.text, ...agent } };
                } else if (hasText && block.type === 'thinking') {
                    yield { event: { kind: 'reasoning', text: block.thinking, ...agent } };
                    yield { event: { kind: 'reasoning_end', ...agent } };
                } else if (block.type === 'tool_use' || block.type === 'mcp_tool_use'
                    || block.type === 'server_tool_use') {
                    if (!agentId) {
                        unfinishedTools.add(block.id);
                    }
                    if (AGENT_TOOLS.includes(block.name)) {
                        agentCalls.set(block.id, block.input);
                    }
                    const name = stripToolPrefix(block.name);
                    const args = toRecord(block.input);
                    yield { event: { kind: 'tool_start', id: block.id, name, arguments: args, ...agent } };
                }
            }
        } else if (message.type === 'system' && message.subtype === 'compact_boundary') {
            isSummaryNext = true;
        } else if (message.type === 'user' && message.isSynthetic && isSummaryNext) {
            isSummaryNext = false;
            const { content } = message.message;
            const summary = typeof content === 'string' ? content : describeContent(content);
            yield { event: { kind: 'compaction', summary, ...agent } };
        } else if (message.type === 'user' && Array.isArray(message.message.content)) {
            let hadResults = false;
            for (const block of message.message.content) {
                if (block.type === 'tool_result') {
                    hadResults = true;
                    const taskId = callTasks.get(block.tool_use_id);
                    // A background subagent's call returns at once, while it keeps working
                    if (!agentId && taskId && !agents.get(taskId)?.background) {
                        yield* endAgent(taskId, block.is_error ? 'failed' : 'done');
                    }
                    unfinishedTools.delete(block.tool_use_id);
                    const text = typeof block.content === 'string' ? block.content : describeContent(block.content);
                    const result = { ok: !block.is_error, text };
                    yield { event: { kind: 'tool_end', id: block.tool_use_id, result, ...agent } };
                } else if (block.type === 'text' && !agentId && message.origin?.kind === 'task-notification') {
                    yield { notice: block.text };
                }
            }
            if (!agentId && hadResults && unfinishedTools.size === 0) {
                yield { event: { kind: 'step_end' } };
            }
        } else if (message.type === 'system' && message.subtype === 'task_started'
            && (message.task_type === 'local_agent' || agentCalls.has(message.tool_use_id ?? ''))) {
            const { task_id: taskId } = message;
            const callId = message.tool_use_id ?? taskId;
            const background = !!message.is_backgrounded;
            const name = agents.get(taskId)?.name ?? (message.description || message.subagent_type || taskId);
            callTasks.set(callId, taskId);
            agents.set(taskId, { name, background, running: true });
            const prompt = message.prompt ?? findPrompt(agentCalls.get(callId));
            yield { event: { kind: 'agent_start', agentId: taskId, parentToolCallId: callId, name, prompt,
                background } };
        } else if (message.type === 'system' && message.subtype === 'task_notification'
            && agents.has(message.task_id)) {
            const { name, background } = agents.get(message.task_id)!;
            yield* endAgent(message.task_id, message.status === 'completed' ? 'done' : message.status);
            if (background) {
                const summary = message.summary ? `: ${message.summary}` : '.';
                yield { notice: `Background agent "${name}" ${message.status}${summary}` };
            }
        } else if (message.type === 'result') {
            if (usage) {
                const metrics = { promptTokens: sumPromptTokens(usage), outputTokens: message.usage.output_tokens,
                    contextTokens: sumContextTokens(usage) };
                yield { event: { kind: 'metrics', metrics } };
            }
            // Foreground subagents end with the turn
            for (const [taskId, state] of agents) {
                if (!state.background) {
                    yield* endAgent(taskId, 'stopped');
                }
            }
            const error = message.subtype === 'success'
                ? undefined
                : message.errors.join('\n') || `Claude Code failed (${message.subtype}).`;
            yield { end: { unfinished: [...unfinishedTools], error } };
            unfinishedTools.clear();
            thinkingBlocks.clear();
            usage = undefined;
        }
    }

    /** Ends every running subagent, e.g. because Claude Code stopped. */
    function* stopAgents(): Generator<AgentEvent> {
        for (const taskId of agents.keys()) {
            for (const item of endAgent(taskId, 'stopped')) {
                yield item.event;
            }
        }
    }

    function* endAgent(taskId: string, status: Exclude<SubagentStatus, 'running'>): Generator<{ event: AgentEvent }> {
        const state = agents.get(taskId);
        if (state?.running) {
            state.running = false;
            yield { event: { kind: 'agent_end', agentId: taskId, status } };
        }
    }
}

/** The token counts of a model response, as Claude Code reports them. */
interface ResponseUsage {
    input_tokens: number;
    output_tokens: number;
    cache_read_input_tokens?: number | null;
    cache_creation_input_tokens?: number | null;
}

function sumPromptTokens(usage: ResponseUsage): number {
    return usage.input_tokens + (usage.cache_read_input_tokens ?? 0) + (usage.cache_creation_input_tokens ?? 0);
}

function sumContextTokens(usage: ResponseUsage): number {
    return sumPromptTokens(usage) + usage.output_tokens;
}

/** Finds what an Agent, Task or SendMessage call asks of its subagent. */
function findPrompt(input: unknown): string | undefined {
    const fields = toRecord(input);
    const prompt = fields.prompt ?? fields.message ?? fields.content;
    return typeof prompt === 'string' ? prompt : undefined;
}

function makeUserMessage(text: string, pictures: readonly ImageAttachment[]): SDKUserMessage {
    return {
        type: 'user',
        parent_tool_use_id: null,
        message: {
            role: 'user',
            content: [{ type: 'text', text }, ...pictures.map(pictureToImageBlock)],
        },
    };
}

function pictureToImageBlock(picture: ImageAttachment) {
    const match = /^data:(image\/(?:png|jpeg|gif|webp));base64,(.*)$/s.exec(picture.url);
    const source = match
        ? { type: 'base64' as const, media_type: toMediaType(match[1]), data: match[2] }
        : { type: 'url' as const, url: picture.url };
    return { type: 'image' as const, source };
}

function toMediaType(mime: string): 'image/png' | 'image/jpeg' | 'image/gif' | 'image/webp' {
    return mime === 'image/jpeg' || mime === 'image/gif' || mime === 'image/webp' ? mime : 'image/png';
}

function toMcpContent(result: ToolCallResult) {
    return [
        { type: 'text' as const, text: result.text },
        ...(result.pictures ?? []).flatMap(picture => {
            const match = /^data:([^;]+);base64,(.*)$/s.exec(picture.url);
            return match ? [{ type: 'image' as const, mimeType: match[1], data: match[2] }] : [];
        }),
    ];
}

function toClaudeEffort(effort: EffortLevel | undefined): ClaudeEffort | undefined {
    return CLAUDE_EFFORTS.find(level => level === effort);
}

function stripToolPrefix(name: string): string {
    const prefix = `mcp__${TOOL_SERVER}__`;
    return name.startsWith(prefix) ? name.slice(prefix.length) : name;
}

function describeContent(content: unknown): string {
    if (!Array.isArray(content)) {
        return content === undefined ? '' : JSON.stringify(content);
    }
    return content.map(item => (typeof item !== 'object' || !item ? String(item)
        : 'text' in item ? String(item.text) : `[${'type' in item ? String(item.type) : 'content'}]`)).join('\n');
}

/** Tells how Claude Code is billed from the account it reports. */
export function toClaudeBilling(account: AccountInfo): HarnessBilling {
    const { apiProvider, apiKeySource, subscriptionType, email } = account;
    if (apiProvider === 'gateway') {
        return { kind: 'unknown', label: 'Enterprise gateway', account: email };
    } else if (apiProvider && apiProvider !== 'firstParty') {
        return { kind: 'metered', label: CLOUD_NAMES[apiProvider] ?? apiProvider };
    } else if (apiKeySource && apiKeySource !== 'none') {
        return { kind: 'metered', label: `API key (${apiKeySource})`, account: email };
    } else if (subscriptionType) {
        return {
            kind: 'subscription',
            label: `Claude ${formatPlanName(subscriptionType, ['claude', 'subscription'])}`,
            account: email,
        };
    }
    // Only tokenSource "none" shows that Claude Code isn't signed in
    return { kind: account.tokenSource === 'none' ? 'signedOut' : 'unknown', account: email };
}

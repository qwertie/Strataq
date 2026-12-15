import type {
    CanUseTool,
    EffortLevel as ClaudeEffort,
    Options,
    PermissionMode,
    Query,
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
    ImageAttachment,
    ModelInfo,
    SubagentStatus,
    ToolCallResult,
    ToolExecutionContext,
} from '../types.js';
import { planHarnessInput } from './handoff.js';
import { askPermission, toRecord } from './harness-utils.js';

const TOOL_SERVER = 'arc';
const CLAUDE_EFFORTS: readonly ClaudeEffort[] = ['low', 'medium', 'high', 'xhigh', 'max'];
/** Claude Code's tools that start subagents (it also reports long-running commands as tasks). */
const AGENT_TOOLS = ['Agent', 'Task'];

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
    let models: Promise<ModelInfo[]> | undefined;
    return {
        id: options.id ?? 'claude-code',
        name: options.name ?? 'Claude Code',
        listModels() {
            models ??= listClaudeModels().catch(error => {
                models = undefined;
                throw error;
            });
            return models;
        },
        openSession: session => makeClaudeSession(session),
    };

    async function listClaudeModels(): Promise<ModelInfo[]> {
        const probe = (await loadQuery())({ prompt: makeAsyncQueue<SDKUserMessage>(), options: options.sdkOptions });
        try {
            const { models: listed } = await probe.initializationResult();
            return listed.map((model, index) => ({
                id: model.value,
                name: model.displayName,
                isDefault: model.value === 'default' || (index === 0 && !listed.some(m => m.value === 'default')),
                efforts: model.supportedEffortLevels,
            }));
        } finally {
            probe.close();
        }
    }

    async function loadQuery(): Promise<ClaudeQueryFunction> {
        return options.query ?? (await import('@anthropic-ai/claude-agent-sdk')).query;
    }

    function makeClaudeSession(session: AgentSessionOptions): AgentSession {
        let live: LiveQuery | undefined;
        let seen: string[] = [];
        /** The run in progress, whose context answers tool calls and permission requests. */
        let context: ToolExecutionContext | undefined;
        const tasks = new Map<string, string>();

        return {
            run,
            stopAgent(agentId) {
                const taskId = tasks.get(agentId);
                if (taskId) {
                    void live?.query.stopTask(taskId);
                }
            },
            close() {
                live?.query.close();
                live = undefined;
            },
        };

        async function* run(request: AgentRunRequest): AsyncGenerator<AgentEvent> {
            context = request.context;
            const { signal } = request.context;
            const cwd = request.context.workingFolder ?? options.cwd ?? process.cwd();
            // A new Claude Code process has seen nothing
            const input = planHarnessInput(live?.cwd === cwd ? seen : [], request.history);
            seen = [...request.history.map(turn => turn.id), request.context.turnId];
            try {
                const current = await prepareQuery(input.fresh, cwd, request);
                current.input.push(makeUserMessage(input.text, input.pictures));
                const removeAbortListener = makeAbortListener(signal, () => void current.query.interrupt());
                try {
                    yield* readTurn(current.messages, signal, tasks);
                } finally {
                    removeAbortListener();
                }
            } catch (error) {
                // The next run starts a new Claude Code process
                live?.query.close();
                live = undefined;
                throw error;
            }
        }

        /** Gets a query with `request`'s model and effort, starting one if `fresh` or none runs. */
        async function prepareQuery(fresh: boolean, cwd: string, request: AgentRunRequest): Promise<LiveQuery> {
            const { model } = request;
            const effort = toClaudeEffort(request.effort);
            if (fresh || !live) {
                live?.query.close();
                tasks.clear();
                live = await start(cwd, model, effort);
            } else {
                if (model !== live.model) {
                    await live.query.setModel(model);
                }
                if (effort !== live.effort) {
                    await live.query.applyFlagSettings({ effortLevel: effort ?? null });
                }
            }
            return Object.assign(live, { model, effort });
        }

        async function start(
            cwd: string,
            model: string | undefined,
            effort: ClaudeEffort | undefined,
        ): Promise<LiveQuery> {
            const input = makeAsyncQueue<SDKUserMessage>();
            const query = (await loadQuery())({
                prompt: input,
                options: {
                    ...options.sdkOptions,
                    cwd,
                    model,
                    effort,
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
            return { query, input, messages: query[Symbol.asyncIterator](), cwd, model, effort };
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
    /** The query's messages, read turn by turn across runs. */
    messages: AsyncIterator<SDKMessage>;
    cwd: string;
    model: string | undefined;
    effort: ClaudeEffort | undefined;
}

/** Translates Claude Code's messages up to the end of the turn into `AgentEvent`s. A subagent's
 *  messages carry the id of the Agent tool call that started it, which becomes its `agentId`;
 *  `tasks` maps running subagents to their Claude Code task ids. The turn lasts until background
 *  subagents finish, since Claude Code then continues on its own. */
async function* readTurn(
    messages: AsyncIterator<SDKMessage>,
    signal: AbortSignal,
    tasks: Map<string, string>,
): AsyncGenerator<AgentEvent> {
    const thinkingBlocks = new Set<string>();
    const unfinishedTools = new Set<string>();
    const agentCalls = new Set<string>();
    const backgroundAgents = new Set<string>();
    let usage: { input_tokens: number; output_tokens: number; cache_read_input_tokens?: number | null;
        cache_creation_input_tokens?: number | null; } | undefined;
    while (true) {
        const next = await messages.next();
        if (next.done) {
            throw new Error('Claude Code stopped unexpectedly.');
        }
        const message = next.value;
        const agentId = ('parent_tool_use_id' in message && message.parent_tool_use_id) || undefined;
        const agent = agentId ? { agentId } : {};
        if (message.type === 'stream_event') {
            const { event } = message;
            if (event.type === 'content_block_start' && event.content_block.type === 'thinking') {
                thinkingBlocks.add(`${agentId}:${event.index}`);
            } else if (event.type === 'content_block_delta') {
                if (event.delta.type === 'text_delta') {
                    yield { kind: 'content', text: event.delta.text, ...agent };
                } else if (event.delta.type === 'thinking_delta') {
                    yield { kind: 'reasoning', text: event.delta.thinking, ...agent };
                }
            } else if (event.type === 'content_block_stop' && thinkingBlocks.delete(`${agentId}:${event.index}`)) {
                yield { kind: 'reasoning_end', ...agent };
            }
        } else if (message.type === 'assistant') {
            usage = agentId ? usage : message.message.usage;
            for (const block of message.message.content) {
                if (block.type === 'tool_use' || block.type === 'mcp_tool_use' || block.type === 'server_tool_use') {
                    if (!agentId) {
                        unfinishedTools.add(block.id);
                    }
                    if (AGENT_TOOLS.includes(block.name)) {
                        agentCalls.add(block.id);
                    }
                    const name = stripToolPrefix(block.name);
                    yield { kind: 'tool_start', id: block.id, name, arguments: toRecord(block.input), ...agent };
                }
            }
        } else if (message.type === 'user' && Array.isArray(message.message.content)) {
            let hadResults = false;
            for (const block of message.message.content) {
                if (block.type === 'tool_result') {
                    hadResults = true;
                    // A background subagent's call returns at once, while it keeps working
                    if (!agentId && !backgroundAgents.has(block.tool_use_id)) {
                        yield* endSubagent(block.tool_use_id, block.is_error ? 'failed' : 'done');
                    }
                    unfinishedTools.delete(block.tool_use_id);
                    const text = typeof block.content === 'string' ? block.content : describeContent(block.content);
                    yield { kind: 'tool_end', id: block.tool_use_id, result: { ok: !block.is_error, text }, ...agent };
                }
            }
            if (!agentId && hadResults && unfinishedTools.size === 0) {
                yield { kind: 'step_end' };
            }
        } else if (message.type === 'system' && message.subtype === 'task_started'
            && message.tool_use_id && agentCalls.has(message.tool_use_id)) {
            const { tool_use_id: id } = message;
            tasks.set(id, message.task_id);
            if (message.is_backgrounded) {
                backgroundAgents.add(id);
            }
            const name = message.subagent_type ?? message.description;
            yield { kind: 'agent_start', agentId: id, parentToolCallId: id, name };
        } else if (message.type === 'system' && message.subtype === 'task_notification' && message.tool_use_id) {
            backgroundAgents.delete(message.tool_use_id);
            yield* endSubagent(message.tool_use_id, message.status === 'completed' ? 'done' : message.status);
        } else if (message.type === 'result') {
            if (usage) {
                const promptTokens = usage.input_tokens + (usage.cache_read_input_tokens ?? 0)
                    + (usage.cache_creation_input_tokens ?? 0);
                yield { kind: 'metrics', metrics: { promptTokens, outputTokens: usage.output_tokens } };
            }
            if (backgroundAgents.size > 0 && !signal.aborted && message.subtype === 'success') {
                yield { kind: 'step_end' };
                continue;
            }
            for (const id of tasks.keys()) {
                yield* endSubagent(id, 'stopped');
            }
            for (const id of unfinishedTools) {
                yield { kind: 'tool_end', id, result: makeNotRunResult(signal) };
            }
            if (message.subtype !== 'success' && !signal.aborted) {
                throw new Error(message.errors.join('\n') || `Claude Code failed (${message.subtype}).`);
            }
            return;
        }
    }

    function* endSubagent(agentId: string, status: Exclude<SubagentStatus, 'running'>): Generator<AgentEvent> {
        if (tasks.delete(agentId)) {
            yield { kind: 'agent_end', agentId, status };
        }
    }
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

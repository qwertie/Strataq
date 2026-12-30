import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';

import { executeToolCall, makeAbortListener, makeNotRunResult } from '../harnesses/api-harness.js';
import { makeAsyncQueue } from '../harnesses/async-queue.js';
import type {
    AgentEvent,
    AgentHarness,
    AgentRunRequest,
    AgentSession,
    AgentSessionOptions,
    ChatTurn,
    EffortLevel,
    HarnessBilling,
    ModelInfo,
    SubagentStatus,
    ToolCallResult,
    ToolExecutionContext,
} from '../types.js';
import { findSeenTurnIds, planHarnessInput } from './handoff.js';
import {
    askPermission, assertSubscription, formatPlanName, getEnvWithout, getLocalFolder, NOTHING_TO_COMPACT,
    toRecord,
} from './harness-utils.js';

const EFFORT_LEVELS: readonly EffortLevel[] = ['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'];
/** How long Codex may take to exit by itself. */
const EXIT_TIMEOUT_MS = 2000;
const CODEX_SIGN_IN = 'codex login';
/** Variables that can make Codex bill an API key instead of the signed-in ChatGPT plan. */
const API_KEY_VARIABLES = ['OPENAI_API_KEY', 'CODEX_API_KEY'];

/** Options for `makeCodexHarness`. */
export interface CodexHarnessOptions {
    /** Default `'codex'`. */
    id?: string;
    /** Default `'Codex'`. */
    name?: string;
    /** Working folder for runs without one (default: the process's). */
    cwd?: string;
    /** Command that starts Codex (default `'codex'`) and its arguments (default `['app-server']`). */
    command?: string;
    args?: readonly string[];
    /** When Codex asks the user before acting (default `'on-request'`). */
    approvalPolicy?: 'untrusted' | 'on-request' | 'never';
    /** What Codex's commands may touch (default `'workspace-write'`). */
    sandbox?: 'read-only' | 'workspace-write' | 'danger-full-access';
    /** Refuses to run unless Codex is signed in with a ChatGPT plan rather than an API key or a
     *  cloud; also hides `OPENAI_API_KEY` and `CODEX_API_KEY` from it. */
    requireSubscription?: boolean;
    /** Opens the connection to `codex app-server` (default: starts `command`); for tests. */
    connect?: () => CodexTransport;
}

/** Lines of JSON to and from `codex app-server`. */
export interface CodexTransport {
    send(line: string): void;
    onLine(listener: (line: string) => void): void;
    /** Calls `listener` when Codex exits, or with the error if it fails to start. */
    onClose(listener: (error?: unknown) => void): void;
    close(): void;
}

/** The parts of `codex app-server` messages that the harness reads. */
interface CodexMessage {
    id?: number;
    method?: string;
    params?: CodexParams;
    result?: unknown;
    error?: { message: string };
}

/** Codex's reply to `account/read`. */
interface CodexAccountReply {
    account?: { type: 'apiKey' | 'amazonBedrock' | 'gcp' } | { type: 'chatgpt'; email: string | null; planType: string }
        | null;
    requiresOpenaiAuth: boolean;
}

interface CodexParams {
    threadId?: string;
    delta?: string;
    item?: CodexItem;
    turn?: CodexTurn;
    tokenUsage?: { last: { inputTokens: number; outputTokens: number } };
    willRetry?: boolean;
    error?: { message: string };
    tool?: string;
    arguments?: unknown;
    command?: string;
    reason?: string;
}

interface CodexTurn {
    id: string;
    status: string;
    error?: { message: string } | null;
}

interface CodexItem {
    type: string;
    id: string;
    status?: string;
    command?: string;
    cwd?: string;
    aggregatedOutput?: string | null;
    exitCode?: number | null;
    changes?: { path: string }[];
    server?: string;
    tool?: string;
    arguments?: unknown;
    result?: unknown;
    error?: unknown;
    contentItems?: { type: string; text?: string }[] | null;
    success?: boolean | null;
    query?: string;
    // subAgentActivity: a subagent was spawned (`started`) or sent input (`interacted`)
    kind?: string;
    agentThreadId?: string;
    agentPath?: string;
    model?: string | null;
    // collabAgentToolCall, e.g. `wait`
    receiverThreadIds?: string[];
    prompt?: string | null;
    agentsStates?: Record<string, { status: string; message: string | null } | undefined>;
}

interface CodexModel {
    model: string;
    displayName: string;
    hidden: boolean;
    isDefault: boolean;
    supportedReasoningEfforts: { reasoningEffort: string }[];
    defaultReasoningEffort?: string;
}

/** Handles the messages about one Codex thread. */
interface ThreadHandler {
    notify(method: string, params: CodexParams): void;
    request(method: string, params: CodexParams): Promise<unknown>;
}

interface CodexClient {
    request<T>(method: string, params: object): Promise<T>;
    /** Routes `threadId`'s notifications and requests to `handler` until the returned function runs. */
    handleThread(threadId: string, handler: ThreadHandler): () => void;
}

/** A subagent of a conversation's Codex thread, which is a Codex thread of its own. */
interface CodexSubagent {
    name: string;
    model?: string;
    /** The call that spawned it or sent it input most recently. */
    callId: string;
    /** Its turn in progress. */
    turnId?: string;
    stopHandling(): void;
}

/** Wraps Codex (`codex app-server`, which must be installed and signed in) in an `AgentHarness`.
 *  One Codex process serves every conversation, each in its own Codex thread, which runs Codex's
 *  own tools; the chat's tools are offered as Codex dynamic tools. Subagents are Codex threads too,
 *  whose turns are reported as subagent runs. */
export function makeCodexHarness(options: CodexHarnessOptions = {}): AgentHarness {
    const name = options.name ?? 'Codex';
    let client: Promise<CodexClient> | undefined;
    let stopCodex: (() => Promise<void>) | undefined;
    return {
        id: options.id ?? 'codex',
        name,
        signInCommand: CODEX_SIGN_IN,
        async listModels() {
            const { data } = await (await getClient()).request<{ data: CodexModel[] }>('model/list', {});
            return data.filter(model => !model.hidden).map((model): ModelInfo => ({
                id: model.model,
                name: model.displayName,
                isDefault: model.isDefault,
                efforts: EFFORT_LEVELS.filter(level => (
                    model.supportedReasoningEfforts.some(effort => effort.reasoningEffort === level)
                )),
                defaultEffort: EFFORT_LEVELS.find(level => level === model.defaultReasoningEffort),
            }));
        },
        getBilling,
        openSession: session => makeCodexSession(session),
        dispose: async () => stopCodex?.(),
    };

    async function getBilling(): Promise<HarnessBilling> {
        return toCodexBilling(await (await getClient()).request<CodexAccountReply>('account/read', {}));
    }

    function getClient(): Promise<CodexClient> {
        if (!client) {
            const transport = options.connect?.() ?? spawnCodex(options);
            const closed = new Promise<void>(resolve => {
                client = connectCodex(transport, () => {
                    client = undefined;
                    stopCodex = undefined;
                    resolve();
                });
            });
            stopCodex = () => {
                transport.close();
                return closed;
            };
        }
        return client!;
    }

    function makeCodexSession(session: AgentSessionOptions): AgentSession {
        let thread: { id: string; cwd: string; client: CodexClient } | undefined;
        let { saved } = session;
        /** The turns that the Codex thread has. */
        let seen: string[] = [];
        /** The context of the latest run, which also answers subagents' requests between runs. */
        let context: ToolExecutionContext | undefined;
        /** Receives subagents' events during a run; between runs they go to `session.onEvent`. */
        let pushRunEvent: ((event: AgentEvent) => void) | undefined;
        const subagents = new Map<string, CodexSubagent>();
        return {
            run,
            stopAgent,
            close: forgetSubagents,
        };

        async function* run(request: AgentRunRequest): AsyncGenerator<AgentEvent> {
            context = request.context;
            const { signal } = context;
            const codex = await getClient();
            if (options.requireSubscription) {
                assertSubscription(await getBilling(), name, CODEX_SIGN_IN);
            }
            const cwd = getLocalFolder(context.workingFolder) ?? options.cwd ?? process.cwd();
            const settings = {
                cwd,
                model: request.model,
                approvalPolicy: options.approvalPolicy ?? 'on-request',
                sandbox: options.sandbox ?? 'workspace-write',
                developerInstructions: session.systemPrompt,
            };
            if (thread?.client !== codex) {
                seen = await resumeThread(codex, settings, request.history) ?? [];
            }
            const input = planHarnessInput(seen, request.history);
            if (request.compact && input.fresh) {
                yield NOTHING_TO_COMPACT;
                return;
            }
            if (input.fresh || !thread) {
                const started = await codex.request<{ thread: { id: string } }>('thread/start', {
                    ...settings,
                    dynamicTools: session.tools.map(tool => ({
                        type: 'function', name: tool.name, description: tool.description, inputSchema: tool.parameters,
                    })),
                });
                forgetSubagents();
                thread = { id: started.thread.id, cwd, client: codex };
            }
            // A compaction doesn't tell the session about turns that it missed
            if (!request.compact || seen.length === request.history.length) {
                seen = [...request.history.map(turn => turn.id), context.turnId];
                saved = { id: thread.id, cwd: thread.cwd, turnCount: seen.length, lastTurnId: context.turnId };
                session.onSave?.(saved);
            }

            const threadId = thread.id;
            const events = makeAsyncQueue<AgentEvent>();
            const afterTurn: AgentEvent[] = [];
            let turnId: string | undefined;
            let interrupted = false;
            pushRunEvent = event => events.push(event);
            const stopHandling = codex.handleThread(threadId, {
                notify: makeNotificationTranslator({
                    emit: event => events.push(event),
                    start(id) {
                        turnId = id;
                        if (signal.aborted) {
                            interrupt();
                        }
                    },
                    end(turn, unfinished) {
                        // Between-run events must follow the events still queued for this run.
                        pushRunEvent = event => afterTurn.push(event);
                        for (const id of unfinished) {
                            events.push({ kind: 'tool_end', id, result: makeNotRunResult(signal) });
                        }
                        if (turn.status === 'failed' && !signal.aborted) {
                            events.fail(new Error(turn.error?.message ?? 'Codex failed.'));
                        } else {
                            events.end();
                        }
                    },
                    onSubagent: item => trackSubagent(codex, item),
                }),
                request: (method, params) => answerRequest(method, params),
            });
            let removeAbortListener = () => {};
            try {
                const started = await codex.request<{ turn?: { id: string } }>(
                    request.compact ? 'thread/compact/start' : 'turn/start', {
                        threadId,
                        ...!request.compact && {
                            input: [
                                { type: 'text', text: input.text },
                                ...input.pictures.map(picture => ({ type: 'image', url: picture.url })),
                            ],
                            // A thread can change folders between turns
                            cwd,
                            model: request.model,
                            effort: request.effort,
                            summary: 'auto',
                        },
                    });
                turnId ??= started.turn?.id;
                removeAbortListener = makeAbortListener(signal, interrupt);
                yield* events;
            } finally {
                pushRunEvent = undefined;
                stopHandling();
                removeAbortListener();
                for (const event of afterTurn) {
                    session.onEvent?.(event);
                }
            }

            function interrupt(): void {
                if (turnId && !interrupted) {
                    interrupted = true;
                    codex.request('turn/interrupt', { threadId, turnId }).catch(() => undefined);
                }
            }
        }

        /** Resumes the saved Codex thread if it fits `history`, giving the ids of the turns it has seen. */
        async function resumeThread(
            codex: CodexClient, settings: object, history: readonly ChatTurn[],
        ): Promise<string[] | undefined> {
            const known = findSeenTurnIds(saved, history);
            thread = undefined;
            forgetSubagents();
            if (!known || !saved) {
                return undefined;
            }
            try {
                // It keeps the chat's tools that it started with
                await codex.request('thread/resume', { ...settings, threadId: saved.id, excludeTurns: true });
            } catch {
                // It may be gone, so start another one with a transcript
                return undefined;
            }
            thread = { id: saved.id, cwd: saved.cwd, client: codex };
            return known;
        }

        function stopAgent(agentId: string): void {
            const agent = subagents.get(agentId);
            if (thread && agent?.turnId) {
                thread.client.request('turn/interrupt', { threadId: agentId, turnId: agent.turnId })
                    .catch(() => undefined);
            }
        }

        /** Starts reporting the subagent that `item` (a `subAgentActivity`) spawned or sent input to:
         *  each turn of its Codex thread is a run of the subagent, started by `item`'s call. */
        function trackSubagent(codex: CodexClient, item: CodexItem): void {
            const agentId = item.agentThreadId ?? '';
            const known = subagents.get(agentId);
            if (known) {
                known.callId = item.id;
                return;
            }
            const agent: CodexSubagent = {
                name: item.agentPath?.split('/').pop() || agentId,
                model: item.model ?? undefined,
                callId: item.id,
                stopHandling: () => {},
            };
            subagents.set(agentId, agent);
            agent.stopHandling = codex.handleThread(agentId, {
                notify: makeNotificationTranslator({
                    emit(event) {
                        if (event.kind !== 'step_end') {
                            emitSubagentEvent({ ...event, agentId });
                        }
                    },
                    start(turnId) {
                        agent.turnId = turnId;
                        const { name, model, callId: parentToolCallId } = agent;
                        emitSubagentEvent({ kind: 'agent_start', agentId, parentToolCallId, name, model,
                            background: true });
                    },
                    end(turn) {
                        if (agent.turnId !== undefined) {
                            agent.turnId = undefined;
                            emitSubagentEvent({ kind: 'agent_end', agentId, status: toSubagentStatus(turn.status) });
                        }
                    },
                }),
                request: (method, params) => answerRequest(method, params),
            });
        }

        function emitSubagentEvent(event: AgentEvent): void {
            if (pushRunEvent) {
                pushRunEvent(event);
            } else {
                session.onEvent?.(event);
            }
        }

        function forgetSubagents(): void {
            for (const [agentId, agent] of subagents) {
                stopAgent(agentId);
                agent.stopHandling();
                if (agent.turnId) {
                    emitSubagentEvent({ kind: 'agent_end', agentId, status: 'stopped' });
                }
            }
            subagents.clear();
        }

        async function answerRequest(method: string, params: CodexParams): Promise<unknown> {
            if (!context) {
                throw new Error('Codex asked something outside a run.');
            }
            if (method === 'item/tool/call') {
                const name = params.tool ?? '';
                const tool = session.tools.find(item => item.name === name);
                const result = await executeToolCall(tool, { name, arguments: toRecord(params.arguments) }, context);
                return {
                    success: result.ok,
                    contentItems: [
                        { type: 'inputText', text: result.text },
                        ...(result.pictures ?? []).map(picture => ({ type: 'inputImage', imageUrl: picture.url })),
                    ],
                };
            }
            if (method === 'item/commandExecution/requestApproval' || method === 'item/fileChange/requestApproval') {
                const isCommand = method === 'item/commandExecution/requestApproval';
                const answer = await askPermission(context, {
                    question: isCommand ? 'Codex wants to run a command' : 'Codex wants to change files',
                    detail: (isCommand ? params.command : undefined) ?? params.reason,
                });
                return { decision: answer.allow ? (answer.always ? 'acceptForSession' : 'accept') : 'decline' };
            }
            throw new Error(`The chat doesn't support Codex's request '${method}'.`);
        }
    }
}

/** What `makeNotificationTranslator` reports a Codex thread's turns to. */
interface TurnHandlers {
    emit(event: AgentEvent): void;
    start?(turnId: string): void;
    /** Ends the turn; `unfinished` names the tools that never completed. */
    end(turn: CodexTurn, unfinished: string[]): void;
    /** Called when the thread spawns a subagent or sends one input. */
    onSubagent?(item: CodexItem): void;
}

/** Makes a function that translates the notifications about a thread's turns for `handlers`. */
function makeNotificationTranslator(handlers: TurnHandlers) {
    const runningTools = new Set<string>();
    return (method: string, params: CodexParams): void => {
        const { item } = params;
        if (method === 'item/agentMessage/delta' && params.delta) {
            handlers.emit({ kind: 'content', text: params.delta });
        } else if (method === 'item/reasoning/summaryTextDelta' && params.delta) {
            handlers.emit({ kind: 'reasoning', text: params.delta });
        } else if (method === 'item/started' && item?.type === 'contextCompaction') {
            handlers.emit({ kind: 'compaction', running: true });
        } else if (method === 'item/started' && item) {
            const call = describeToolItem(item);
            if (call) {
                if (item.type === 'subAgentActivity') {
                    handlers.onSubagent?.(item);
                }
                runningTools.add(item.id);
                handlers.emit({ kind: 'tool_start', id: item.id, ...call });
            }
        } else if (method === 'item/completed' && item) {
            if (item.type === 'reasoning') {
                handlers.emit({ kind: 'reasoning_end' });
            } else if (item.type === 'contextCompaction') {
                // Its summary is encrypted
                handlers.emit({ kind: 'compaction' });
            } else if (runningTools.delete(item.id)) {
                handlers.emit({ kind: 'tool_end', id: item.id, result: getItemResult(item) });
                if (runningTools.size === 0) {
                    handlers.emit({ kind: 'step_end' });
                }
            }
        } else if (method === 'thread/tokenUsage/updated' && params.tokenUsage) {
            const { inputTokens, outputTokens } = params.tokenUsage.last;
            handlers.emit({ kind: 'metrics', metrics: { promptTokens: inputTokens, outputTokens } });
        } else if (method === 'turn/started' && params.turn) {
            handlers.start?.(params.turn.id);
        } else if (method === 'turn/completed' && params.turn) {
            handlers.end(params.turn, [...runningTools]);
            runningTools.clear();
        }
    };
}

/** Names a tool-like item and its arguments for a tool card, or returns `undefined` for other items. */
function describeToolItem(item: CodexItem): { name: string; arguments: Record<string, unknown> } | undefined {
    switch (item.type) {
        case 'commandExecution':
            return { name: 'shell', arguments: { command: item.command, cwd: item.cwd } };
        case 'fileChange':
            return { name: 'apply_patch', arguments: { files: item.changes?.map(change => change.path) } };
        case 'mcpToolCall':
            return { name: `${item.server}.${item.tool}`, arguments: toRecord(item.arguments) };
        case 'dynamicToolCall':
            return { name: item.tool ?? '', arguments: toRecord(item.arguments) };
        case 'webSearch':
            return { name: 'web_search', arguments: { query: item.query } };
        case 'subAgentActivity':
            // Other kinds report what subagents did rather than calls
            return item.kind === 'started' ? { name: 'spawn_agent', arguments: { agent: item.agentPath,
                ...item.model && { model: item.model } } }
                : item.kind === 'interacted' ? { name: 'send_input', arguments: { agent: item.agentPath } }
                : undefined;
        case 'collabAgentToolCall':
            return { name: item.tool ?? '', arguments: {
                ...item.receiverThreadIds?.length && { agents: item.receiverThreadIds },
                ...item.prompt && { prompt: item.prompt },
            } };
        default:
            return undefined;
    }
}

function getItemResult(item: CodexItem): ToolCallResult {
    const ok = item.status === 'completed' && (item.exitCode ?? 0) === 0 && item.success !== false;
    switch (item.type) {
        case 'commandExecution':
            return { ok, text: `${item.aggregatedOutput ?? ''}\n(exit code ${item.exitCode ?? '?'})`.trim() };
        case 'fileChange':
            return { ok, text: `${item.status}: ${item.changes?.map(change => change.path).join(', ') ?? ''}` };
        case 'dynamicToolCall':
            return { ok, text: item.contentItems?.map(content => content.text ?? '[image]').join('\n') ?? '' };
        case 'subAgentActivity':
            return { ok: true, text: `${item.kind === 'started' ? 'Started' : 'Sent input to'} ${item.agentPath}` };
        case 'collabAgentToolCall':
            return { ok, text: Object.entries(item.agentsStates ?? {}).map(([id, state]) => (
                [id, state?.status, state?.message].filter(Boolean).join(': ')
            )).join('\n') || (item.status ?? '') };
        default:
            return { ok, text: JSON.stringify(item.result ?? item.error ?? item.status ?? '') };
    }
}

function toSubagentStatus(turnStatus: string): Exclude<SubagentStatus, 'running'> {
    return turnStatus === 'completed' ? 'done' : turnStatus === 'interrupted' ? 'stopped' : 'failed';
}

/** Starts the JSON-RPC conversation with `codex app-server` over `transport`. */
async function connectCodex(transport: CodexTransport, onClose: () => void): Promise<CodexClient> {
    let nextId = 1;
    const pending = new Map<number, { resolve(result: unknown): void; reject(error: Error): void }>();
    const threads = new Map<string, ThreadHandler>();
    transport.onLine(line => {
        if (line.trim()) {
            receive(JSON.parse(line));
        }
    });
    transport.onClose(cause => {
        onClose();
        const error = new Error(cause instanceof Error ? `Codex failed to start: ${cause.message}` : 'Codex exited.');
        for (const request of pending.values()) {
            request.reject(error);
        }
        for (const handler of threads.values()) {
            handler.notify('turn/completed', { turn: { id: '', status: 'failed', error } });
        }
    });

    const client: CodexClient = {
        request,
        handleThread(threadId, handler) {
            threads.set(threadId, handler);
            return () => threads.delete(threadId);
        },
    };
    await request('initialize', {
        clientInfo: { name: 'agentic-react-chat', title: null, version: '1' },
        capabilities: { experimentalApi: true, optOutNotificationMethods: ['turn/diff/updated'] },
    });
    send({ method: 'initialized' });
    return client;

    function request<T>(method: string, params: object): Promise<T> {
        const id = nextId++;
        return new Promise<T>((resolve, reject) => {
            pending.set(id, { resolve: result => resolve(result as T), reject });
            send({ id, method, params });
        });
    }

    function receive(message: CodexMessage): void {
        const handler = message.params?.threadId ? threads.get(message.params.threadId) : undefined;
        if (message.method === undefined) {
            const request_ = message.id === undefined ? undefined : pending.get(message.id);
            pending.delete(message.id ?? -1);
            if (message.error) {
                request_?.reject(new Error(message.error.message));
            } else {
                request_?.resolve(message.result);
            }
        } else if (message.id === undefined) {
            handler?.notify(message.method, message.params ?? {});
        } else {
            const { id, method } = message;
            Promise.resolve(handler ? handler.request(method, message.params ?? {}) : Promise.reject(new Error(
                `The chat isn't running Codex thread '${message.params?.threadId}'.`,
            ))).then(
                result => send({ id, result }),
                (error: unknown) => send({ id, error: { code: -32000, message: String(error) } }),
            );
        }
    }

    function send(message: object): void {
        transport.send(JSON.stringify(message));
    }
}

function spawnCodex(options: CodexHarnessOptions): CodexTransport {
    const child = spawn(options.command ?? 'codex', [...options.args ?? ['app-server']], {
        stdio: ['pipe', 'pipe', 'inherit'],
        env: options.requireSubscription ? getEnvWithout(process.env, API_KEY_VARIABLES) : undefined,
    });
    const lines = createInterface({ input: child.stdout });
    child.stdin.on('error', () => {});
    return {
        send: line => child.stdin.write(`${line}\n`),
        onLine: listener => lines.on('line', listener),
        onClose(listener) {
            child.on('exit', listener);
            // E.g. Codex isn't installed
            child.on('error', listener);
        },
        close() {
            // It exits by itself then, unless it hangs
            child.stdin.end();
            setTimeout(() => child.kill(), EXIT_TIMEOUT_MS).unref();
        },
    };
}

/** Tells how Codex is billed from its reply to `account/read`. */
function toCodexBilling({ account, requiresOpenaiAuth }: CodexAccountReply): HarnessBilling {
    switch (account?.type) {
        case 'chatgpt':
            return {
                kind: 'subscription',
                label: `ChatGPT ${formatPlanName(account.planType)}`,
                account: account.email ?? undefined,
            };
        case 'apiKey':
            return { kind: 'metered', label: 'OpenAI API key' };
        case 'amazonBedrock':
            return { kind: 'metered', label: 'Amazon Bedrock' };
        case 'gcp':
            return { kind: 'metered', label: 'Google Cloud' };
        default:
            // No account is needed for a model provider other than OpenAI's
            return { kind: requiresOpenaiAuth ? 'signedOut' : 'unknown' };
    }
}

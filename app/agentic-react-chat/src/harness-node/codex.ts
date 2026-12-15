import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';

import { executeToolCall, makeAbortListener, makeNotRunResult } from '../harnesses/api-harness.js';
import { makeAsyncQueue, type AsyncQueue } from '../harnesses/async-queue.js';
import type {
    AgentEvent,
    AgentHarness,
    AgentRunRequest,
    AgentSession,
    AgentSessionOptions,
    EffortLevel,
    ModelInfo,
    ToolCallResult,
    ToolExecutionContext,
} from '../types.js';
import { planHarnessInput } from './handoff.js';
import { askPermission, toRecord } from './harness-utils.js';

const EFFORT_LEVELS: readonly EffortLevel[] = ['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'];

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

interface CodexParams {
    threadId?: string;
    delta?: string;
    item?: CodexItem;
    turn?: { id: string; status: string; error?: { message: string } | null };
    tokenUsage?: { last: { inputTokens: number; outputTokens: number } };
    willRetry?: boolean;
    error?: { message: string };
    tool?: string;
    arguments?: unknown;
    command?: string;
    reason?: string;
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
}

interface CodexModel {
    model: string;
    displayName: string;
    hidden: boolean;
    isDefault: boolean;
    supportedReasoningEfforts: { reasoningEffort: string }[];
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

/** Wraps Codex (`codex app-server`, which must be installed and signed in) in an `AgentHarness`.
 *  One Codex process serves every conversation, each in its own Codex thread, which runs Codex's
 *  own tools; the chat's tools are offered as Codex dynamic tools. */
export function makeCodexHarness(options: CodexHarnessOptions = {}): AgentHarness {
    let client: Promise<CodexClient> | undefined;
    return {
        id: options.id ?? 'codex',
        name: options.name ?? 'Codex',
        async listModels() {
            const { data } = await (await getClient()).request<{ data: CodexModel[] }>('model/list', {});
            return data.filter(model => !model.hidden).map((model): ModelInfo => ({
                id: model.model,
                name: model.displayName,
                isDefault: model.isDefault,
                efforts: EFFORT_LEVELS.filter(level => (
                    model.supportedReasoningEfforts.some(effort => effort.reasoningEffort === level)
                )),
            }));
        },
        openSession: session => makeCodexSession(session),
    };

    function getClient(): Promise<CodexClient> {
        client ??= connectCodex(options.connect?.() ?? spawnCodex(options), () => {
            client = undefined;
        });
        return client;
    }

    function makeCodexSession(session: AgentSessionOptions): AgentSession {
        let thread: { id: string; client: CodexClient; cwd: string } | undefined;
        let seen: string[] = [];
        return { run };

        async function* run(request: AgentRunRequest): AsyncGenerator<AgentEvent> {
            const { context } = request;
            const codex = await getClient();
            const cwd = context.workingFolder ?? options.cwd ?? process.cwd();
            // A new Codex thread has seen nothing
            const input = planHarnessInput(thread?.client === codex && thread.cwd === cwd ? seen : [], request.history);
            if (input.fresh || !thread) {
                const started = await codex.request<{ thread: { id: string } }>('thread/start', {
                    cwd,
                    model: request.model,
                    approvalPolicy: options.approvalPolicy ?? 'on-request',
                    sandbox: options.sandbox ?? 'workspace-write',
                    developerInstructions: session.systemPrompt,
                    dynamicTools: session.tools.map(tool => ({
                        type: 'function', name: tool.name, description: tool.description, inputSchema: tool.parameters,
                    })),
                });
                thread = { id: started.thread.id, client: codex, cwd };
            }
            seen = [...request.history.map(turn => turn.id), context.turnId];

            const threadId = thread.id;
            const events = makeAsyncQueue<AgentEvent>();
            const stopHandling = codex.handleThread(threadId, {
                notify: makeNotificationTranslator(events, context.signal),
                request: (method, params) => answerRequest(method, params, context),
            });
            let removeAbortListener = () => {};
            try {
                const { turn } = await codex.request<{ turn: { id: string } }>('turn/start', {
                    threadId,
                    input: [
                        { type: 'text', text: input.text },
                        ...input.pictures.map(picture => ({ type: 'image', url: picture.url })),
                    ],
                    model: request.model,
                    effort: request.effort,
                    summary: 'auto',
                });
                removeAbortListener = makeAbortListener(context.signal, () => {
                    codex.request('turn/interrupt', { threadId, turnId: turn.id }).catch(() => undefined);
                });
                yield* events;
            } finally {
                stopHandling();
                removeAbortListener();
            }
        }

        async function answerRequest(
            method: string,
            params: CodexParams,
            context: ToolExecutionContext,
        ): Promise<unknown> {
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

/** Makes a function that translates the notifications about a turn into `events`. */
function makeNotificationTranslator(events: AsyncQueue<AgentEvent>, signal: AbortSignal) {
    const runningTools = new Set<string>();
    return (method: string, params: CodexParams): void => {
        const { item } = params;
        if (method === 'item/agentMessage/delta' && params.delta) {
            events.push({ kind: 'content', text: params.delta });
        } else if (method === 'item/reasoning/summaryTextDelta' && params.delta) {
            events.push({ kind: 'reasoning', text: params.delta });
        } else if (method === 'item/started' && item) {
            const call = describeToolItem(item);
            if (call) {
                runningTools.add(item.id);
                events.push({ kind: 'tool_start', id: item.id, ...call });
            }
        } else if (method === 'item/completed' && item) {
            if (item.type === 'reasoning') {
                events.push({ kind: 'reasoning_end' });
            } else if (runningTools.delete(item.id)) {
                events.push({ kind: 'tool_end', id: item.id, result: getItemResult(item) });
                if (runningTools.size === 0) {
                    events.push({ kind: 'step_end' });
                }
            }
        } else if (method === 'thread/tokenUsage/updated' && params.tokenUsage) {
            const { inputTokens, outputTokens } = params.tokenUsage.last;
            events.push({ kind: 'metrics', metrics: { promptTokens: inputTokens, outputTokens } });
        } else if (method === 'turn/completed' && params.turn) {
            for (const id of runningTools) {
                events.push({ kind: 'tool_end', id, result: makeNotRunResult(signal) });
            }
            if (params.turn.status === 'failed' && !signal.aborted) {
                events.fail(new Error(params.turn.error?.message ?? 'Codex failed.'));
            } else {
                events.end();
            }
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
        default:
            return { ok, text: JSON.stringify(item.result ?? item.error ?? item.status ?? '') };
    }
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
        close: () => child.kill(),
    };
}

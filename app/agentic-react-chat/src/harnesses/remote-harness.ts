import type { AgentEvent, AgentHarness, AgentRunRequest, AgentSessionOptions, ProviderCapabilities } from '../types.js';
import {
    describeStop,
    executeToolCall,
    FollowupInterrupt,
    makeAbortListener,
    makeChildContext,
} from './api-harness.js';
import { makeAsyncQueue } from './async-queue.js';
import {
    parseSocketMessage,
    type HarnessClientMessage,
    type HarnessServerMessage,
    type HarnessSocket,
} from './remote-protocol.js';

/** Options for `makeRemoteHarnesses`. */
export interface RemoteHarnessOptions {
    /** WebSocket URL of a harness host (see `makeHarnessHost` in `agentic-react-chat/harness-node`). */
    url?: string;
    /** Opens the socket, resolving once it is open (default: a `WebSocket` to `url`). */
    connect?: () => Promise<HarnessSocket>;
    /** The host's harnesses to offer, by `id`. */
    harnesses: readonly { id: string; name?: string; capabilities?: ProviderCapabilities }[];
}

type RequestMessage = Extract<HarnessClientMessage, { requestId: number }>;
type ReplyMessage = Extract<HarnessServerMessage, { requestId: number }>;
type RunMessage = Extract<HarnessServerMessage, { runId: number }>;
type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;

/** Makes `AgentHarness`es that run on a harness host, such as Claude Code and Codex on a Node
 *  server, over one WebSocket that reconnects when next needed. Tools still run here. */
export function makeRemoteHarnesses(options: RemoteHarnessOptions): AgentHarness[] {
    let socket: Promise<HarnessSocket> | undefined;
    let nextId = 1;
    const requests = new Map<number, { resolve(reply: ReplyMessage): void; reject(error: Error): void }>();
    const runs = new Map<number, (message: RunMessage) => void>();

    return options.harnesses.map(({ id, name, capabilities }): AgentHarness => ({
        id,
        name,
        getCapabilities: () => capabilities ?? {},
        async listModels() {
            const reply = await request({ type: 'listModels', harnessId: id });
            return reply.type === 'models' ? reply.models : [];
        },
        async generateText({ system, prompt, maxTokens }) {
            const textRequest = { system, prompt, maxTokens };
            const reply = await request({ type: 'generateText', harnessId: id, request: textRequest });
            return reply.type === 'text' ? reply.text : '';
        },
        openSession: session => ({
            run: runRequest => run(id, session, runRequest),
            stopAgent: agentId => void send({ type: 'stopAgent', harnessId: id, threadId: session.threadId, agentId }),
            close: () => send({ type: 'closeSession', harnessId: id, threadId: session.threadId }),
        }),
    }));

    async function* run(
        harnessId: string,
        session: AgentSessionOptions,
        request_: AgentRunRequest,
    ): AsyncGenerator<AgentEvent> {
        const { context, history, model, effort, temperature, maxTokens } = request_;
        const { signal } = context;
        if (signal.aborted) {
            return;
        }
        const runId = nextId++;
        const events = makeAsyncQueue<AgentEvent>();
        const connection = getSocket();
        const calls = new Map<number, AbortController>();
        runs.set(runId, message => {
            if (message.type === 'event') {
                events.push(message.event);
            } else if (message.type === 'end') {
                if (message.error === undefined) {
                    events.end();
                } else {
                    events.fail(new Error(message.error));
                }
            } else if (message.type === 'cancelCall') {
                calls.get(message.callId)?.abort(new Error(message.reason));
            } else {
                void answerCall(message);
            }
        });
        const removeAbortListener = makeAbortListener(signal, () => reply({
            type: 'abort', runId, reason: describeStop(signal), followup: signal.reason instanceof FollowupInterrupt,
        }));
        try {
            await reply({
                type: 'run',
                runId,
                harnessId,
                threadId: session.threadId,
                systemPrompt: session.systemPrompt,
                tools: session.tools.map(({ name, description, parameters }) => ({ name, description, parameters })),
                request: {
                    history, model, effort, temperature, maxTokens,
                    turnId: context.turnId, workingFolder: context.workingFolder,
                },
            });
            yield* events;
        } finally {
            runs.delete(runId);
            removeAbortListener();
        }

        /** Runs a tool or asks a question for the host, with a signal the host can abort. */
        async function answerCall(message: Extract<RunMessage, { type: 'toolCall' | 'ask' }>): Promise<void> {
            const call = new AbortController();
            calls.set(message.callId, call);
            const removeAbortListener = makeAbortListener(signal, () => call.abort(signal.reason));
            try {
                if (message.type === 'toolCall') {
                    const tool = session.tools.find(item => item.name === message.name);
                    const callContext = makeChildContext(context, call.signal, message.turnId);
                    const result = await executeToolCall(tool, message, callContext);
                    await reply({ type: 'toolResult', callId: message.callId, result });
                } else {
                    const record = await context.askUser(message.input, call.signal);
                    await reply({ type: 'answer', callId: message.callId, record });
                }
            } finally {
                removeAbortListener();
                calls.delete(message.callId);
            }
        }

        /** Sends `message` over the run's connection, unless it has closed: the host can't use it on
         *  another connection, where call ids differ. */
        async function reply(message: HarnessClientMessage): Promise<void> {
            if (socket === connection) {
                (await connection).send(JSON.stringify(message));
            }
        }
    }

    function request(message: DistributiveOmit<RequestMessage, 'requestId'>): Promise<ReplyMessage> {
        const requestId = nextId++;
        return new Promise<ReplyMessage>((resolve, reject) => {
            requests.set(requestId, { resolve, reject });
            send({ ...message, requestId }).catch(reject);
        });
    }

    async function send(message: HarnessClientMessage): Promise<void> {
        (await getSocket()).send(JSON.stringify(message));
    }

    function getSocket(): Promise<HarnessSocket> {
        socket ??= (options.connect ?? (() => openWebSocket(options.url)))().then(opened => {
            opened.addEventListener('message', event => receive(parseSocketMessage<HarnessServerMessage>(event.data)));
            opened.addEventListener('close', disconnect);
            return opened;
        });
        socket.catch(disconnect);
        return socket;
    }

    function receive(message: HarnessServerMessage): void {
        if ('requestId' in message) {
            const pending = requests.get(message.requestId);
            requests.delete(message.requestId);
            if (message.type === 'failed') {
                pending?.reject(new Error(message.error));
            } else {
                pending?.resolve(message);
            }
        } else {
            runs.get(message.runId)?.(message);
        }
    }

    /** Fails everything in flight, so the next call reconnects. */
    function disconnect(): void {
        socket = undefined;
        const error = 'Lost the connection to the harness host.';
        for (const pending of requests.values()) {
            pending.reject(new Error(error));
        }
        requests.clear();
        for (const [runId, handle] of runs) {
            handle({ type: 'end', runId, error });
        }
    }
}

function openWebSocket(url: string | undefined): Promise<HarnessSocket> {
    if (!url) {
        return Promise.reject(new Error('makeRemoteHarnesses needs a url or connect option.'));
    }
    return new Promise((resolve, reject) => {
        const ws = new WebSocket(url);
        ws.addEventListener('open', () => resolve(ws));
        ws.addEventListener('error', () => reject(new Error(`Can't connect to the harness host at ${url}.`)));
    });
}

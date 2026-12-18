import { describeStop, FollowupInterrupt, makeAbortListener } from '../harnesses/api-harness.js';
import {
    parseSocketMessage,
    type HarnessClientMessage,
    type HarnessServerMessage,
    type HarnessSocket,
} from '../harnesses/remote-protocol.js';
import type {
    AgentEvent,
    AgentHarness,
    AgentSession,
    AgentWake,
    QuestionRecord,
    ToolCallResult,
    ToolExecutionContext,
} from '../types.js';

/** Serves `AgentHarness`es to browsers using `makeRemoteHarnesses`. */
export interface HarnessHost {
    /** Serves one browser connection until it closes, which stops its runs. */
    serve(socket: HarnessSocket): void;
    /** Closes every session. */
    close(): Promise<void>;
}

type CallReply = Extract<HarnessClientMessage, { callId: number }>;
type RunMessage = Extract<HarnessClientMessage, { type: 'run' }>;
type WakeMessage = Extract<HarnessServerMessage, { type: 'wake' }>;

interface ActiveRun {
    runId: number;
    /** Sends a request about the run to its browser and waits for the reply (`undefined` if the
     *  browser disconnects). Aborting `signal` tells the browser to stop it. */
    callBrowser(make: (callId: number) => HarnessServerMessage, signal: AbortSignal): Promise<CallReply | undefined>;
}

/** A browser connection, which gets what a session does between runs. */
interface Connection {
    send(message: HarnessServerMessage): void;
    /** Offers `wake` to the browser, which starts it with a `wakeRun` message. */
    offerWake(key: string, message: WakeMessage, wake: AgentWake): void;
}

/** What a session did between runs while no browser was connected. */
type Delivery = (connection: Connection) => void;

/** Makes a host for `harnesses` (e.g. `makeClaudeCodeHarness()`, `makeCodexHarness()`). Its
 *  sessions outlive connections, so a reloaded page continues them. What a session does between
 *  runs (subagents' events, turns the agent starts on its own) goes to the browser of its latest
 *  run, or waits for the session's next run if that browser has gone. Accept WebSocket
 *  connections with any server (e.g. the `ws` package) and pass each to `serve`. */
export function makeHarnessHost(harnesses: readonly AgentHarness[]): HarnessHost {
    const sessions = new Map<string, AgentSession>();
    /** Each session's run in progress. */
    const activeRuns = new Map<string, ActiveRun>();
    /** The connection of each session's latest run, while it is open. */
    const sessionConnections = new Map<string, Connection>();
    const outboxes = new Map<string, Delivery[]>();
    // Unique across connections, so a reply from an earlier connection can't answer a newer call
    let nextCallId = 1;
    let nextWakeId = 1;
    return {
        serve,
        async close() {
            await Promise.allSettled([...sessions.values()].map(session => session.close?.()));
            sessions.clear();
        },
    };

    function serve(socket: HarnessSocket): void {
        const runs = new Map<number, AbortController>();
        const calls = new Map<number, (reply: CallReply | undefined) => void>();
        const offeredWakes = new Map<number, { key: string; message: WakeMessage; wake: AgentWake }>();
        const connection: Connection = {
            send,
            offerWake(key, message, wake) {
                offeredWakes.set(message.runId, { key, message, wake });
                send(message);
            },
        };

        socket.addEventListener('message', event => {
            try {
                receive(parseSocketMessage<HarnessClientMessage>(event.data)).catch(() => socket.close());
            } catch {
                socket.close();
            }
        });
        socket.addEventListener('close', () => {
            for (const run of runs.values()) {
                run.abort(new Error('the user closed the chat'));
            }
            for (const resolve of calls.values()) {
                resolve(undefined);
            }
            for (const [key, current] of sessionConnections) {
                if (current === connection) {
                    sessionConnections.delete(key);
                }
            }
            // Offer the turns this browser didn't start to the next one
            for (const { key, message, wake } of offeredWakes.values()) {
                deliver(key, next => next.offerWake(key, message, wake));
            }
        });

        async function receive(message: HarnessClientMessage): Promise<void> {
            if (message.type === 'listModels' || message.type === 'getBilling' || message.type === 'generateText') {
                try {
                    send(await answer(message, findHarness(message.harnessId)));
                } catch (error) {
                    send({ type: 'failed', requestId: message.requestId, error: describeError(error) });
                }
            } else if (message.type === 'run') {
                await run(message);
            } else if (message.type === 'wakeRun') {
                await runWake(message);
            } else if (message.type === 'abort') {
                runs.get(message.runId)?.abort(new (message.followup ? FollowupInterrupt : Error)(message.reason));
            } else if (message.type === 'stopAgent') {
                sessions.get(makeSessionKey(message.harnessId, message.threadId))?.stopAgent?.(message.agentId);
            } else if (message.type === 'toolResult' || message.type === 'answer') {
                calls.get(message.callId)?.(message);
                calls.delete(message.callId);
            } else if (message.type === 'closeSession') {
                const key = makeSessionKey(message.harnessId, message.threadId);
                await sessions.get(key)?.close?.();
                sessions.delete(key);
            } else {
                throw new Error('Unknown message');
            }
        }

        async function run(message: RunMessage): Promise<void> {
            const { runId, threadId, request } = message;
            const key = makeSessionKey(message.harnessId, threadId);
            if (activeRuns.has(key)) {
                send({ type: 'end', runId, error: 'This conversation is already running on the harness host.' });
                return;
            }
            attach(key);
            await stream(key, runId, threadId, request.turnId, request.workingFolder,
                context => getSession(key, message).run({ ...request, context }));
        }

        async function runWake(message: Extract<HarnessClientMessage, { type: 'wakeRun' }>): Promise<void> {
            const offered = offeredWakes.get(message.runId);
            offeredWakes.delete(message.runId);
            if (!offered) {
                send({ type: 'end', runId: message.runId, error: 'The harness host has no such turn.' });
                return;
            }
            const { key, wake } = offered;
            await stream(key, message.runId, offered.message.threadId, message.turnId, message.workingFolder,
                context => wake.run(context, message.turnIds));
        }

        /** Makes this connection the one that gets what session `key` does between runs. */
        function attach(key: string): void {
            sessionConnections.set(key, connection);
            const outbox = outboxes.get(key) ?? [];
            outboxes.delete(key);
            for (const delivery of outbox) {
                delivery(connection);
            }
        }

        /** Sends the events of a run of session `key` to the browser as the run `runId`. */
        async function stream(
            key: string,
            runId: number,
            threadId: string,
            turnId: string,
            workingFolder: string | undefined,
            start: (context: ToolExecutionContext) => AsyncIterable<AgentEvent>,
        ): Promise<void> {
            const abort = new AbortController();
            const activeRun: ActiveRun = { runId, callBrowser };
            runs.set(runId, abort);
            activeRuns.set(key, activeRun);
            try {
                const context: ToolExecutionContext = {
                    threadId,
                    turnId,
                    workingFolder,
                    signal: abort.signal,
                    askUser: async (input, questionSignal) => {
                        const reply = await callBrowser(callId => ({ type: 'ask', runId, callId, input }),
                            questionSignal ?? abort.signal);
                        return reply?.type === 'answer' ? reply.record : cancelledQuestion(input);
                    },
                    openPane: unavailable,
                    emitHtmlLink: unavailable,
                    emitInlineHtml: unavailable,
                };
                for await (const event of start(context)) {
                    send({ type: 'event', runId, event });
                }
                send({ type: 'end', runId });
            } catch (error) {
                send({ type: 'end', runId, error: describeError(error) });
            } finally {
                runs.delete(runId);
                if (activeRuns.get(key) === activeRun) {
                    activeRuns.delete(key);
                }
            }

            async function callBrowser(
                make: (callId: number) => HarnessServerMessage,
                signal: AbortSignal,
            ): Promise<CallReply | undefined> {
                const callId = nextCallId++;
                const removeAbortListener = makeAbortListener(signal, () => {
                    send({ type: 'cancelCall', runId, callId, reason: describeStop(signal) });
                });
                try {
                    return await new Promise(resolve => {
                        calls.set(callId, resolve);
                        send(make(callId));
                    });
                } finally {
                    removeAbortListener();
                }
            }
        }

        function send(message: HarnessServerMessage): void {
            socket.send(JSON.stringify(message));
        }
    }

    /** Gets the session `key`, opening it with proxy tools that run in the browser of the
     *  session's current run. */
    function getSession(key: string, message: RunMessage): AgentSession {
        let session = sessions.get(key);
        if (!session) {
            const { harnessId, threadId } = message;
            session = findHarness(harnessId).openSession({
                threadId,
                systemPrompt: message.systemPrompt,
                tools: message.tools.map(spec => ({
                    ...spec,
                    execute: async (args, context) => {
                        // TODO: Route background subagents' calls even after their parent run ends.
                        const run = activeRuns.get(key);
                        const reply = await run?.callBrowser(callId => ({
                            type: 'toolCall', runId: run.runId, callId, turnId: context.turnId, name: spec.name,
                            arguments: args,
                        }), context.signal);
                        return reply?.type === 'toolResult' ? reply.result : failedCall();
                    },
                })),
                onEvent: event => deliver(key, connection => connection.send({
                    type: 'sessionEvent', harnessId, threadId, event,
                })),
                onWake: wake => {
                    const runId = -nextWakeId++;
                    const offer: WakeMessage = { type: 'wake', runId, harnessId, threadId, notice: wake.notice };
                    deliver(key, connection => connection.offerWake(key, offer, wake));
                },
            });
            sessions.set(key, session);
        }
        return session;
    }

    /** Delivers what session `key` did to the browser of its latest run, or when it runs next. */
    function deliver(key: string, delivery: Delivery): void {
        const connection = sessionConnections.get(key);
        if (connection) {
            delivery(connection);
        } else {
            outboxes.set(key, [...outboxes.get(key) ?? [], delivery]);
        }
    }

    function findHarness(id: string): AgentHarness {
        const harness = harnesses.find(item => item.id === id);
        if (!harness) {
            throw new Error(`The harness host has no harness '${id}'.`);
        }
        return harness;
    }
}

type HarnessRequest = Extract<HarnessClientMessage, { type: 'listModels' | 'getBilling' | 'generateText' }>;

/** Answers a request about a harness rather than a run. */
async function answer(message: HarnessRequest, harness: AgentHarness): Promise<HarnessServerMessage> {
    const { requestId } = message;
    switch (message.type) {
        case 'listModels':
            return { type: 'models', requestId, models: await harness.listModels?.() ?? [] };
        case 'getBilling':
            return {
                type: 'billing',
                requestId,
                billing: await harness.getBilling?.(message.fresh) ?? { kind: 'unknown' },
            };
        case 'generateText':
            return { type: 'text', requestId, text: await harness.generateText?.(message.request) ?? '' };
    }
}

function makeSessionKey(harnessId: string, threadId: string): string {
    return `${harnessId}\n${threadId}`;
}

function describeError(error: unknown): string {
    return error instanceof Error ? error.message : String(error);
}

function failedCall(): ToolCallResult {
    return { ok: false, text: 'The tool call got no result.' };
}

function cancelledQuestion(input: Omit<QuestionRecord, 'id' | 'createdAt' | 'status'>): QuestionRecord {
    return { ...input, id: '', createdAt: Date.now(), status: 'cancelled' };
}

function unavailable(): never {
    throw new Error('This is not available on the harness host.');
}

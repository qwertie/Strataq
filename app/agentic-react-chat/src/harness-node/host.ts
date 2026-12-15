import { describeStop, FollowupInterrupt, makeAbortListener } from '../harnesses/api-harness.js';
import {
    parseSocketMessage,
    type HarnessClientMessage,
    type HarnessServerMessage,
    type HarnessSocket,
} from '../harnesses/remote-protocol.js';
import type { AgentHarness, AgentSession, QuestionRecord, ToolCallResult, ToolExecutionContext } from '../types.js';

/** Serves `AgentHarness`es to browsers using `makeRemoteHarnesses`. */
export interface HarnessHost {
    /** Serves one browser connection until it closes, which stops its runs. */
    serve(socket: HarnessSocket): void;
    /** Closes every session. */
    close(): Promise<void>;
}

type CallReply = Extract<HarnessClientMessage, { callId: number }>;

interface ActiveRun {
    runId: number;
    /** Sends a request about the run to its browser and waits for the reply (`undefined` if the
     *  browser disconnects). Aborting `signal` tells the browser to stop it. */
    callBrowser(make: (callId: number) => HarnessServerMessage, signal: AbortSignal): Promise<CallReply | undefined>;
}

/** Makes a host for `harnesses` (e.g. `makeClaudeCodeHarness()`, `makeCodexHarness()`). Its
 *  sessions outlive connections, so a reloaded page continues them. Accept WebSocket connections
 *  with any server (e.g. the `ws` package) and pass each to `serve`. */
export function makeHarnessHost(harnesses: readonly AgentHarness[]): HarnessHost {
    const sessions = new Map<string, AgentSession>();
    /** Each session's run in progress. */
    const activeRuns = new Map<string, ActiveRun>();
    // Unique across connections, so a reply from an earlier connection can't answer a newer call
    let nextCallId = 1;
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
        });

        async function receive(message: HarnessClientMessage): Promise<void> {
            if (message.type === 'listModels' || message.type === 'generateText') {
                try {
                    const harness = findHarness(message.harnessId);
                    send(message.type === 'listModels'
                        ? { type: 'models', requestId: message.requestId, models: await harness.listModels?.() ?? [] }
                        : {
                            type: 'text',
                            requestId: message.requestId,
                            text: await harness.generateText?.(message.request) ?? '',
                        });
                } catch (error) {
                    send({ type: 'failed', requestId: message.requestId, error: describeError(error) });
                }
            } else if (message.type === 'run') {
                await run(message);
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

        async function run(message: Extract<HarnessClientMessage, { type: 'run' }>): Promise<void> {
            const { runId, threadId, request } = message;
            const key = makeSessionKey(message.harnessId, threadId);
            if (activeRuns.has(key)) {
                send({ type: 'end', runId, error: 'This conversation is already running on the harness host.' });
                return;
            }
            const abort = new AbortController();
            const activeRun: ActiveRun = { runId, callBrowser };
            runs.set(runId, abort);
            activeRuns.set(key, activeRun);
            try {
                const session = getSession(key, message);
                const context: ToolExecutionContext = {
                    threadId,
                    turnId: request.turnId,
                    workingFolder: request.workingFolder,
                    signal: abort.signal,
                    askUser: async (input, questionSignal) => {
                        const reply = await callBrowser(callId => ({ type: 'ask', runId, callId, input }),
                            questionSignal ?? abort.signal);
                        return reply?.type === 'answer' ? reply.record : cancelledQuestion(input);
                    },
                    openPanelTab: unavailable,
                    emitHtmlLink: unavailable,
                    emitInlineHtml: unavailable,
                };
                for await (const event of session.run({ ...request, context })) {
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
    function getSession(key: string, message: Extract<HarnessClientMessage, { type: 'run' }>): AgentSession {
        let session = sessions.get(key);
        if (!session) {
            session = findHarness(message.harnessId).openSession({
                threadId: message.threadId,
                systemPrompt: message.systemPrompt,
                tools: message.tools.map(spec => ({
                    ...spec,
                    execute: async (args, context) => {
                        const run = activeRuns.get(key);
                        const reply = await run?.callBrowser(callId => ({
                            type: 'toolCall', runId: run.runId, callId, turnId: context.turnId, name: spec.name,
                            arguments: args,
                        }), context.signal);
                        return reply?.type === 'toolResult' ? reply.result : failedCall();
                    },
                })),
            });
            sessions.set(key, session);
        }
        return session;
    }

    function findHarness(id: string): AgentHarness {
        const harness = harnesses.find(item => item.id === id);
        if (!harness) {
            throw new Error(`The harness host has no harness '${id}'.`);
        }
        return harness;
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

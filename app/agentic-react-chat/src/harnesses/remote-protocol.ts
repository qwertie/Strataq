import type {
    AgentEvent,
    AgentRunRequest,
    ChatTurn,
    HarnessBilling,
    ModelInfo,
    ProviderToolSpec,
    QuestionRecord,
    TextRequest,
    ToolCallResult,
} from '../types.js';
import type { MessageSocket } from '../socket.js';

export { parseSocketMessage } from '../socket.js';

/** The socket that remote harnesses use. */
export type HarnessSocket = MessageSocket;

/** A question for the user, as passed to `ToolExecutionContext.askUser`. */
export type AskUserInput = Omit<QuestionRecord, 'id' | 'createdAt' | 'status'>;

/** An `AgentRunRequest` as sent over a socket. */
export interface RemoteRunRequest extends Pick<AgentRunRequest, 'model' | 'effort' | 'temperature' | 'maxTokens'> {
    history: readonly ChatTurn[];
    turnId: string;
    workingFolder?: string;
}

/** Messages from `makeRemoteHarnesses` to a `HarnessHost`. */
export type HarnessClientMessage =
    | { type: 'listModels'; requestId: number; harnessId: string }
    | { type: 'getBilling'; requestId: number; harnessId: string; fresh?: boolean }
    | { type: 'generateText'; requestId: number; harnessId: string; request: Omit<TextRequest, 'signal'> }
    | {
        type: 'run';
        runId: number;
        harnessId: string;
        threadId: string;
        systemPrompt: string;
        tools: readonly ProviderToolSpec[];
        request: RemoteRunRequest;
    }
    /** Starts streaming a turn the host offered with `wake` (see `AgentWake.run`). */
    | { type: 'wakeRun'; runId: number; turnId: string; turnIds: readonly string[]; workingFolder?: string }
    /** `followup` marks a `FollowupInterrupt`. */
    | { type: 'abort'; runId: number; reason: string; followup: boolean }
    | { type: 'stopAgent'; harnessId: string; threadId: string; agentId: string }
    | { type: 'toolResult'; callId: number; result: ToolCallResult }
    | { type: 'answer'; callId: number; record: QuestionRecord }
    | { type: 'closeSession'; harnessId: string; threadId: string };

/** Messages from a `HarnessHost` to `makeRemoteHarnesses`. */
export type HarnessServerMessage =
    | { type: 'models'; requestId: number; models: readonly ModelInfo[] }
    | { type: 'billing'; requestId: number; billing: HarnessBilling }
    | { type: 'text'; requestId: number; text: string }
    | { type: 'failed'; requestId: number; error: string }
    | { type: 'event'; runId: number; event: AgentEvent }
    /** A subagent's event between runs (see `AgentSessionOptions.onEvent`). */
    | { type: 'sessionEvent'; harnessId: string; threadId: string; event: AgentEvent }
    /** Offers a turn the agent started on its own (see `AgentSessionOptions.onWake`) as the run
     *  `runId`, which the host numbers below zero so it can't clash with the browser's runs. */
    | { type: 'wake'; runId: number; harnessId: string; threadId: string; notice?: string }
    | { type: 'end'; runId: number; error?: string }
    /** `turnId` is a subagent's id when the call is a subagent's. */
    | {
        type: 'toolCall';
        runId: number;
        callId: number;
        turnId: string;
        name: string;
        arguments: Record<string, unknown>;
    }
    | { type: 'ask'; runId: number; callId: number; input: AskUserInput }
    /** Stops a `toolCall` or `ask`, e.g. because the subagent that made it was stopped. */
    | { type: 'cancelCall'; runId: number; callId: number; reason: string };

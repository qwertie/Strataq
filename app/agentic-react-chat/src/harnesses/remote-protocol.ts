import type {
    AgentEvent,
    AgentRunRequest,
    ChatTurn,
    ModelInfo,
    ProviderToolSpec,
    QuestionRecord,
    TextRequest,
    ToolCallResult,
} from '../types.js';

/** The part of a WebSocket (browser `WebSocket`, or `WebSocket` from the `ws` package) that
 *  remote harnesses use. */
export interface HarnessSocket {
    send(data: string): void;
    close(): void;
    addEventListener(type: 'message', listener: (event: { data: unknown }) => void): void;
    addEventListener(type: 'close', listener: () => void): void;
}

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
    /** `followup` marks a `FollowupInterrupt`. */
    | { type: 'abort'; runId: number; reason: string; followup: boolean }
    | { type: 'stopAgent'; harnessId: string; threadId: string; agentId: string }
    | { type: 'toolResult'; callId: number; result: ToolCallResult }
    | { type: 'answer'; callId: number; record: QuestionRecord }
    | { type: 'closeSession'; harnessId: string; threadId: string };

/** Messages from a `HarnessHost` to `makeRemoteHarnesses`. */
export type HarnessServerMessage =
    | { type: 'models'; requestId: number; models: readonly ModelInfo[] }
    | { type: 'text'; requestId: number; text: string }
    | { type: 'failed'; requestId: number; error: string }
    | { type: 'event'; runId: number; event: AgentEvent }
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

/** Parses a socket message's JSON. */
export function parseSocketMessage<T>(data: unknown): T {
    return JSON.parse(typeof data === 'string' ? data : String(data)) as T;
}

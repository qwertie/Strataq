import { type EngineStats, type HeldConversation } from './engine-types.ts';
import { type Problem } from './problems.ts';

/** Summary of one API request, as the API monitor lists it. Times are Unix milliseconds. */
export interface RequestSummary {
    id: string;
    /** API path, e.g. `/v1/chat/completions`. */
    path: string;
    model?: string;
    startedAt: number;
    finishedAt?: number;
    state: 'waiting' | 'reading' | 'generating' | 'done' | 'error' | 'cancelled';
    stream: boolean;
    httpStatus?: number;
    error?: string;
    promptTokens?: number;
    /** Prompt tokens the engine reused from a cached conversation. */
    reused?: number;
    outputTokens?: number;
    /** Prompt tokens read so far, while reading. */
    read?: number;
    promptMs?: number;
    decodeMs?: number;
    /** Seconds from the start to the first generated token. */
    firstTokenS?: number;
    /** Why generation ended: stop, length, tool_calls, cancel. */
    finish?: string;
}

/** Everything the API monitor keeps about one request. Long texts are cut at `MONITOR_TEXT_LIMIT`. */
export interface RequestDetail extends RequestSummary {
    /** The request body as the client sent it (JSON). */
    input: string;
    /** The prompt exactly as the model read it, after the chat template. */
    prompt: string;
    reasoning: string;
    output: string;
    toolCalls: { name: string; arguments: Record<string, unknown> }[];
    /** Each generated token's text, log probability and alternatives, when the request asked for them. */
    logprobs?: { token: string; logprob: number; top: { token: string; logprob: number }[] }[];
}

/** Characters of each text kept per request. */
export const MONITOR_TEXT_LIMIT = 256 * 1024;

/** The server's state, as `GET /api/status` gives it. */
export interface ServerStatus {
    /** The loaded model, if any. */
    model?: {
        config: string;
        modelName: string;
        family: string;
        maxContext: number;
        /** The engine's `INFO` facts. */
        info: Record<string, number | string>;
        caps: string[];
        /** Why the model cannot read pictures; absent if it can. */
        picturesOff?: string;
        /** What the engine is still loading after it became ready (the experts, say); absent once it has finished. */
        engineStatus?: string;
    };
    /** Name of the model configuration being loaded, while its engine starts. */
    loading?: string;
    /** What the load is doing now, while it prepares the model's pack (which takes a while the first time). */
    loadingStep?: string;
    /** Why no model is loaded: the last load failed or the model's engine stopped by itself. */
    modelError?: Problem;
    /** How many downloads have finished since the server started. The page looks again at what depends on downloaded
     *  files (the engines, say) when it changes. */
    finishedDownloads: number;
    /** Requests that have not finished. */
    active: RequestSummary[];
    stats?: EngineStats;
    /** Base URL of the APIs, e.g. `http://127.0.0.1:8080/v1`. */
    apiBase: string;
    /** True when the server was started with `--grant-agent-access` (App mode). */
    agentAccess?: boolean;
    /** The Chat tab's starting working folder (`--default-chat-work-folder`), when `agentAccess` is true. */
    workFolder?: string;
}

/** A conversation the engine holds, with a preview of its text for the context viewer. */
export interface ContextEntry extends HeldConversation {
    preview?: string;
}

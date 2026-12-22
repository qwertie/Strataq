import { type EngineStatus } from './engine-types.ts';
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
    /** Tokens written; while generating, about as many. */
    outputTokens?: number;
    /** Prompt tokens in the model so far (the reused ones too), while reading. */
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
        /** Facts about the engine, for people. */
        info: Record<string, number | string | boolean>;
        /** Why the model cannot read pictures; absent if it can. */
        picturesOff?: string;
        /** What the engine said of itself last, at most half a second ago. */
        engine?: EngineStatus;
    };
    /** Name of the model configuration being loaded, while its engine starts. */
    loading?: string;
    /** What the load is doing now, while it prepares the model's pack (which takes a while the first time). */
    loadingStep?: string;
    /** True once the load was cancelled and is ending. */
    isCancelling?: boolean;
    /** Why no model is loaded: the last load failed or the model's engine stopped by itself. */
    modelError?: Problem;
    /** How many downloads have finished since the server started. The page looks again at what depends on downloaded
     *  files (the engines, say) when it changes. */
    finishedDownloads: number;
    /** Requests that have not finished. */
    active: RequestSummary[];
    /** Base URL of the APIs, e.g. `http://127.0.0.1:8080/v1`. */
    apiBase: string;
    /** True when the server was started with `--grant-agent-access` (App mode). */
    agentAccess?: boolean;
    /** The Chat page's starting working folder (`--default-chat-work-folder`), when `agentAccess` is true. */
    workFolder?: string;
}

/** How often the server sends its status to a page at least. */
export const STATUS_FEED_INTERVAL_MS = 1000;

/** An event of `GET /api/events`. */
export interface StatusFeedEvent {
    status: ServerStatus;
    /** The loaded engine's statuses of the last minutes, oldest first; only in the first event. */
    history?: EngineStatus[];
}

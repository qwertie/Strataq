import { MONITOR_TEXT_LIMIT, type RequestDetail, type RequestSummary } from '../base/monitor-types.ts';
import { type ChatEvent } from './model.ts';

/** Number of requests the API monitor keeps. */
const KEPT_REQUESTS = 100;

/** Keeps the most recent API requests with their inputs, prompts and outputs, for the Activity page. */
export class ApiMonitor {
    private readonly records: RequestDetail[] = [];
    private readonly aborts = new WeakMap<RequestDetail, AbortController>();
    private nextId = 1;

    /** Starts the record of a request. */
    begin(path: string, body: unknown, stream: boolean, model?: string): RequestDetail {
        const record: RequestDetail = {
            id: `q${this.nextId++}`, path, model, startedAt: Date.now(), state: 'waiting', stream,
            input: cut(JSON.stringify(body, null, 1)), prompt: '', reasoning: '', output: '', toolCalls: [],
        };
        this.records.unshift(record);
        this.records.length = Math.min(this.records.length, KEPT_REQUESTS);
        return record;
    }

    /** Gets the kept requests, newest first, without their texts. */
    list(): RequestSummary[] {
        return this.records.map(getSummary);
    }

    get(id: string): RequestDetail | undefined {
        return this.records.find(r => r.id === id);
    }

    /** Cancels a request, if it has not finished; returns false if it is not kept. */
    cancel(id: string): boolean {
        const record = this.get(id);
        if (record)
            this.aborts.get(record)?.abort();
        return !!record;
    }

    /** Gets a signal that aborts when the request of `record` is cancelled here or `other` aborts. */
    getSignal(record: RequestDetail, other: AbortSignal): AbortSignal {
        const abort = new AbortController();
        this.aborts.set(record, abort);
        return AbortSignal.any([abort.signal, other]);
    }

    /** Gets the requests that have not finished. */
    getActive(): RequestSummary[] {
        return this.records.filter(r => !r.finishedAt).map(getSummary);
    }
}

/** Passes a chat generation's events through, recording them in `record`. */
export async function* recordChat(record: RequestDetail, events: AsyncIterable<ChatEvent>): AsyncGenerator<ChatEvent> {
    try {
        for await (const e of events) {
            switch (e.kind) {
            case 'prompt':
                record.prompt = cut(e.text);
                record.promptTokens = e.tokens;
                break;
            case 'progress':
                record.state = 'reading';
                record.read = e.read;
                record.reused = e.reused;
                break;
            case 'reasoning':
            case 'content':
                if (record.state !== 'generating') {
                    record.state = 'generating';
                    record.firstTokenS = (Date.now() - record.startedAt) / 1000;
                }
                record.outputTokens = (record.outputTokens ?? 0) + 1;   // (at the end, the engine's count)
                record[e.kind === 'content' ? 'output' : 'reasoning'] =
                    cut(record[e.kind === 'content' ? 'output' : 'reasoning'] + e.text);
                break;
            case 'tool_call':
                record.toolCalls.push({ name: e.call.name, arguments: e.call.arguments });
                break;
            case 'tool':
                if (e.activity.event === 'call')
                    record.toolCalls.push({ name: e.activity.name, arguments: e.activity.arguments });
                break;
            case 'logprob':
                if ((record.logprobs ??= []).length < 32_768)
                    record.logprobs.push({ token: e.token, logprob: e.logprob, top: e.top });
                break;
            case 'done':
                Object.assign(record, {
                    state: e.finish === 'cancel' ? 'cancelled' : 'done', finish: e.finish,
                    promptTokens: e.promptTokens, outputTokens: e.stats.produced, reused: e.stats.reused,
                    promptMs: e.stats.promptMs, decodeMs: e.stats.decodeMs,
                });
                break;
            }
            yield e;
        }
    } catch (e) {
        record.state = 'error';
        record.error = (e as Error).message;
        throw e;
    } finally {
        if (record.state !== 'done' && record.state !== 'error')
            record.state = 'cancelled';
        record.finishedAt = Date.now();
    }
}

/** Gets `text` cut to the monitor's limit. */
export function cut(text: string): string {
    return text.length > MONITOR_TEXT_LIMIT ? text.slice(0, MONITOR_TEXT_LIMIT) + '\n[… cut]' : text;
}

function getSummary(r: RequestDetail): RequestSummary {
    const { input, prompt, reasoning, output, toolCalls, logprobs, ...summary } = r;
    return summary;
}

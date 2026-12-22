import { batch, observable } from '@legendapp/state';
import { useSelector } from '@legendapp/state/react';
import { useEffect } from 'react';

import { type EngineStatus } from '../../base/engine-types.ts';
import { STATUS_FEED_INTERVAL_MS, type ServerStatus, type StatusFeedEvent } from '../../base/monitor-types.ts';
import { type ModelConfigEntry, type ModelConfigList } from '../../base/model-configs.ts';
import { getProblem, ProblemError } from '../../base/problems.ts';

/** What the UI knows about the server: its status and the engine's recent ones, which it sends as they change, and the
 *  model configuration files. */
export const server$ = observable({
    status: undefined as ServerStatus | undefined,
    /** The loaded engine's statuses of the last minutes, oldest first. */
    history: [] as EngineStatus[],
    /** False while the server cannot be reached. */
    connected: true,
    configs: [] as ModelConfigEntry[],
    /** The downloaded models that no model configuration names (ModelConfigList.unconfigured). */
    unconfiguredModels: [] as string[],
    userDataFolder: '',
    /** True if this page was opened from another computer, which may change only some fields of a model
     *  configuration (ModelConfigList.fromOtherComputer). */
    fromOtherComputer: false,
    /** The question for the API key that the server asked for, while the page waits for the reader's answer
     *  (ApiKeyDialog). */
    keyQuestion: undefined as { /** True if the server refused the key kept in this browser. */ refused: boolean }
        | undefined,
});

/** Calls the server's API and returns its JSON answer. Throws a ProblemError with the server's message, and the
 *  details it sends with it, on failure. */
export async function callApi<T>(method: string, url: string, body?: unknown): Promise<T> {
    const res = await fetchFromServer(url, { method, headers: { 'Content-Type': 'application/json' },
        body: body === undefined ? undefined : JSON.stringify(body) });
    const json = await res.json().catch(() => ({}));
    if (!res.ok)
        throw new ProblemError(json?.error?.message ? getProblem(json.error)
            : { message: `${res.status} ${res.statusText}` });
    return json as T;
}

/** Sends a request to the server with the API key kept in this browser, which only pages opened from other computers
 *  need. When the server asks for a key, asks the reader for it (once for all requests waiting), keeps it and sends
 *  the request again. */
export async function fetchFromServer(url: string, init: RequestInit & { headers?: Record<string, string> } = {})
    : Promise<Response> {
    for (;;) {
        const key = getApiKey();
        const res = await fetch(url,
            { ...init, headers: { ...init.headers, ...key && { Authorization: `Bearer ${key}` } } });
        if (res.status !== 401)
            return res;
        // A key given while this request was under way is tried without asking again
        if (getApiKey() === key)
            setApiKey(await askForApiKey(!!key));
    }
}

/** Re-reads the list of model configurations. */
export async function refreshModelConfigs() {
    const r = await callApi<ModelConfigList>('GET', '/api/model-configs');
    server$.configs.set(r.configs);
    server$.unconfiguredModels.set(r.unconfigured);
    server$.userDataFolder.set(r.folder);
    server$.fromOtherComputer.set(r.fromOtherComputer);
}

/** Keeps `server$.status` and `server$.history` current while the app runs, from the server's event stream. */
export function useStatusFeed() {
    useEffect(() => {
        const stop = new AbortController();
        void followStatus(stop.signal);
        return () => stop.abort();
    }, []);
}

/** Reads the event stream, and opens it again a second after it ends or falls silent, until `signal` aborts. */
async function followStatus(signal: AbortSignal) {
    while (!signal.aborted) {
        const isConnected = await readStatusFeed(signal).then(() => true, () => false);
        if (signal.aborted)
            return;
        server$.connected.set(isConnected);
        await new Promise(resolve => setTimeout(resolve, 1000));
    }
}

/** Reads one event stream to its end. Throws if it fails or sends nothing for a few intervals. */
async function readStatusFeed(signal: AbortSignal) {
    const silence = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const waitAgain = () => {
        clearTimeout(timer);
        timer = setTimeout(() => silence.abort(), 4 * STATUS_FEED_INTERVAL_MS);
    };
    const decoder = new TextDecoder();
    let text = '';
    try {
        waitAgain();
        const res = await fetchFromServer('/api/events', { signal: AbortSignal.any([signal, silence.signal]) });
        if (!res.ok || !res.body)
            throw new Error(`${res.status} ${res.statusText}`);
        for (const reader = res.body.getReader(); ;) {
            waitAgain();
            const { value, done } = await reader.read();
            if (done)
                return;
            const events = (text += decoder.decode(value, { stream: true })).split('\n\n');
            text = events.pop()!;
            for (const event of events)
                if (event.startsWith('data: '))
                    takeStatus(JSON.parse(event.slice('data: '.length)));
        }
    } finally {
        clearTimeout(timer);
    }
}

/** Keeps what an event of the status feed says. */
function takeStatus({ status, history }: StatusFeedEvent) {
    batch(() => {
        const engine = status.model?.engine, kept = history ?? server$.history.peek(), last = kept.at(-1);
        server$.connected.set(true);
        server$.status.set(status);
        // (the seconds start again with each engine)
        if (!engine || last && engine.seconds < last.seconds)
            server$.history.set(engine ? [engine] : []);
        else if (history || engine.seconds !== last?.seconds)
            server$.history.set([...kept, ...engine.seconds === last?.seconds ? [] : [engine]].slice(-HISTORY_LENGTH));
    });
}

/** Engine statuses kept for the charts: two minutes'. */
const HISTORY_LENGTH = 240;

/** Gets how many downloads the server has finished (ServerStatus.finishedDownloads), for the effects that look again
 *  at what depends on downloaded files (the engines, say) when a download finishes. */
export function useFinishedDownloads(): number | undefined {
    return useSelector(() => server$.status.finishedDownloads.get());
}

/** Calls `poll` now and then every `intervalMs` while the calling component is shown (and `deps` unchanged).
 *  `isCurrent` lets a poll discard an answer that arrives after its component unmounts or its dependencies change. */
export function usePolling(poll: (isCurrent: () => boolean) => Promise<unknown>, intervalMs: number, deps: unknown[]) {
    useEffect(() => {
        let stopped = false, timer: number | undefined;
        const run = async () => {
            await poll(() => !stopped).catch(() => {});
            if (!stopped)
                timer = window.setTimeout(run, intervalMs);
        };
        void run();
        return () => {
            stopped = true;
            clearTimeout(timer);
        };
    }, deps);
}

export function getApiKey(): string {
    try {
        return localStorage.getItem(API_KEY_STORAGE) ?? '';
    } catch {
        return '';
    }
}

export function setApiKey(key: string) {
    try {
        localStorage.setItem(API_KEY_STORAGE, key);
    } catch { /* not kept: storage is off in this browser */ }
}

const API_KEY_STORAGE = 'strataq.apiKey';

/** The answer to `server$.keyQuestion` that the requests refused for want of a key wait for. */
let keyAnswer: { promise: Promise<string>; resolve(key: string): void } | undefined;

/** Asks the reader for the API key (ApiKeyDialog) and resolves to it. Requests that ask while the question is open
 *  get the same answer. */
function askForApiKey(refused: boolean): Promise<string> {
    if (!keyAnswer) {
        let resolve!: (key: string) => void;
        keyAnswer = { promise: new Promise<string>(r => resolve = r), resolve };
        server$.keyQuestion.set({ refused });
    }
    return keyAnswer.promise;
}

/** Gives the API key the reader typed to the requests that wait for it. */
export function answerKeyQuestion(key: string) {
    keyAnswer?.resolve(key);
    keyAnswer = undefined;
    server$.keyQuestion.set(undefined);
}

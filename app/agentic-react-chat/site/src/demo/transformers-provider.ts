import type { InferenceEvent, InferenceProvider, InferenceRequest, ProviderMessage } from 'agentic-react-chat';

import type { TemplateMessage, WorkerRequest, WorkerResponse } from './worker-protocol.js';

/** Options for `makeTransformersProvider`. */
export interface TransformersProviderOptions {
    /** Hugging Face repo id of an ONNX text-generation model. */
    model: string;
    /** Display name shown in the UI (default: `model`). */
    modelName?: string;
    maxContext?: number;
    /** Default reply length when the request does not set `maxTokens`. */
    maxTokens?: number;
    /** Reports each change of `ModelStatus`, including loads that `streamChat` starts itself. */
    onStatus?: (status: ModelStatus) => void;
}

/** Loading state of the model behind a `TransformersProvider`. */
export type ModelStatus =
    | { phase: 'idle' }
    | { phase: 'loading'; loaded: number; total: number }
    | { phase: 'ready'; device: string; dtype: string }
    | { phase: 'error'; message: string };

/** An `InferenceProvider` that runs a model in the browser, loading it on first use. */
export interface TransformersProvider extends InferenceProvider {
    /** Downloads (or reads from cache) and initializes the model; resolves with the backend used. */
    load(): Promise<{ device: string; dtype: string }>;
    /** Starts the worker and downloads the inference runtime (not the model) ahead of `load()`. */
    prefetch(): void;
    /** Stops the worker and frees the model; a later `load()` starts over. */
    dispose(): void;
}

/**
 * Makes a provider that runs an ONNX model locally with Transformers.js inside a Web Worker
 * (WebGPU when available, otherwise WASM). Tools are not offered to the model.
 */
export function makeTransformersProvider(options: TransformersProviderOptions): TransformersProvider {
    const listeners = new Set<(msg: WorkerResponse) => void>();
    let worker: Worker | undefined;
    let loading: Promise<{ device: string; dtype: string }> | undefined;
    let nextId = 1;

    return {
        id: 'transformers',
        getCapabilities: () => ({
            modelName: options.modelName ?? options.model,
            maxContext: options.maxContext,
            maxConcurrency: 1,
            supportsVision: false,
            visionDisabledReason: 'This model reads text only.',
        }),
        load,
        prefetch: () => send({ type: 'prefetch' }),
        dispose,
        streamChat,
    };

    async function* streamChat(request: InferenceRequest): AsyncIterable<InferenceEvent> {
        const signal = request.signal;
        if (!signal?.aborted) {
            // Stop ends this turn at once; the shared load carries on for the next one.
            await waitUnlessAborted(load(), signal);
        }
        if (signal?.aborted) {
            yield { kind: 'done', metrics: {}, finish: 'cancel' };
            return;
        }

        const id = nextId++;
        const queue = makeAsyncQueue<WorkerResponse>();
        const unsubscribe = subscribe(msg => {
            if (msg.type === 'error' ? msg.id === undefined || msg.id === id : 'id' in msg && msg.id === id) {
                queue.push(msg);
            }
        });
        const interrupt = () => send({ type: 'interrupt', id });
        signal?.addEventListener('abort', interrupt);
        try {
            send({
                type: 'generate',
                id,
                messages: toTemplateMessages(request.messages),
                maxTokens: request.maxTokens ?? options.maxTokens ?? 1024,
                temperature: request.temperature ?? 0,
            });
            for await (const msg of queue) {
                if (msg.type === 'delta') {
                    yield { kind: 'content', text: msg.text };
                } else if (msg.type === 'error') {
                    throw new Error(msg.message);
                } else if (msg.type === 'done') {
                    yield { kind: 'done', metrics: msg.metrics, finish: signal?.aborted ? 'cancel' : msg.finish };
                    return;
                }
            }
        } finally {
            signal?.removeEventListener('abort', interrupt);
            unsubscribe();
        }
    }

    function load() {
        if (!loading) {
            const attempt = startLoad();
            loading = attempt;
            attempt.catch(() => {
                if (loading === attempt) {
                    loading = undefined;
                }
            });
        }
        return loading;
    }

    function startLoad() {
        return new Promise<{ device: string; dtype: string }>((resolve, reject) => {
            const unsubscribe = subscribe(msg => {
                if (msg.type === 'progress') {
                    options.onStatus?.({ phase: 'loading', loaded: msg.loaded, total: msg.total });
                } else if (msg.type === 'ready') {
                    unsubscribe();
                    options.onStatus?.({ phase: 'ready', device: msg.device, dtype: msg.dtype });
                    resolve({ device: msg.device, dtype: msg.dtype });
                } else if (msg.type === 'error' && msg.id === undefined) {
                    unsubscribe();
                    reject(new Error(msg.message));
                    stopWorker(msg.message);
                }
            });
            options.onStatus?.({ phase: 'loading', loaded: 0, total: 0 });
            try {
                send({ type: 'load', model: options.model });
            } catch (err) {
                unsubscribe();
                options.onStatus?.({ phase: 'error', message: err instanceof Error ? err.message : String(err) });
                reject(err);
            }
        });
    }

    function dispose() {
        stopWorker('The model was unloaded.');
    }

    function send(msg: WorkerRequest) {
        worker ??= startWorker();
        worker.postMessage(msg);
    }

    function startWorker(): Worker {
        const started = new Worker(new URL('./inference-worker.ts', import.meta.url), { type: 'module' });
        started.onmessage = (event: MessageEvent<WorkerResponse>) => emit(event.data);
        started.onerror = event => stopWorker(event.message || 'The model worker crashed.');
        started.onmessageerror = () => stopWorker('The model worker sent an unreadable message.');
        return started;
    }

    /** Terminates the worker and fails pending loads and streams; the next `send()` starts a fresh one. */
    function stopWorker(reason: string) {
        const stopped = worker;
        if (stopped) {
            worker = undefined;
            loading = undefined;
            stopped.terminate();
            emit({ type: 'error', message: reason });
            options.onStatus?.({ phase: 'error', message: reason });
        }
    }

    function emit(msg: WorkerResponse) {
        for (const listener of [...listeners]) {
            listener(msg);
        }
    }

    function subscribe(listener: (msg: WorkerResponse) => void) {
        listeners.add(listener);
        return () => listeners.delete(listener);
    }
}

/** Flattens provider messages to plain text turns; tool traffic and pictures are dropped. */
function toTemplateMessages(messages: readonly ProviderMessage[]): TemplateMessage[] {
    const result: TemplateMessage[] = [];
    for (const msg of messages) {
        if (msg.role !== 'tool') {
            result.push({ role: msg.role, content: msg.content });
        }
    }
    return result;
}

/** Waits for `promise`, but resolves with `undefined` as soon as `signal` aborts. */
function waitUnlessAborted<T>(promise: Promise<T>, signal: AbortSignal | undefined): Promise<T | undefined> {
    if (!signal) {
        return promise;
    }
    return new Promise((resolve, reject) => {
        const onAbort = () => resolve(undefined);
        signal.addEventListener('abort', onAbort, { once: true });
        promise.then(resolve, reject).finally(() => signal.removeEventListener('abort', onAbort));
    });
}

/** A minimal unbounded queue that can be consumed with `for await`. */
function makeAsyncQueue<T>(): AsyncIterable<T> & { push(item: T): void } {
    const items: T[] = [];
    let wake: (() => void) | undefined;
    return {
        push(item: T) {
            items.push(item);
            wake?.();
        },
        async *[Symbol.asyncIterator]() {
            while (true) {
                while (items.length > 0) {
                    yield items.shift()!;
                }
                await new Promise<void>(resolve => {
                    wake = resolve;
                });
                wake = undefined;
            }
        },
    };
}

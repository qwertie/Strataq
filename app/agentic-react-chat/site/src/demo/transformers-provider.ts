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
    /** Reports aggregate download progress while the model loads. */
    onProgress?: (loaded: number, total: number) => void;
}

/** An `InferenceProvider` that runs a model in the browser; call `load()` before chatting. */
export interface TransformersProvider extends InferenceProvider {
    /** Downloads (or reads from cache) and initializes the model; resolves with the backend used. */
    load(): Promise<{ device: string; dtype: string }>;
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
        dispose,
        streamChat,
    };

    async function* streamChat(request: InferenceRequest): AsyncIterable<InferenceEvent> {
        const signal = request.signal;
        if (!signal?.aborted) {
            await load();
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
        loading ??= new Promise((resolve, reject) => {
            const unsubscribe = subscribe(msg => {
                if (msg.type === 'progress') {
                    options.onProgress?.(msg.loaded, msg.total);
                } else if (msg.type === 'ready') {
                    unsubscribe();
                    resolve({ device: msg.device, dtype: msg.dtype });
                } else if (msg.type === 'error' && msg.id === undefined) {
                    unsubscribe();
                    reject(new Error(msg.message));
                    stopWorker(msg.message);
                }
            });
            send({ type: 'load', model: options.model });
        });
        return loading;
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

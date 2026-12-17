// Runs a Transformers.js text-generation pipeline off the UI thread. Protocol: see worker-protocol.ts.
import {
    env,
    InterruptableStoppingCriteria,
    pipeline,
    TextStreamer,
    type ProgressInfo,
    type TextGenerationPipeline,
} from '@huggingface/transformers';

import type { WorkerRequest, WorkerResponse } from './worker-protocol.js';

type GenerateRequest = Extract<WorkerRequest, { type: 'generate' }>;

let generator: TextGenerationPipeline | undefined;
/** Generations run one at a time; each request keeps its own stop switch so Stop affects only it. */
let generationChain = Promise.resolve();
const stopSwitches = new Map<number, InterruptableStoppingCriteria>();

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
    const msg = event.data;
    if (msg.type === 'load') {
        void load(msg.model).catch(err => post({ type: 'error', message: getMessage(err) }));
    } else if (msg.type === 'generate') {
        const stopping = new InterruptableStoppingCriteria();
        stopSwitches.set(msg.id, stopping);
        generationChain = generationChain
            .then(() => generate(msg, stopping))
            .catch(err => post({ type: 'error', id: msg.id, message: getMessage(err) }))
            .finally(() => stopSwitches.delete(msg.id));
    } else if (msg.type === 'interrupt') {
        stopSwitches.get(msg.id)?.interrupt();
    } else if (msg.type === 'prefetch') {
        void prefetchRuntime().catch(err => console.warn('Could not prefetch the ONNX runtime.', err));
    }
};

/** Warms the HTTP cache with the ONNX Runtime files that `load()` will fetch. */
async function prefetchRuntime() {
    const paths = env.backends.onnx.wasm?.wasmPaths;
    if (paths && typeof paths === 'object') {
        await Promise.all([paths.wasm, paths.mjs].map(async url => {
            if (url) {
                await (await fetch(url)).arrayBuffer();
            }
        }));
    }
}

/** Loads on WebGPU when an adapter exists, falling back to WASM if WebGPU is missing or fails. */
async function load(model: string) {
    const progress_callback = (info: ProgressInfo) => {
        if (info.status === 'progress_total') {
            post({ type: 'progress', loaded: info.loaded, total: info.total });
        }
    };
    const dtype = await getWebGpuDtype();
    if (dtype) {
        try {
            generator = await pipeline('text-generation', model, { device: 'webgpu', dtype, progress_callback });
            post({ type: 'ready', device: 'webgpu', dtype });
            return;
        } catch (err) {
            console.warn('WebGPU initialization failed; falling back to WASM.', err);
        }
    }
    generator = await pipeline('text-generation', model, { device: 'wasm', dtype: 'q4', progress_callback });
    post({ type: 'ready', device: 'wasm', dtype: 'q4' });
}

async function generate(msg: GenerateRequest, stopping: InterruptableStoppingCriteria) {
    if (!generator) {
        throw new Error('Model is not loaded.');
    }
    const startTime = performance.now();
    let outputTokens = 0;
    let lastToken: number | undefined;
    let firstTokenTime: number | undefined;

    if (!stopping.interrupted) {
        const streamer = new TextStreamer(generator.tokenizer, {
            skip_prompt: true,
            skip_special_tokens: true,
            callback_function: text => post({ type: 'delta', id: msg.id, text }),
            token_callback_function: tokens => {
                firstTokenTime ??= performance.now();
                outputTokens += 1;
                lastToken = Number(tokens[tokens.length - 1]);
            },
        });
        await generator(msg.messages, {
            max_new_tokens: msg.maxTokens,
            do_sample: msg.temperature > 0,
            temperature: msg.temperature > 0 ? msg.temperature : undefined,
            repetition_penalty: 1.1,
            streamer,
            stopping_criteria: stopping,
        });
    }

    const promptTokens = generator.tokenizer.apply_chat_template(msg.messages, {
        add_generation_prompt: true,
        tokenize: true,
        return_tensor: false,
        return_dict: false,
    }).length;
    const endTime = performance.now();
    const decodeMs = endTime - (firstTokenTime ?? endTime);
    post({
        type: 'done',
        id: msg.id,
        finish: stopping.interrupted ? 'cancel'
            : outputTokens >= msg.maxTokens && !isEndOfText(lastToken) ? 'length' : 'stop',
        metrics: {
            promptTokens,
            outputTokens,
            promptMs: (firstTokenTime ?? endTime) - startTime,
            decodeMs,
            tokensPerSecond: decodeMs > 0 ? outputTokens / (decodeMs / 1000) : undefined,
        },
    });
}

/** Returns the WebGPU dtype to try (fp16 weights need the `shader-f16` feature), or none. */
async function getWebGpuDtype(): Promise<'q4f16' | 'q4' | undefined> {
    const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
    if (!adapter) {
        return undefined;
    }
    return adapter.features.has('shader-f16') ? 'q4f16' : 'q4';
}

function isEndOfText(token: number | undefined): boolean {
    const eos = generator?.model.generation_config?.eos_token_id;
    return token !== undefined && (Array.isArray(eos) ? eos.includes(token) : eos === token);
}

function post(msg: WorkerResponse) {
    self.postMessage(msg);
}

function getMessage(err: unknown): string {
    return err instanceof Error ? err.message : String(err);
}

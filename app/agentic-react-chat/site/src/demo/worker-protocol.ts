import type { TurnMetrics } from 'agentic-react-chat';

/** A chat message in the shape Transformers.js chat templates expect. */
export interface TemplateMessage {
    role: 'system' | 'user' | 'assistant';
    content: string;
}

/** Messages the page sends to the inference worker. */
export type WorkerRequest =
    | { type: 'load'; model: string }
    | { type: 'generate'; id: number; messages: TemplateMessage[]; maxTokens: number; temperature: number }
    | { type: 'interrupt'; id: number }
    | { type: 'prefetch' };

/** Messages the inference worker sends back to the page; an `error` without `id` is fatal. */
export type WorkerResponse =
    | { type: 'progress'; loaded: number; total: number }
    | { type: 'ready'; device: string; dtype: string }
    | { type: 'delta'; id: number; text: string }
    | { type: 'done'; id: number; finish: 'stop' | 'length' | 'cancel'; metrics: TurnMetrics }
    | { type: 'error'; id?: number; message: string };

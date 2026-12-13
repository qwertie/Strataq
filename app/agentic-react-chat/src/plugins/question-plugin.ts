import type { ToolCallResult, ToolDefinition, ToolExecutionContext, ToolPlugin } from '../types.js';

/** Configuration options for `makeQuestionPlugin`. */
export interface QuestionPluginOptions {
    /** Default timeout in milliseconds before an unanswered question expires (default: 120_000). */
    defaultTimeoutMs?: number;
    /** Whether to allow non-blocking `async: true` questions (default: true). */
    allowAsync?: boolean;
}

const DEFAULT_TIMEOUT_MS = 120_000;

const QUESTION_SYSTEM_PROMPT = [
    'Use `ask_user` when you need a decision, preference, or missing detail from the user.',
    'Provide concise `options` when there are clear choices; keep `allow_free_text: true` unless',
    'only the listed choices are valid. Set `timeout_seconds` when you have a sensible default',
    'to proceed with if the user does not reply in time. Set `async: true` only when you can',
    'keep making useful progress while waiting for the user to respond.',
].join(' ');

/** Creates a `ToolPlugin` exposing the interactive `ask_user` tool. */
export function makeQuestionPlugin(options: QuestionPluginOptions = {}): ToolPlugin {
    const defaultTimeoutMs = options.defaultTimeoutMs ?? DEFAULT_TIMEOUT_MS;
    const allowAsync = options.allowAsync ?? true;

    const askUserTool: ToolDefinition = {
        name: 'ask_user',
        description: 'Ask the user a clarifying question with optional choices, timeout, or non-blocking async mode.',
        parameters: {
            type: 'object',
            properties: {
                question: {
                    type: 'string',
                    description: 'Clear, concise question to present to the user.',
                },
                options: {
                    type: 'array',
                    items: { type: 'string' },
                    description: 'Optional list of suggested answer choices.',
                },
                allow_free_text: {
                    type: 'boolean',
                    description: 'Allow the user to type a custom answer (default: true).',
                },
                allow_multiple: {
                    type: 'boolean',
                    description: 'Allow selecting multiple options (default: false).',
                },
                timeout_seconds: {
                    type: 'number',
                    description: 'Optional seconds before the question times out.',
                },
                async: {
                    type: 'boolean',
                    description: 'When true, return immediately so you can keep working while awaiting the answer.',
                },
            },
            required: ['question'],
        },
        execute: (args, ctx) => executeAskUser(args, ctx, defaultTimeoutMs, allowAsync),
    };

    return {
        id: 'question',
        tools: [askUserTool],
        systemPromptFragment: QUESTION_SYSTEM_PROMPT,
    };
}

async function executeAskUser(
    args: Record<string, unknown>,
    ctx: ToolExecutionContext,
    defaultTimeoutMs: number,
    allowAsync: boolean,
): Promise<ToolCallResult> {
    const question = typeof args.question === 'string' ? args.question.trim() : '';
    if (!question) {
        return { ok: false, text: 'ask_user requires a non-empty "question" string.' };
    }

    const choices = parseStringArray(args.options);
    const allowFreeText = typeof args.allow_free_text === 'boolean' ? args.allow_free_text : true;
    const allowMultiple = typeof args.allow_multiple === 'boolean' ? args.allow_multiple : false;
    const isAsync = allowAsync && args.async === true;
    const timeoutMs = resolveTimeoutMs(args.timeout_seconds, defaultTimeoutMs);
    const expiresAt = timeoutMs > 0 ? Date.now() + timeoutMs : undefined;

    const record = await ctx.askUser({
        question,
        options: choices,
        allowFreeText,
        allowMultiple,
        async: isAsync ? true : undefined,
        expiresAt,
    });

    if (isAsync) {
        return {
            ok: true,
            text: JSON.stringify({
                questionId: record.id,
                status: 'pending',
                note: 'You may continue working; the user answer will arrive when ready.',
            }),
        };
    }

    return {
        ok: true,
        text: JSON.stringify({
            status: record.status,
            answer: record.answer,
            selectedOptions: record.selectedOptions,
        }),
    };
}

function parseStringArray(value: unknown): string[] | undefined {
    if (!Array.isArray(value)) {
        return undefined;
    }
    const items: string[] = [];
    for (const item of value) {
        if (typeof item === 'string') {
            items.push(item);
        }
    }
    return items.length > 0 ? items : undefined;
}

function resolveTimeoutMs(timeoutSeconds: unknown, defaultTimeoutMs: number): number {
    if (typeof timeoutSeconds === 'number' && Number.isFinite(timeoutSeconds) && timeoutSeconds > 0) {
        return Math.round(timeoutSeconds * 1000);
    }
    return defaultTimeoutMs;
}

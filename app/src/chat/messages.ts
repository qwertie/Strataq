import type { AnthropicRequest, JsonSchema, OpenAIChatRequest, RawPart } from '../base/dialects.ts';

export type { JsonSchema };

/** A piece of a message's content in the form the chat templates read. An image's `source` is a data: URL, an
 *  http(s) URL or a file path. */
export type ContentPart = { type: 'text'; text: string } | { type: 'image'; source: string };

/** A conversation turn in the form the chat templates read (OpenAI's, with parsed tool-call arguments). */
export interface ChatMessage {
    role: 'system' | 'user' | 'assistant' | 'tool';
    content: string | ContentPart[];
    reasoning_content?: string;
    tool_calls?: { function: { name: string; arguments: Record<string, unknown> } }[];
}

/** A tool the model may call, in the form the templates list it. */
export interface ToolDefinition {
    name: string;
    description?: string;
    /** JSON Schema of the arguments object. */
    parameters?: JsonSchema;
}

/** A request's conversation, converted from one of the API dialects: what the chat template renders. */
export interface Conversation {
    messages: ChatMessage[];
    tools?: ToolDefinition[];
    /** Template variables chosen by the request, e.g. `{ enable_thinking: false }`. */
    kwargs: Record<string, unknown>;
}

/** How a family's templates spell reasoning effort: words, `null` for thinking off. */
type EffortWords = Record<string, string | number | null>;

/** Converts an OpenAI Chat Completions request body into a `Conversation`. */
export function fromOpenAI(req: OpenAIChatRequest, family: ModelFamily): Conversation {
    const messages: ChatMessage[] = getObjectList(req.messages, 'messages').map(m => {
        const role = (m.role === 'developer' ? 'system' : m.role) as ChatMessage['role'];
        const out: ChatMessage = { role, content: role === 'system' ? getText(m.content) : getParts(m.content) };
        if (m.reasoning_content)
            out.reasoning_content = m.reasoning_content;
        if (m.tool_calls?.length) {
            out.tool_calls = getObjectList(m.tool_calls, 'tool_calls').map(c =>
                ({ function: { name: c.function.name, arguments: parseToolArguments(c.function.arguments) } }));
        }
        return out;
    });
    const tools = (req.tools ?? []).flatMap(t => (t.function ? [t.function as ToolDefinition] : []));
    let kwargs = getEffortKwargs(req.reasoning_effort ?? req.reasoning?.effort, family);
    // The vLLM / llama.cpp convention: {"chat_template_kwargs": {"enable_thinking": false}}
    const ctk = req.chat_template_kwargs ?? {};
    if ('enable_thinking' in ctk && !ctk.enable_thinking)
        kwargs = { enable_thinking: false };
    else if (ctk.reasoning_effort != null)
        kwargs = getEffortKwargs(ctk.reasoning_effort, family);
    return { messages: moveLateSystemToUser(messages), tools: tools.length ? tools : undefined, kwargs };
}

/** Converts an Anthropic Messages request body into a `Conversation`. */
export function fromAnthropic(req: AnthropicRequest, family: ModelFamily): Conversation {
    const messages: ChatMessage[] = [];
    if (req.system)
        messages.push({ role: 'system', content: getText(req.system) });
    for (const m of getObjectList(req.messages, 'messages')) {
        if (typeof m.content === 'string') {
            messages.push({ role: m.role as ChatMessage['role'], content: m.content });
            continue;
        }
        const parts: ContentPart[] = [], reasoning: string[] = [];
        const calls: NonNullable<ChatMessage['tool_calls']> = [];
        for (const block of m.content ?? []) {
            if (block.type === 'text')
                parts.push({ type: 'text', text: block.text ?? '' });
            else if (block.type === 'image')
                parts.push({ type: 'image', source: getImageSource(block) });
            else if (block.type === 'thinking')
                reasoning.push(block.thinking ?? '');
            else if (block.type === 'tool_use')
                calls.push({ function: { name: block.name ?? '', arguments: parseToolArguments(block.input) } });
            else if (block.type === 'tool_result')
                messages.push({ role: 'tool', content: getParts(block.content) });
        }
        if (parts.length || calls.length || reasoning.length) {
            const hasImage = parts.some(p => p.type === 'image');
            const out: ChatMessage = { role: m.role as ChatMessage['role'], content: hasImage ? parts : getText(parts) };
            if (reasoning.length)
                out.reasoning_content = reasoning.join('');
            if (calls.length)
                out.tool_calls = calls;
            messages.push(out);
        }
    }
    const tools: ToolDefinition[] = (req.tools ?? []).filter(t => t.name)
        .map(t => ({ name: t.name, description: t.description ?? '', parameters: t.input_schema ?? {} }));
    const thinking = req.thinking, effort = req.output_config?.effort;
    const kwargs = thinking?.type === 'disabled' ? { enable_thinking: false }
        : effort ? getEffortKwargs(effort, family)
        : thinking?.budget_tokens ? getEffortKwargs(getBudgetEffort(thinking.budget_tokens), family)
        : {};
    return { messages: moveLateSystemToUser(messages), tools: tools.length ? tools : undefined, kwargs };
}

/** The model families Strataq serves; each has its own chat template, tool-call syntax and effort words. */
export type ModelFamily = 'qwen' | 'deepseek41';

/** Converts a client's reasoning effort (a word, `false`, or for DeepSeek 1-100) into template variables.
 *  Throws (a 400 for the client) on an unknown word. */
export function getEffortKwargs(value: unknown, family: ModelFamily): Record<string, unknown> {
    if (value == null || value === '')
        return {};
    if (value === false)
        return { enable_thinking: false };
    if (family === 'deepseek41' && typeof value === 'number') {
        if (!(value >= 1 && value <= 100))
            throw new RangeError(`unknown reasoning effort ${value}: use none, low, medium, high, max or 1..100`);
        return { reasoning_effort: value };
    }
    const words = family === 'deepseek41' ? EFFORT_DEEPSEEK : EFFORT_QWEN;
    const key = String(value).trim().toLowerCase();
    if (!(key in words))
        throw new RangeError(`unknown reasoning effort ${JSON.stringify(value)}: use none, low, medium or high`
            + (family === 'deepseek41' ? ', max or 1..100' : ''));
    const level = words[key];
    return level === null ? { enable_thinking: false } : { reasoning_effort: level };
}

/** Gets the text of message content, ignoring images. */
export function getText(content: unknown): string {
    if (typeof content === 'string')
        return content;
    if (!Array.isArray(content))
        return '';
    return content.map((p: string | RawPart) => (typeof p === 'string' ? p : p?.text ?? '')).join('');
}

/** Parses a tool call's arguments from a client's history. Text that is not a JSON object is kept under
 *  `arguments` instead of refusing the whole conversation. */
export function parseToolArguments(raw: unknown): Record<string, unknown> {
    if (raw == null || (typeof raw === 'string' && !raw.trim()))
        return {};
    if (typeof raw === 'object' && !Array.isArray(raw))
        return raw as Record<string, unknown>;
    if (typeof raw !== 'string')
        return { arguments: JSON.stringify(raw) };
    try {
        const value = JSON.parse(raw);
        return value && typeof value === 'object' && !Array.isArray(value) ? value : { arguments: raw };
    } catch {
        return { arguments: raw };
    }
}

const EFFORT_QWEN: EffortWords = {
    none: null, off: null, minimal: null, disabled: null, false: null,
    low: 'low', medium: 'medium', high: 'high', xhigh: 'xhigh', max: 'xhigh', maximum: 'xhigh',
};
/** Medium is the number 62 because the templates of the IST-DAS packs refuse "medium". */
const EFFORT_DEEPSEEK: EffortWords = {
    none: null, off: null, minimal: null, disabled: null, false: null,
    low: 'low', medium: 62, high: 'high', xhigh: 'max', max: 'max', maximum: 'max',
};

/** Maps Anthropic's thinking budget to an effort word: under 2K tokens low, under 8K medium, else high. */
function getBudgetEffort(tokens: number) {
    return tokens < 2048 ? 'low' : tokens < 8192 ? 'medium' : 'high';
}

/** Gets content as the template's parts: a string when it has no image, otherwise text and image parts in
 *  order. Accepts OpenAI's `image_url` parts and Anthropic's `image` blocks. */
function getParts(content: unknown): string | ContentPart[] {
    if (!Array.isArray(content) || !content.some(isImagePart))
        return getText(content);
    return (content as RawPart[]).flatMap((p): ContentPart[] =>
        isImagePart(p) ? [{ type: 'image', source: getImageSource(p) }]
        : p?.text != null ? [{ type: 'text', text: p.text }] : []);
}

function isImagePart(p: RawPart) {
    return p?.type === 'image_url' || p?.type === 'input_image' || p?.type === 'image';
}

function getImageSource(p: RawPart): string {
    if (p.type === 'image') {
        const src = p.source ?? {};
        return src.type === 'base64' ? `data:${src.media_type ?? 'image/png'};base64,${src.data ?? ''}` : src.url ?? '';
    }
    return typeof p.image_url === 'string' ? p.image_url : p.image_url?.url ?? '';
}

/** The templates accept a system message only at the start; clients also send them later (hook context,
 *  a late "developer" message), so those become user messages in place. */
function moveLateSystemToUser(messages: ChatMessage[]): ChatMessage[] {
    return messages.map((m, i) => (m.role === 'system' && i > 0 ? { ...m, role: 'user' } : m));
}

/** Gets a request's list of objects, decoding one that a client sent double-encoded as a JSON string. */
function getObjectList<T extends object>(value: T[] | string | undefined, name: string): T[] {
    let list: unknown = value ?? [];
    if (typeof value === 'string') {
        try {
            list = JSON.parse(value);
        } catch {
            throw new TypeError(`${name} must be a list of objects (a string was sent that is not JSON)`);
        }
    }
    if (!Array.isArray(list) || !list.every(m => m && typeof m === 'object'))
        throw new TypeError(`${name} must be a list of objects`);
    return list;
}

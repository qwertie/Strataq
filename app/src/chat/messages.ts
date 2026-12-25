import type {
    AnthropicRequest, JsonSchema, OpenAIChatRequest, RawPart, ResponsesItem, ResponsesRequest, ResponsesTool,
} from '../base/dialects.ts';
import type { ModelFamily } from '../base/model-configs.ts';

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
    /** The tool whose result a `tool` message holds, if the request told. */
    tool_name?: string;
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
    const calledTools = new CalledTools();
    const messages: ChatMessage[] = getObjectList(req.messages, 'messages').map(m => {
        const role = (m.role === 'developer' ? 'system' : m.role) as ChatMessage['role'];
        const out: ChatMessage = { role, content: role === 'system' ? getText(m.content) : getParts(m.content) };
        if (m.reasoning_content)
            out.reasoning_content = m.reasoning_content;
        if (m.tool_calls?.length) {
            out.tool_calls = getObjectList(m.tool_calls, 'tool_calls').map(c => {
                calledTools.add(c.id, c.function.name);
                return { function: { name: c.function.name, arguments: parseToolArguments(c.function.arguments) } };
            });
        }
        if (role === 'tool')
            out.tool_name = calledTools.findName(m.tool_call_id) ?? m.name;
        return out;
    });
    const tools = (req.tools ?? []).flatMap(t => (t.function ? [t.function as ToolDefinition] : []));
    let kwargs = getEffortKwargs(req.reasoning_effort ?? req.reasoning?.effort, family);
    // The vLLM / llama.cpp convention: {"chat_template_kwargs": {"enable_thinking": false}}
    const ctk = req.chat_template_kwargs ?? {};
    if ('enable_thinking' in ctk && !ctk.enable_thinking)
        kwargs = getEffortKwargs(false, family);
    else if (ctk.reasoning_effort != null)
        kwargs = getEffortKwargs(ctk.reasoning_effort, family);
    return { messages: moveLateSystemToUser(messages), tools: tools.length ? tools : undefined, kwargs };
}

/** Converts an Anthropic Messages request body into a `Conversation`. */
export function fromAnthropic(req: AnthropicRequest, family: ModelFamily): Conversation {
    const messages: ChatMessage[] = [];
    const calledTools = new CalledTools();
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
            else if (block.type === 'tool_use') {
                calledTools.add(block.id, block.name ?? '');
                calls.push({ function: { name: block.name ?? '', arguments: parseToolArguments(block.input) } });
            } else if (block.type === 'tool_result')
                messages.push({ role: 'tool', content: getParts(block.content),
                    tool_name: calledTools.findName(block.tool_use_id) });
        }
        if (parts.length || calls.length || reasoning.length) {
            const hasImage = parts.some(p => p.type === 'image');
            const out: ChatMessage = {
                role: m.role as ChatMessage['role'], content: hasImage ? parts : getText(parts),
            };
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
    const kwargs = thinking?.type === 'disabled' ? getEffortKwargs(false, family)
        : effort ? getEffortKwargs(effort, family)
        : thinking?.budget_tokens ? getEffortKwargs(getBudgetEffort(thinking.budget_tokens), family)
        : {};
    return { messages: moveLateSystemToUser(messages), tools: tools.length ? tools : undefined, kwargs };
}

/** The API's name and kind of a tool listed to the model as `name` (fromResponses). */
export interface ResponsesToolName {
    namespace?: string;
    name: string;
    /** `custom` for a free-form tool, whose call carries one `input` string. */
    kind: 'function' | 'custom';
}

/** Converts an OpenAI Responses request body (Codex CLI's) into a `Conversation`, and gets the API names of the
 *  tools it lists, by the name the model sees. The request must carry the whole conversation: nothing is stored. */
export function fromResponses(req: ResponsesRequest, family: ModelFamily)
    : { conversation: Conversation; toolNames: Map<string, ResponsesToolName> } {
    if (req.previous_response_id || req.conversation || req.background || req.prompt)
        throw new RangeError('This server keeps no responses: send the whole conversation in input (store: false), '
            + 'and use stream instead of background.');
    if (req.input == null)
        throw new TypeError('input is required: a string or an array of input items.');
    const input: ResponsesItem[] = typeof req.input === 'string'
        ? [{ type: 'message', role: 'user', content: req.input }] : getObjectList(req.input, 'input');
    const messages: ChatMessage[] = req.instructions ? [{ role: 'system', content: getText(req.instructions) }] : [];
    // The call_id of each tool call and tool result, which put the results in the order of their calls
    const callIds = new Map<object, string | undefined>();
    const calledTools = new CalledTools();
    let turn: ChatMessage | undefined;  // the assistant message the next tool call joins
    let thinking = '';                  // reasoning waiting for the assistant message it belongs to
    for (const item of input) {
        const type = item.type ?? (item.role ? 'message' : undefined);
        if (type === 'message' && item.role === 'assistant') {
            openTurn(getText(item.content));
        } else if (type === 'message') {
            if (!['user', 'system', 'developer'].includes(item.role ?? ''))
                throw new TypeError(`Unknown message role ${JSON.stringify(item.role)}.`);
            endTurn();
            messages.push({ role: item.role === 'user' ? 'user' : 'system', content: getParts(item.content) });
        } else if (type === 'reasoning') {
            const text = getReasoningText(item);
            if (text && (turn?.tool_calls?.length || turn?.content))
                turn = undefined;       // thinking starts another model turn
            thinking += text;
        } else if (type === 'function_call' || type === 'custom_tool_call') {
            if (!item.name)
                throw new TypeError('A function_call needs a name.');
            const call = { function: { name: item.namespace ? `${item.namespace}.${item.name}` : item.name,
                arguments: type === 'function_call' ? parseToolArguments(item.arguments)
                    : { input: typeof item.input === 'string' ? item.input : '' } } };
            callIds.set(call, item.call_id);
            calledTools.add(item.call_id, call.function.name);
            ((turn && !thinking ? turn : openTurn('')).tool_calls ??= []).push(call);
        } else if (type === 'function_call_output' || type === 'custom_tool_call_output') {
            const output = item.output;
            const result: ChatMessage = { role: 'tool', content: output && typeof output === 'object'
                && !Array.isArray(output) ? JSON.stringify(output) : getParts(output),
                tool_name: calledTools.findName(item.call_id) };
            callIds.set(result, item.call_id);
            messages.push(result);
            endTurn();
        } else if (type !== 'additional_tools') {
            throw new TypeError(type === 'item_reference' ? 'Item references need stored responses, and this server '
                + 'keeps none: send the items themselves.' : `Input items of type "${type}" are not supported.`);
        }
    }
    sortToolResults(messages, callIds);
    // Leading instructions and developer messages (Codex sends both) become one system message, so that the prompt
    // starts the same in every turn and the engine's cache holds
    const lead = messages.findIndex(m => m.role !== 'system' || typeof m.content !== 'string');
    const count = lead < 0 ? messages.length : lead;
    if (count > 1) {
        const content = messages.slice(0, count).map(m => m.content).join('\n\n');
        messages.splice(0, count, { role: 'system', content });
    }

    const toolNames = new Map<string, ResponsesToolName>();
    const tools: ToolDefinition[] = [];
    const extraTools = input.flatMap(i => (i.type === 'additional_tools' ? i.tools ?? [] : []));
    for (const tool of [...req.tools ?? [], ...extraTools]) {
        if (tool.type === 'function' || tool.type === 'custom')
            addTool(tool);
        else if (tool.type === 'namespace')
            for (const member of tool.tools ?? [])
                addTool({ type: 'function', ...member }, tool.name, tool.description);
        // OpenAI's hosted tools (web search and the like) are left out: the model cannot run them
    }
    return {
        conversation: { messages: moveLateSystemToUser(messages),
            tools: tools.length && req.tool_choice !== 'none' ? tools : undefined,
            kwargs: getEffortKwargs(req.reasoning?.effort, family) },
        toolNames,
    };

    /** Attaches pending thinking to the next assistant message. */
    function openTurn(content: string): ChatMessage {
        turn = { role: 'assistant', content, ...thinking && { reasoning_content: thinking } };
        thinking = '';
        messages.push(turn);
        return turn;
    }
    /** Clears assistant state at a user message or tool result. */
    function endTurn() {
        turn = undefined;
        thinking = '';
    }
    /** Records the template definition and the API identity needed to return calls. */
    function addTool(tool: ResponsesTool, namespace?: string, namespaceInfo?: string) {
        if (!tool.name)
            throw new TypeError('A tool needs a name.');
        const name = namespace ? `${namespace}.${tool.name}` : tool.name;
        let description = [namespaceInfo, tool.description].filter(Boolean).join('\n\n');
        const custom = tool.type === 'custom';
        if (custom && tool.format?.type === 'grammar' && tool.format.definition)
            description += `\n\nThe input must follow this ${tool.format.syntax ?? ''} grammar:\n`
                + tool.format.definition;
        tools.push({ name, description, parameters: custom
            ? { type: 'object', properties: { input: { type: 'string', description: 'the raw input' } },
                required: ['input'] }
            : tool.parameters ?? { type: 'object', properties: {} } });
        toolNames.set(name, { namespace, name: tool.name, kind: custom ? 'custom' : 'function' });
    }
}

/** Encodes reasoning for a Responses client to send back as `encrypted_content` (base64, not encrypted: the client
 *  holds the text anyway), so that the next prompt holds the thinking as the model wrote it. */
export function encodeReasoning(text: string): string {
    return REASONING_PREFIX + Buffer.from(JSON.stringify({ text })).toString('base64');
}


/** Converts a client's reasoning effort (a word, `false`, or for DeepSeek 1-100) into template variables.
 *  Throws (a 400 for the client) on an unknown word. */
export function getEffortKwargs(value: unknown, family: ModelFamily): Record<string, unknown> {
    if (value == null || value === '')
        return {};
    if (family === 'deepseek41' && typeof value === 'number') {
        if (!(value >= 1 && value <= 100))
            throw new RangeError(`unknown reasoning effort ${value}: use none, low, medium, high, max or 1..100`);
        return { reasoning_effort: value };
    }
    const words = EFFORT_WORDS[family];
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

/** Mistral 5's template knows low, high and max, and has no way to turn thinking off. */
const EFFORT_MISTRAL: EffortWords = {
    none: 'low', off: 'low', minimal: 'low', disabled: 'low', false: 'low',
    low: 'low', medium: 'high', high: 'high', xhigh: 'max', max: 'max', maximum: 'max',
};
/** Muse Glimmer's template knows low, medium, high and xhigh, and has no way to turn thinking off. */
const EFFORT_GLIMMER: EffortWords = {
    none: 'low', off: 'low', minimal: 'low', disabled: 'low', false: 'low',
    low: 'low', medium: 'medium', high: 'high', xhigh: 'xhigh', max: 'xhigh', maximum: 'xhigh',
};
const EFFORT_WORDS: Readonly<Record<ModelFamily, EffortWords>> = {
    qwen: EFFORT_QWEN, deepseek41: EFFORT_DEEPSEEK, nemochonk: EFFORT_MISTRAL, glimmer: EFFORT_GLIMMER,
};

/** Marks the `encrypted_content` strings encodeReasoning makes; other servers' are ignored. */
const REASONING_PREFIX = 'strata.r1:';

/** Gets the thinking a Responses `reasoning` item carries: its text parts, else our own `encrypted_content`. A
 *  summary alone, or another server's encrypted content, carries none. */
function getReasoningText(item: ResponsesItem): string {
    const parts = Array.isArray(item.content) ? item.content : [];
    const texts = parts.filter(p => p?.type === 'reasoning_text' || p?.type === 'text').map(p => p.text ?? '');
    if (texts.length)
        return texts.join('');
    const encrypted = item.encrypted_content;
    if (!encrypted?.startsWith(REASONING_PREFIX))
        return '';
    try {
        const decoded: unknown = JSON.parse(
            Buffer.from(encrypted.slice(REASONING_PREFIX.length), 'base64').toString());
        if (!decoded || typeof decoded !== 'object' || !('text' in decoded) || typeof decoded.text !== 'string')
            throw new TypeError();
        return decoded.text;
    } catch {
        throw new TypeError('A reasoning item\'s encrypted_content is damaged.');
    }
}

/** Puts each run of tool results in the order of the calls of the assistant message before it (a client may send
 *  them in the order they finished), since the templates match results to calls by position. */
function sortToolResults(messages: ChatMessage[], callIds: Map<object, string | undefined>) {
    for (let i = 0; i < messages.length; i++) {
        if (messages[i].role !== 'tool')
            continue;
        let end = i;
        while (end < messages.length && messages[end].role === 'tool')
            end++;
        const order = (messages[i - 1]?.tool_calls ?? []).map(c => callIds.get(c));
        const rank = (m: ChatMessage) => {
            const at = order.indexOf(callIds.get(m));
            return at < 0 || callIds.get(m) === undefined ? order.length : at;
        };
        messages.splice(i, end - i, ...messages.slice(i, end).sort((a, b) => rank(a) - rank(b)));
        i = end - 1;
    }
}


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
        return src.type === 'base64'
            ? `data:${src.media_type ?? 'image/png'};base64,${src.data ?? ''}`
            : src.url ?? '';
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

/** The names of the tools that a conversation called, by the ids of the calls. A call without an id is not found. */
class CalledTools {
    private readonly names = new Map<string, string>();

    add(callId: string | undefined, name: string) {
        if (callId)
            this.names.set(callId, name);
    }

    findName(callId: string | undefined): string | undefined {
        return callId ? this.names.get(callId) : undefined;
    }
}

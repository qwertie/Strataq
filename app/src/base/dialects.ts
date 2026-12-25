/** Shapes of the request bodies of the APIs Strataq serves, as far as Strataq reads them. Fields come from
 *  clients, so readers still check them (a field typed `unknown` may hold anything). */

/** The subset of JSON Schema that Strataq reads (tool-call arguments are converted to their schema's types). */
export interface JsonSchema {
    type?: string | string[];
    properties?: Record<string, JsonSchema>;
    [key: string]: unknown;
}

/** A content part of an OpenAI message or an Anthropic content block. */
export interface RawPart {
    type?: string;
    text?: string;
    /** OpenAI image part: a URL, or `{ url }`. */
    image_url?: string | { url?: string };
    /** Anthropic image block. */
    source?: { type?: string; media_type?: string; data?: string; url?: string };
    /** Anthropic `thinking` block. */
    thinking?: string;
    /** Anthropic `tool_use` block. */
    id?: string;
    name?: string;
    input?: unknown;
    /** Anthropic `tool_result` block. */
    tool_use_id?: string;
    content?: string | RawPart[];
}

/** One message of an OpenAI Chat Completions request. */
export interface OpenAIMessage {
    role: string;
    content?: string | RawPart[] | null;
    reasoning_content?: string;
    tool_calls?: { id?: string; type?: string; function: { name: string; arguments?: unknown } }[];
    tool_call_id?: string;
    name?: string;
}

/** Sampling settings shared by the dialects (OpenAI names). */
export interface SamplingRequest {
    temperature?: number;
    top_p?: number;
    top_k?: number;
    min_p?: number;
    seed?: number;
    presence_penalty?: number;
    frequency_penalty?: number;
    repetition_penalty?: number;
    /** OpenAI: words to stop at, a string or a list. */
    stop?: string | string[];
}

/** A tool definition as OpenAI sends it: `{ type: 'function', function: {...} }`. */
export interface OpenAITool {
    type?: string;
    function?: { name: string; description?: string; parameters?: JsonSchema };
}

/** An OpenAI Chat Completions request body. */
export interface OpenAIChatRequest extends SamplingRequest {
    model?: string;
    messages: OpenAIMessage[];
    stream?: boolean;
    stream_options?: { include_usage?: boolean };
    max_tokens?: number;
    max_completion_tokens?: number;
    tools?: OpenAITool[];
    /** A word (none/low/medium/high), `false`, or for DeepSeek a number 1-100. */
    reasoning_effort?: string | number | boolean;
    reasoning?: { effort?: string | number };
    chat_template_kwargs?: { enable_thinking?: boolean; reasoning_effort?: string | number };
    logprobs?: boolean;
    top_logprobs?: number;
}

/** An Anthropic Messages request body. */
export interface AnthropicRequest extends SamplingRequest {
    model?: string;
    system?: string | RawPart[];
    messages: { role: string; content: string | RawPart[] }[];
    max_tokens?: number;
    stream?: boolean;
    stop_sequences?: string[];
    tools?: { name: string; description?: string; input_schema?: JsonSchema }[];
    thinking?: { type?: string; budget_tokens?: number };
    output_config?: { effort?: string };
}

/** An item of an OpenAI Responses request's `input`: a message, earlier output (reasoning, a tool call) or a tool's
 *  result. Which fields are set depends on `type`. */
export interface ResponsesItem {
    type?: string;
    role?: string;
    content?: string | RawPart[] | null;
    /** `function_call` / `custom_tool_call`: the tool's name, and its namespace (Codex's MCP tools). */
    name?: string;
    namespace?: string;
    /** `function_call`: the arguments as a JSON string. */
    arguments?: unknown;
    /** `custom_tool_call`: the free-form input. */
    input?: unknown;
    call_id?: string;
    /** `function_call_output` / `custom_tool_call_output`: the result, as text, parts or (some clients) JSON. */
    output?: unknown;
    /** `reasoning`: the thinking, in reasoning_text parts or in our own `encrypted_content`. */
    encrypted_content?: string;
    /** `additional_tools` (Codex): more tool definitions. */
    tools?: ResponsesTool[];
}

/** A tool of an OpenAI Responses request: a function, a free-form `custom` tool, a `namespace` of them (Codex's MCP
 *  servers), or one of OpenAI's hosted tools, which Strataq leaves out. */
export interface ResponsesTool {
    type?: string;
    name?: string;
    description?: string;
    parameters?: JsonSchema;
    /** `custom`: the input's format, e.g. `{ type: 'grammar', syntax: 'lark', definition }`. */
    format?: { type?: string; syntax?: string; definition?: string };
    /** `namespace`: its tools. */
    tools?: ResponsesTool[];
}

/** An OpenAI Responses request body (`POST /v1/responses`), as Codex CLI sends it. */
export interface ResponsesRequest extends SamplingRequest {
    model?: string;
    instructions?: string | RawPart[];
    input?: string | ResponsesItem[];
    tools?: ResponsesTool[];
    tool_choice?: unknown;
    stream?: boolean;
    max_output_tokens?: number;
    reasoning?: { effort?: string | number; summary?: string };
    /** Extra data in the answer, e.g. `["reasoning.encrypted_content"]`. */
    include?: string[];
    /** Codex's facts about the request: `x-codex-turn-metadata` is a JSON string with its kind and conversation. */
    client_metadata?: Record<string, unknown>;
    parallel_tool_calls?: boolean;
    text?: unknown;
    metadata?: unknown;
    previous_response_id?: string;
    prompt?: unknown;
    conversation?: unknown;
    background?: boolean;
}

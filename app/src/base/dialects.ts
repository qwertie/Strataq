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

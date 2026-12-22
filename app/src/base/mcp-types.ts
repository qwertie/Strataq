/** What the server and the page share about tools from MCP (Model Context Protocol) servers, which the Chat page's
 *  chats can use: the server starts the MCP servers (app/src/mcp/) and runs the calls the model makes to their tools
 *  (server/tool-loop.ts). */
import { type OpenAIChatRequest } from './dialects.ts';

/** One MCP server of the tool server file, as `GET /api/mcp` reports it. */
export interface McpServerStatus {
    name: string;
    /** `stdio` for a program the server starts, `http` for a server at an address. */
    transport: 'stdio' | 'http';
    /** `starting` until it has listed its tools; `stopped` once it ended after that (its next call starts it
     *  again). */
    state: 'starting' | 'ready' | 'failed' | 'stopped';
    /** Why it failed or stopped. */
    error?: string;
    /** Its tools, by the names the model sees (`<server>__<tool>`). */
    tools: { name: string; description: string }[];
}

/** The answer of `GET /api/mcp`: the tool server file and the state of its servers. */
export interface McpOverview {
    /** Full path of the file that lists the MCP servers, in Claude Desktop's format. */
    file: string;
    /** The file's text; empty if there is no such file. */
    text: string;
    /** Why the file cannot be used; none of its servers run then. */
    error?: string;
    servers: McpServerStatus[];
}

/** A chat request of the Chat page (`POST /api/chat`): an OpenAI Chat Completions request that may also name MCP
 *  servers whose tools the server runs for the model. */
export interface ChatTabRequest extends OpenAIChatRequest {
    /** Names of the MCP servers whose tools the model may use. */
    mcp_servers?: string[];
}

/** What came of one call of an MCP tool. */
export interface ToolOutcome {
    /** False if the tool reported an error or could not be called; `text` then starts with "error:". */
    ok: boolean;
    /** The result as the model reads it, cut to the tool server file's `max_result_chars`. */
    text: string;
    /** Length of the whole result, before it was cut. */
    chars: number;
    truncated: boolean;
    /** Milliseconds the call took. */
    ms: number;
    /** Pictures the tool returned, as data: URLs; the model reads them before `text` if it can read pictures. */
    pictures?: string[];
}

/** A step of the server's tool loop, sent to the Chat page as `strataq_tool` in a chunk with an empty delta. The
 *  `call` events of a round all come before its first `result`. */
export type ToolActivity =
    | { event: 'call'; id: string; name: string; arguments: Record<string, unknown> }
    | ({ event: 'result'; id: string } & ToolOutcome)
    /** The model used tools in `maxRounds` rounds in a row; it now answers with no tools offered. */
    | { event: 'limit'; maxRounds: number };

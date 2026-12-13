import type { ProviderToolSpec, ToolCallResult, ToolDefinition, ToolPlugin } from '../types.js';

/** Minimal MCP client interface adapted into a `ToolPlugin`. */
export interface McpClientLike {
    listTools(): Promise<ProviderToolSpec[]>;
    callTool(name: string, args: Record<string, unknown>, signal?: AbortSignal): Promise<ToolCallResult>;
}

/** Creates a `ToolPlugin` from an MCP client, discovering tools if `initialTools` is omitted. */
export async function makeMcpToolPlugin(
    id: string,
    client: McpClientLike,
    initialTools?: readonly ProviderToolSpec[],
): Promise<ToolPlugin> {
    const tools = initialTools ?? await client.listTools();
    return makeMcpToolPluginSync(id, client, tools);
}

/** Synchronously creates a `ToolPlugin` from an MCP client and a pre-fetched tool list. */
export function makeMcpToolPluginSync(
    id: string,
    client: McpClientLike,
    tools: readonly ProviderToolSpec[],
): ToolPlugin {
    const definitions: ToolDefinition[] = tools.map((spec) => ({
        name: spec.name,
        description: spec.description,
        parameters: spec.parameters,
        execute: async (args, ctx) => {
            const started = Date.now();
            try {
                const result = await client.callTool(spec.name, args, ctx.signal);
                if (result.ms === undefined) {
                    return { ...result, ms: Date.now() - started };
                }
                return result;
            } catch (err) {
                return {
                    ok: false,
                    text: formatError(err),
                    ms: Date.now() - started,
                };
            }
        },
    }));

    return {
        id,
        tools: definitions,
    };
}

function formatError(err: unknown): string {
    if (err instanceof Error) {
        return err.message;
    }
    return String(err);
}

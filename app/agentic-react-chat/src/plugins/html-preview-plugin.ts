import type { ToolCallResult, ToolDefinition, ToolExecutionContext, ToolPlugin } from '../types.js';

/** Configuration options for `makeHtmlPreviewPlugin`. */
export interface HtmlPreviewPluginOptions {
    /** Fallback title used when a tool call omits `title`. */
    defaultTitle?: string;
    /** Optional maximum size in bytes for `display_inline_html` payloads. */
    maxInlineBytes?: number;
}

const HTML_PREVIEW_SYSTEM_PROMPT = [
    'When the user asks to see a chart, diagram, widget or other visual, use display_inline_html',
    'to show it directly in the conversation. Use display_html when the user requests a file',
    'or sidebar preview, or the preview needs resources from the workspace.',
].join(' ');

/** Creates a `ToolPlugin` providing `display_html` and `display_inline_html`. */
export function makeHtmlPreviewPlugin(options: HtmlPreviewPluginOptions = {}): ToolPlugin {
    const displayHtmlTool: ToolDefinition = {
        name: 'display_html',
        description: 'Open a workspace HTML file in the right preview panel and emit a reopenable link in chat.',
        parameters: {
            type: 'object',
            properties: {
                path: {
                    type: 'string',
                    description: 'Path to the HTML file in the active workspace.',
                },
                title: {
                    type: 'string',
                    description: 'Optional display title for the preview tab and chat link.',
                },
            },
            required: ['path'],
        },
        execute: (args, ctx) => executeDisplayHtml(args, ctx, options),
    };

    const displayInlineHtmlTool: ToolDefinition = {
        name: 'display_inline_html',
        description: 'Display a small self-contained HTML snippet or widget inline in the chat message.',
        parameters: {
            type: 'object',
            properties: {
                html: {
                    type: 'string',
                    description: 'Self-contained HTML markup to render inline.',
                },
                title: {
                    type: 'string',
                    description: 'Optional title shown above the inline HTML widget.',
                },
            },
            required: ['html'],
        },
        execute: (args, ctx) => executeDisplayInlineHtml(args, ctx, options),
    };

    return {
        id: 'html-preview',
        tools: [displayHtmlTool, displayInlineHtmlTool],
        systemPromptFragment: HTML_PREVIEW_SYSTEM_PROMPT,
    };
}

async function executeDisplayHtml(
    args: Record<string, unknown>,
    ctx: ToolExecutionContext,
    options: HtmlPreviewPluginOptions,
): Promise<ToolCallResult> {
    const path = typeof args.path === 'string' ? args.path.trim() : '';
    if (!path) {
        return { ok: false, text: 'display_html requires a non-empty "path" string.' };
    }

    const title = resolveTitle(args.title, path, options.defaultTitle);
    const workspaceMode = ctx.workspace?.mode ?? (ctx.workingFolder ? 'folder' : 'browser');
    const link = ctx.emitHtmlLink({
        path,
        title,
        workspaceMode,
        workingFolder: ctx.workingFolder,
    });

    ctx.openPanelTab({
        id: `html:${path}`,
        kind: 'html',
        title,
        path,
        workingFolder: ctx.workingFolder,
        data: { linkId: link.id },
    });

    return {
        ok: true,
        text: JSON.stringify({ ok: true, id: link.id, path, title, workspaceMode }),
    };
}

async function executeDisplayInlineHtml(
    args: Record<string, unknown>,
    ctx: ToolExecutionContext,
    options: HtmlPreviewPluginOptions,
): Promise<ToolCallResult> {
    const html = typeof args.html === 'string' ? args.html : '';
    if (!html.trim()) {
        return { ok: false, text: 'display_inline_html requires a non-empty "html" string.' };
    }

    if (options.maxInlineBytes !== undefined) {
        const bytes = new TextEncoder().encode(html).byteLength;
        if (bytes > options.maxInlineBytes) {
            return {
                ok: false,
                text: `Inline HTML exceeds maxInlineBytes (${bytes} > ${options.maxInlineBytes}); `
                    + 'use display_html instead.',
            };
        }
    }

    const title = typeof args.title === 'string' && args.title.trim() ? args.title.trim() : options.defaultTitle;
    const block = ctx.emitInlineHtml(html, title);

    return {
        ok: true,
        text: JSON.stringify({ ok: true, id: block.id, title: block.title }),
    };
}

function resolveTitle(rawTitle: unknown, path: string, defaultTitle?: string): string {
    if (typeof rawTitle === 'string' && rawTitle.trim()) {
        return rawTitle.trim();
    }
    const base = path.replace(/\\/g, '/').split('/').pop();
    return base || defaultTitle || 'HTML Preview';
}

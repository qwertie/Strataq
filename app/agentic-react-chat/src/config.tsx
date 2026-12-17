import React, { createContext, useContext, useMemo, type ReactNode } from 'react';

import type { TranslatorFn } from './i18n.js';
import type { ChatTheme } from './theme.js';
import type {
    FileContextAction, MarkdownRenderers, OutputPlugin, PaneTabBarProps, TextPostProcessor,
} from './types.js';

/** Customizable SVG icons used throughout the chat UI. */
export interface ChatIcons {
    sidebarToggle?: ReactNode;
    /** Shows or hides the BottomTray (a terminal). */
    bottomTray?: ReactNode;
    /** Shows or hides the right panel. */
    rightPanel?: ReactNode;
    newChat?: ReactNode;
    picture?: ReactNode;
    folder?: ReactNode;
    send?: ReactNode;
    stop?: ReactNode;
    collapse?: ReactNode;
    expand?: ReactNode;
    styleMenu?: ReactNode;
    note?: ReactNode;
    rewind?: ReactNode;
    search?: ReactNode;
    close?: ReactNode;
    copyToChat?: ReactNode;
    copied?: ReactNode;
    /** Marks the first line of a tool call. */
    toolCall?: ReactNode;
    settings?: ReactNode;
    back?: ReactNode;
    /** Undoes settling, snoozing or archiving a thread. */
    restore?: ReactNode;
}

/** Props passed to a custom file editor plugged into `FileEditorTab`. */
export interface FileEditorRenderProps {
    path: string;
    content: string;
    readOnly?: boolean;
    line?: number;
    onChange(next: string): void;
    onSave(): void;
}

/** App-wide or subtree defaults provided via `<ChatConfig>`. */
export interface ChatConfigValue {
    theme?: ChatTheme | string;
    icons?: ChatIcons;
    /** Icons of harnesses by `AgentHarness.id`, shown on `ThreadList` rows (default:
     *  `AgentHarness.icon`, or else the first two letters of the harness's name). */
    harnessIcons?: Readonly<Record<string, ReactNode>>;
    translator?: TranslatorFn;
    markdownRenderers?: MarkdownRenderers;
    outputPlugins?: readonly OutputPlugin[];
    postProcessors?: readonly TextPostProcessor[];
    renderPaneTabs?: (props: PaneTabBarProps) => ReactNode;
    renderFileEditor?: (props: FileEditorRenderProps) => ReactNode;
    fileContextActions?: readonly FileContextAction[];
    /** How often streamed text is re-rendered as Markdown, besides right after each newline
     *  (default: 500 ms). */
    streamRenderIntervalMs?: number;
    /** How often text that arrived since the last Markdown render appears, as fading-in plain
     *  text (default: 100 ms). */
    streamSpanIntervalMs?: number;
}

export const ChatConfigContext = createContext<ChatConfigValue>({});

/** Provides defaults (theme, icons, translator, custom renderers, plugins) to a subtree.
 *  Nesting is supported: inner providers override only the fields they specify. */
export function ChatConfig(p: ChatConfigValue & { children: ReactNode }) {
    const outer = useContext(ChatConfigContext);
    const merged = useMemo<ChatConfigValue>(() => ({
        ...outer,
        ...(p.theme !== undefined && { theme: p.theme }),
        ...(p.translator !== undefined && { translator: p.translator }),
        ...(p.renderPaneTabs !== undefined && { renderPaneTabs: p.renderPaneTabs }),
        ...(p.renderFileEditor !== undefined && { renderFileEditor: p.renderFileEditor }),
        ...(p.outputPlugins !== undefined && { outputPlugins: p.outputPlugins }),
        ...(p.postProcessors !== undefined && { postProcessors: p.postProcessors }),
        ...(p.fileContextActions !== undefined && { fileContextActions: p.fileContextActions }),
        ...(p.streamRenderIntervalMs !== undefined && { streamRenderIntervalMs: p.streamRenderIntervalMs }),
        ...(p.streamSpanIntervalMs !== undefined && { streamSpanIntervalMs: p.streamSpanIntervalMs }),
        ...((p.icons || outer.icons) && { icons: { ...outer.icons, ...p.icons } }),
        ...((p.harnessIcons || outer.harnessIcons) && {
            harnessIcons: { ...outer.harnessIcons, ...p.harnessIcons },
        }),
        ...((p.markdownRenderers || outer.markdownRenderers) && {
            markdownRenderers: { ...outer.markdownRenderers, ...p.markdownRenderers },
        }),
    }), [
        outer, p.theme, p.icons, p.harnessIcons, p.translator, p.markdownRenderers, p.outputPlugins,
        p.postProcessors, p.renderPaneTabs, p.renderFileEditor, p.fileContextActions,
        p.streamRenderIntervalMs, p.streamSpanIntervalMs,
    ]);
    return <ChatConfigContext.Provider value={merged}>{p.children}</ChatConfigContext.Provider>;
}

/** Gets the ambient `ChatConfig` merged with built-in inline SVG default icons. */
export function useChatConfig(): Omit<ChatConfigValue, 'icons'> & { icons: Required<ChatIcons> } {
    const config = useContext(ChatConfigContext);
    return {
        ...config,
        icons: { ...defaultIcons, ...config.icons },
    };
}

function svgIcon(paths: ReactNode, size = 16, viewSize = 24) {
    return (
        <svg className="arc-icon" viewBox={`0 0 ${viewSize} ${viewSize}`} width={size} height={size}
            aria-hidden="true" fill="none" stroke="currentColor" strokeWidth={viewSize / 12}
            strokeLinecap="round" strokeLinejoin="round">
            {paths}
        </svg>
    );
}

const defaultIcons: Required<ChatIcons> = {
    sidebarToggle: svgIcon(<><rect x="3" y="4" width="18" height="16" rx="2"/><line x1="9" y1="4" x2="9" y2="20"/></>),
    bottomTray: svgIcon(<>
        <rect x="1.5" y="2.5" width="13" height="11" rx="1"/><line x1="1.5" y1="10.5" x2="14.5" y2="10.5"/>
    </>, 16, 16),
    rightPanel: svgIcon(<>
        <rect x="1.5" y="2.5" width="13" height="11" rx="1"/><line x1="10.5" y1="2.5" x2="10.5" y2="13.5"/>
    </>, 16, 16),
    newChat: svgIcon(<><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></>),
    picture: svgIcon(<>
        <rect x="3" y="5" width="18" height="14" rx="2"/>
        <circle cx="8.5" cy="10" r="1.5"/>
        <path d="M21 15l-5-5-6 6-3-3-4 4"/>
    </>),
    folder: svgIcon(<path d="M3 7a2 2 0 0 1 2-2h5l2 2h7a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>),
    send: svgIcon(<><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></>),
    stop: svgIcon(<rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor" stroke="none"/>),
    collapse: svgIcon(<polyline points="6 9 12 15 18 9"/>, 12),
    expand: svgIcon(<polyline points="9 6 15 12 9 18"/>, 12),
    styleMenu: svgIcon(<>
        <circle cx="6" cy="12" r="1.5" fill="currentColor"/>
        <circle cx="12" cy="12" r="1.5" fill="currentColor"/>
        <circle cx="18" cy="12" r="1.5" fill="currentColor"/>
    </>, 12),
    note: svgIcon(<>
        <path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/>
        <polyline points="14 3 14 9 20 9"/>
    </>, 13),
    rewind: svgIcon(<><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></>, 14),
    search: svgIcon(<><circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></>, 14),
    close: svgIcon(<><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></>, 13),
    copyToChat: <span>&#x26DB;</span>,
    copied: <span>&#x2713;</span>,
    toolCall: svgIcon(<path d={'M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 '
        + '7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z'}/>, 12),
    settings: svgIcon(<>
        <circle cx="12" cy="12" r="3"/>
        <path d={'M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 '
            + '1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06'
            + 'a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 '
            + '1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33'
            + 'H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06'
            + 'a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09'
            + 'a1.65 1.65 0 0 0-1.51 1z'}/>
    </>),
    back: svgIcon(<><line x1="19" y1="12" x2="5" y2="12"/><polyline points="12 19 5 12 12 5"/></>),
    restore: (
        <svg className="arc-icon" viewBox="0 0 455 455" width={12} height={12} aria-hidden="true" fill="currentColor">
            <path d={'M404.9 283.9c0 94.3-76.7 171-171 171h-60.5c-10 0-18.2-8.1-18.2-18.2v-6c0-10 8.1-18.2 18.2-18.2'
                + 'h60.5c70.9 0 128.6-57.7 128.6-128.6S304.8 155.2 233.9 155.2H122.3l76.9 76.9c8.3 8.3 8.3 21.7 0 30'
                + 'c-8 8-22 8-30 0L56.1 149c-4-4-6.2-9.3-6.2-15s2.2-11 6.2-15L169.2 6c8-8 22-8 30 0c8.3 8.3 8.3 21.7 0 30'
                + 'l-76.9 76.9h111.7c94.3 0 171 76.7 171 171z'}/>
        </svg>
    ),
};

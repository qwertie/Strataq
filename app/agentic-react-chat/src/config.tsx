import { isHtmlHead, m, s } from '@loyc/hydral/react';
import React, {
    createContext, Fragment, useContext, useMemo, type CSSProperties, type ReactNode,
} from 'react';

import { cx, makePartProps } from './styles.js';
import { themeProps, type ChatTheme } from './theme.js';
import type {
    FileContextAction, MarkdownRenderers, OutputPlugin, PaneTabBarProps, TranscriptDecorator,
} from './types.js';

/** Customizable SVG icons used throughout the chat UI. */
export interface ChatIcons {
    sidebarToggle?: ReactNode;
    /** Shows or hides the BottomTray (a terminal). */
    bottomTray?: ReactNode;
    /** Shows or hides the right sidebar. */
    rightSidebar?: ReactNode;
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
    markdownRenderers?: MarkdownRenderers;
    outputPlugins?: readonly OutputPlugin[];
    /** Decorate the text of every `ThreadTranscript`. */
    decorators?: readonly TranscriptDecorator[];
    renderPaneTabs?: (props: PaneTabBarProps) => ReactNode;
    renderFileEditor?: (props: FileEditorRenderProps) => ReactNode;
    fileContextActions?: readonly FileContextAction[];
    /** How often streamed text is re-rendered as Markdown, besides right after each newline
     *  (default: 500 ms). */
    streamRenderIntervalMs?: number;
    /** How often text that arrived since the last Markdown render appears, as fading-in plain
     *  text (default: 100 ms). */
    streamSpanIntervalMs?: number;
    /** Whether to show margin notes and let the user add them (default: true). */
    allowNotes?: boolean;
    /** Whether transcript blocks show their buttons (collapse, block style and add note) while the
     *  pointer is over them or focus is in them (default: true). When false, margin notes and bars
     *  indicating the size of collapsed content remain visible. */
    blockControls?: boolean;
    /** The app's own elements, by the name of the slot (`Slot`) where components show them. A
     *  nested `ChatConfig` adds its slots' contents after those of outer ones. */
    slots?: Slots;
}

/** The context that each slot gives its contents, by slot name. Modules that render a `Slot` add
 *  its name here by declaration merging (see `components/slot-names.ts` for ARC's own slots), and
 *  apps can add slots of their own the same way. */
export interface SlotContexts {}

/** What a slot shows: elements, or a function of the slot's context that returns them. */
export type SlotContent<C> = ReactNode | ((context: C) => ReactNode);

/** Contents of slots by name, for `ChatConfigValue.slots`. */
export type Slots = { [K in keyof SlotContexts]?: SlotContent<SlotContexts[K]> | readonly SlotContent<SlotContexts[K]>[] };

/** Props of `Slot`: its name and, unless it is empty, its context. */
export type SlotProps<K extends keyof SlotContexts> = { name: K }
    & ({} extends SlotContexts[K] ? { context?: SlotContexts[K] } : { context: SlotContexts[K] });

/** A place where apps insert their own elements: shows the contents that the ambient
 *  `ChatConfig`s give for the slot `name` (`ChatConfigValue.slots`), or nothing. */
export function Slot<K extends keyof SlotContexts>(p: SlotProps<K>) {
    const contents = useContext(ChatConfigContext).slots?.[p.name];
    if (contents === undefined) {
        return null;
    }
    const context = (p.context ?? {}) as SlotContexts[K];
    const list: readonly SlotContent<SlotContexts[K]>[] = Array.isArray(contents) ? contents : [contents];
    return (
        <>
            {list.map((content, i) => (
                <Fragment key={i}>{typeof content === 'function' ? content(context) : content}</Fragment>
            ))}
        </>
    );
}

export const ChatConfigContext = createContext<ChatConfigValue>({});

/** Provides defaults (theme, icons, custom renderers, plugins) to a subtree.
 *  Nesting is supported: inner providers override only the fields they specify. */
export function ChatConfig(p: ChatConfigValue & { children: ReactNode }) {
    const outer = useContext(ChatConfigContext);
    const merged = useMemo<ChatConfigValue>(() => ({
        ...outer,
        ...(p.theme !== undefined && { theme: p.theme }),
        ...(p.renderPaneTabs !== undefined && { renderPaneTabs: p.renderPaneTabs }),
        ...(p.renderFileEditor !== undefined && { renderFileEditor: p.renderFileEditor }),
        ...(p.outputPlugins !== undefined && { outputPlugins: p.outputPlugins }),
        ...(p.decorators !== undefined && { decorators: p.decorators }),
        ...(p.fileContextActions !== undefined && { fileContextActions: p.fileContextActions }),
        ...(p.streamRenderIntervalMs !== undefined && { streamRenderIntervalMs: p.streamRenderIntervalMs }),
        ...(p.streamSpanIntervalMs !== undefined && { streamSpanIntervalMs: p.streamSpanIntervalMs }),
        ...(p.allowNotes !== undefined && { allowNotes: p.allowNotes }),
        ...(p.blockControls !== undefined && { blockControls: p.blockControls }),
        ...((p.icons || outer.icons) && { icons: { ...outer.icons, ...p.icons } }),
        ...((p.harnessIcons || outer.harnessIcons) && {
            harnessIcons: { ...outer.harnessIcons, ...p.harnessIcons },
        }),
        ...((p.markdownRenderers || outer.markdownRenderers) && {
            markdownRenderers: { ...outer.markdownRenderers, ...p.markdownRenderers },
        }),
        ...(p.slots && { slots: mergeSlots(outer.slots, p.slots) }),
    }), [
        outer, p.theme, p.icons, p.harnessIcons, p.markdownRenderers, p.outputPlugins,
        p.decorators, p.renderPaneTabs, p.renderFileEditor, p.fileContextActions,
        p.streamRenderIntervalMs, p.streamSpanIntervalMs, p.allowNotes, p.blockControls, p.slots,
    ]);
    return <ChatConfigContext.Provider value={merged}>{p.children}</ChatConfigContext.Provider>;
}

/** Gets the ambient `ChatConfig` merged with built-in inline SVG default icons. */
export function useChatConfig(): Omit<ChatConfigValue, 'icons'> & { icons: Required<ChatIcons> } {
    const config = useContext(ChatConfigContext);
    return {
        ...config,
        icons: { ...getDefaultIcons(), ...config.icons },
    };
}

/** Gets the props of a chat's root, a `c.Div` with the class `arc-shell`, in `theme` or the ambient
 *  `ChatConfig`'s: `<c.Div {...useShellProps()}>`. */
export function useShellProps(p: { theme?: ChatTheme | string; className?: string; style?: CSSProperties } = {}) {
    const config = useContext(ChatConfigContext);
    let theme = p.theme ?? config.theme;
    if (typeof theme === 'object' && !isHtmlHead()) {
        // Other heads have no color schemes, and warn about the CSS property
        theme = { ...theme, colorScheme: undefined };
    }
    return makePartProps(themeProps(theme, cx('arc-shell', p.className), p.style));
}

/** Icons made of text, for compact terminal output or a head that cannot draw SVG:
 *  `<ChatConfig icons={textIcons}>`. */
export const textIcons: Required<ChatIcons> = {
    sidebarToggle: '☰', bottomTray: '⊥', rightSidebar: '⊣', newChat: '+', picture: '▣', folder: '▤', send: '➤', stop: '■',
    collapse: '▾', expand: '▸', styleMenu: '…', note: '✎', rewind: '↺', search: '⌕', close: '×', copyToChat: '⛛',
    copied: '✓', toolCall: '⚒', settings: '⚙', back: '←', restore: '↶',
};

/** Adds the contents of `inner`'s slots after those of `outer`. */
function mergeSlots(outer: Slots | undefined, inner: Slots): Slots {
    const merged: Record<string, unknown> = { ...outer };
    for (const [name, content] of Object.entries(inner)) {
        merged[name] = name in merged ? [merged[name], content].flat() : content;
    }
    return merged as Slots;
}

/** Gets the built-in icons, made once for the head that `initUi` installed: JSX captures registry
 *  entries such as `m.Svg` when it runs, so it can't run when this module loads. */
function getDefaultIcons(): Required<ChatIcons> {
    if (defaultIcons?.svg !== m.Svg) {
        defaultIcons = { svg: m.Svg, icons: makeDefaultIcons() };
    }
    return defaultIcons.icons;
}

let defaultIcons: { svg: unknown; icons: Required<ChatIcons> } | undefined;

function svgIcon(paths: ReactNode, size = 16, viewSize = 24) {
    return (
        <m.Svg className="arc-icon" viewBox={`0 0 ${viewSize} ${viewSize}`} width={size} height={size}
            aria-hidden fill="none" stroke="currentColor" strokeWidth={viewSize / 12}
            strokeLinecap="round" strokeLinejoin="round">
            {paths}
        </m.Svg>
    );
}

const makeDefaultIcons = (): Required<ChatIcons> => ({
    sidebarToggle: svgIcon(<>
        <s.Rect x="3" y="4" width="18" height="16" rx="2"/><s.Line x1="9" y1="4" x2="9" y2="20"/>
    </>),
    bottomTray: svgIcon(<>
        <s.Rect x="1.5" y="2.5" width="13" height="11" rx="1"/><s.Line x1="1.5" y1="10.5" x2="14.5" y2="10.5"/>
    </>, 16, 16),
    rightSidebar: svgIcon(<>
        <s.Rect x="1.5" y="2.5" width="13" height="11" rx="1"/><s.Line x1="10.5" y1="2.5" x2="10.5" y2="13.5"/>
    </>, 16, 16),
    newChat: svgIcon(<><s.Line x1="12" y1="5" x2="12" y2="19"/><s.Line x1="5" y1="12" x2="19" y2="12"/></>),
    picture: svgIcon(<>
        <s.Rect x="3" y="5" width="18" height="14" rx="2"/>
        <s.Circle cx="8.5" cy="10" r="1.5"/>
        <s.Path d="M21 15l-5-5-6 6-3-3-4 4"/>
    </>),
    folder: svgIcon(<s.Path d="M3 7a2 2 0 0 1 2-2h5l2 2h7a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>),
    send: svgIcon(<><s.Line x1="22" y1="2" x2="11" y2="13"/><s.Polygon points="22 2 15 22 11 13 2 9 22 2"/></>),
    stop: svgIcon(<s.Rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor" stroke="none"/>),
    collapse: svgIcon(<s.Polyline points="6 9 12 15 18 9"/>, 12),
    expand: svgIcon(<s.Polyline points="9 6 15 12 9 18"/>, 12),
    styleMenu: svgIcon(<>
        <s.Circle cx="6" cy="12" r="1.5" fill="currentColor"/>
        <s.Circle cx="12" cy="12" r="1.5" fill="currentColor"/>
        <s.Circle cx="18" cy="12" r="1.5" fill="currentColor"/>
    </>, 12),
    note: svgIcon(<>
        <s.Path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/>
        <s.Polyline points="14 3 14 9 20 9"/>
    </>, 13),
    rewind: svgIcon(<><s.Polyline points="1 4 1 10 7 10"/><s.Path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></>, 14),
    search: svgIcon(<><s.Circle cx="11" cy="11" r="7"/><s.Line x1="21" y1="21" x2="16.65" y2="16.65"/></>, 14),
    close: svgIcon(<><s.Line x1="18" y1="6" x2="6" y2="18"/><s.Line x1="6" y1="6" x2="18" y2="18"/></>, 13),
    copyToChat: <m.Span>&#x26DB;</m.Span>,
    copied: <m.Span>&#x2713;</m.Span>,
    toolCall: svgIcon(<s.Path d={'M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 '
        + '7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z'}/>, 12),
    settings: svgIcon(<>
        <s.Circle cx="12" cy="12" r="3"/>
        <s.Path d={'M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 '
            + '1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06'
            + 'a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 '
            + '1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33'
            + 'H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06'
            + 'a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09'
            + 'a1.65 1.65 0 0 0-1.51 1z'}/>
    </>),
    back: svgIcon(<><s.Line x1="19" y1="12" x2="5" y2="12"/><s.Polyline points="12 19 5 12 12 5"/></>),
    restore: (
        <m.Svg className="arc-icon" viewBox="0 0 455 455" width={12} height={12} aria-hidden fill="currentColor">
            <s.Path d={'M404.9 283.9c0 94.3-76.7 171-171 171h-60.5c-10 0-18.2-8.1-18.2-18.2v-6c0-10 8.1-18.2 18.2-18.2'
                + 'h60.5c70.9 0 128.6-57.7 128.6-128.6S304.8 155.2 233.9 155.2H122.3l76.9 76.9c8.3 8.3 8.3 21.7 0 30'
                + 'c-8 8-22 8-30 0L56.1 149c-4-4-6.2-9.3-6.2-15s2.2-11 6.2-15L169.2 6c8-8 22-8 30 0'
                + 'c8.3 8.3 8.3 21.7 0 30l-76.9 76.9h111.7c94.3 0 171 76.7 171 171z'}/>
        </m.Svg>
    ),
});

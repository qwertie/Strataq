import { c } from '@loyc/hydral/react';
import React, { useState } from 'react';

import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { Draggable } from '../layout/Draggable.js';
import { reactive } from '../reactivity.js';
import { makePartProps } from '../styles.js';
import { t } from '../translation.js';
import type { PaneTabBarProps } from '../types.js';
import { BottomTray } from './BottomTray.js';
import type { PaneKinds } from './pane-kinds.js';

/** Draws the selected conversation of some type in `ConversationArea`. */
export type ConversationView = (thread: ThreadViewModel) => React.ReactNode;

/** Props for `ConversationArea`. */
export interface ConversationAreaProps {
    /** The selected conversation, if any. */
    thread: ThreadViewModel | undefined;
    /** Views of conversation types (`ThreadViewModel.type`); unknown types use the `chat` view. */
    views: Readonly<Record<string, ConversationView>> & { chat: ConversationView };
    /** Draws the bottom tray's panes by kind (default: `makeDefaultPaneKinds()`). */
    paneKinds?: PaneKinds;
    renderPaneTabs?: (props: PaneTabBarProps) => React.ReactNode;
    /** Initial height of the bottom tray in px (default 240). */
    initialTrayHeight?: number;
    className?: string;
    style?: React.CSSProperties;
}

/** The middle of the chat: the selected conversation, drawn by the view of its type, with its
 *  `BottomTray` below it when open. */
export const ConversationArea = reactive(function ConversationArea(p: ConversationAreaProps) {
    const thread = p.thread;
    const [trayHeight, setTrayHeight] = useState(p.initialTrayHeight ?? 240);
    // The tray follows the conversation as a sibling, so opening it doesn't remount the conversation
    return (
        <c.Div {...makePartProps(p, 'arc-conversation-area')}>
            {thread && (p.views[thread.type] ?? p.views.chat)(thread)}
            {thread?.isBottomTrayOpen && <>
                <Draggable className="arc-split-bar arc-split-bar-h" role="separator" aria-orientation="horizontal"
                    aria-label={t('Resize bottom tray')} aria-valuemin={MIN_TRAY_HEIGHT} aria-valuenow={trayHeight}
                    keyStep={10} yPerPixel={-1} yValue={{
                        get: () => trayHeight,
                        set: height => setTrayHeight(Math.max(MIN_TRAY_HEIGHT, height)),
                    }} />
                <c.Div className="arc-split-primary" style={{ height: trayHeight, flexShrink: 0 }}>
                    <BottomTray thread={thread} paneKinds={p.paneKinds} renderPaneTabs={p.renderPaneTabs} />
                </c.Div>
            </>}
        </c.Div>
    );
});

const MIN_TRAY_HEIGHT = 80;

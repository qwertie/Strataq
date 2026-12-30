import React from 'react';

import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { Slot } from '../config.js';
import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';
import type { PaneTabBarProps } from '../types.js';
import { FreshRightSidebarMenu } from './FreshRightSidebarMenu.js';
import type { PaneKinds } from './pane-kinds.js';
import { PaneGroup } from './PaneGroup.js';

/** Props for `RightSidebar`. */
export interface RightSidebarProps {
    thread: ThreadViewModel;
    /** Draws the panes by kind (default: `makeDefaultPaneKinds()`). */
    paneKinds?: PaneKinds;
    renderPaneTabs?: (props: PaneTabBarProps) => React.ReactNode;
    className?: string;
    style?: React.CSSProperties;
}

/** The conversation's `'right'` panes, e.g. HTML previews, file editors, workspace search, file
 *  manager, subagents and terminals; with none, it shows a `FreshRightSidebarMenu`. */
export const RightSidebar = reactive(function RightSidebar(p: RightSidebarProps) {
    return (
        <PaneGroup thread={p.thread} placement="right" paneKinds={p.paneKinds} renderTabs={p.renderPaneTabs}
            className={cx('arc-right-sidebar', p.className)} style={p.style}
            above={<Slot name="rightSidebar.top" context={{ thread: p.thread }} />}
            emptyContent={<FreshRightSidebarMenu thread={p.thread} />} />
    );
});

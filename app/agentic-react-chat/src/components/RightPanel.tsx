import React from 'react';

import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';
import type { PaneTabBarProps } from '../types.js';
import { FreshRightSidebarMenu } from './FreshRightSidebarMenu.js';
import type { PaneKinds } from './pane-kinds.js';
import { PaneGroup } from './PaneGroup.js';

/** Props for `RightPanel`. */
export interface RightPanelProps {
    thread: ThreadViewModel;
    /** Draws the panes by kind (default: `makeDefaultPaneKinds()`). */
    paneKinds?: PaneKinds;
    renderPaneTabs?: (props: PaneTabBarProps) => React.ReactNode;
    className?: string;
    style?: React.CSSProperties;
}

/** The conversation's `'right'` panes, e.g. HTML previews, file editors, workspace search, file
 *  manager, subagents and terminals; with none, it shows a `FreshRightSidebarMenu`. */
export const RightPanel = reactive(function RightPanel(p: RightPanelProps) {
    return (
        <PaneGroup thread={p.thread} placement="right" paneKinds={p.paneKinds} renderTabs={p.renderPaneTabs}
            className={cx('arc-right-panel', p.className)} style={p.style}
            emptyContent={<FreshRightSidebarMenu thread={p.thread} />} />
    );
});

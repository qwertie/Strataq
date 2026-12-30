import { c, m } from '@loyc/hydral/react';
import React, { useMemo } from 'react';

import { useChatConfig } from '../config.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { reactive } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import type { PanePlacement, PaneTabBarProps } from '../types.js';
import { makeDefaultPaneKinds, type PaneKinds } from './pane-kinds.js';

/** Props for `PaneGroup`. */
export interface PaneGroupProps {
    thread: ThreadViewModel;
    /** Which of the conversation's panes to show (`Pane.placement`). */
    placement: PanePlacement;
    /** Draws the panes by kind (default: `makeDefaultPaneKinds()`). */
    paneKinds?: PaneKinds;
    /** Draws the tab bar (default: `ChatConfig.renderPaneTabs`, else a built-in one). */
    renderTabs?: (props: PaneTabBarProps) => React.ReactNode;
    /** Shown above the tabs. */
    above?: React.ReactNode;
    /** Shown beside the tabs, e.g. a button that hides the group. */
    actions?: React.ReactNode;
    /** Shown when the group has no panes. */
    emptyContent?: React.ReactNode;
    className?: string;
    style?: React.CSSProperties;
}

/** The panes of one placement of a conversation, as tabs of which the active one shows. Panes of
 *  a kind that `paneKinds` doesn't know show nothing. */
export const PaneGroup = reactive(function PaneGroup(p: PaneGroupProps) {
    const config = useChatConfig();
    const defaultKinds = useMemo(() => makeDefaultPaneKinds(), []);
    const panes = p.thread.panes;
    const group = panes.getPanes(p.placement);
    const active = panes.getActive(p.placement);
    const renderTabs = p.renderTabs ?? config.renderPaneTabs ?? DefaultPaneTabBar;
    return (
        <c.Div {...makePartProps(p, cx('arc-pane-group', `arc-pane-group-${p.placement}`))}>
            {p.above}
            <c.Div className="arc-pane-group-head">
                {renderTabs({
                    panes: group,
                    activePaneId: active?.id,
                    onSelect: id => panes.select(id),
                    onClose: id => panes.close(id),
                })}
                {p.actions}
            </c.Div>
            <c.Div className="arc-pane-group-body">
                {active ? (p.paneKinds ?? defaultKinds)[active.kind]?.(active, p.thread) ?? null : p.emptyContent}
            </c.Div>
        </c.Div>
    );
});

/** The tabs of the panes: an `m.TabStrip` whose tabs close with their × or the Delete key. */
function DefaultPaneTabBar(p: PaneTabBarProps): React.ReactNode {
    return (
        <m.TabStrip className="arc-tab-bar" onClose={p.onClose}
            tabs={p.panes.map(pane => ({
                id: pane.id,
                label: <m.Span className="arc-tab-title" title={pane.title}>{pane.title}</m.Span>,
                closable: true,
            }))}
            selected={{ get: () => p.activePaneId ?? '', set: p.onSelect }} />
    );
}

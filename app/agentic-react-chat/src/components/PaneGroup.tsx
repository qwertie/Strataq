import React, { useMemo } from 'react';

import { useChatConfig } from '../config.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { t } from '../i18n.js';
import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';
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
        <div className={cx('arc-pane-group', `arc-pane-group-${p.placement}`, p.className)} style={p.style}>
            <div className="arc-pane-group-head">
                {renderTabs({
                    panes: group,
                    activePaneId: active?.id,
                    onSelect: id => panes.select(id),
                    onClose: id => panes.close(id),
                })}
                {p.actions}
            </div>
            <div className="arc-pane-group-body">
                {active ? (p.paneKinds ?? defaultKinds)[active.kind]?.(active, p.thread) ?? null : p.emptyContent}
            </div>
        </div>
    );
});

function DefaultPaneTabBar(p: PaneTabBarProps): React.ReactNode {
    return (
        <div className="arc-tab-bar" role="tablist">
            {p.panes.map(pane => {
                const isActive = pane.id === p.activePaneId;
                return (
                    <div
                        key={pane.id}
                        role="tab"
                        tabIndex={isActive ? 0 : -1}
                        aria-selected={isActive}
                        className={cx('arc-tab', isActive && 'arc-active')}
                        onClick={() => p.onSelect(pane.id)}
                        onKeyDown={event => {
                            if (event.target === event.currentTarget && (event.key === 'Enter' || event.key === ' ')) {
                                event.preventDefault();
                                p.onSelect(pane.id);
                            }
                        }}
                    >
                        <span className="arc-tab-title" title={pane.title}>
                            {pane.title}
                        </span>
                        <button
                            type="button"
                            className="arc-tab-close"
                            aria-label={t('Close {title}', { title: pane.title })}
                            onClick={event => {
                                event.stopPropagation();
                                p.onClose(pane.id);
                            }}
                        >
                            ×
                        </button>
                    </div>
                );
            })}
        </div>
    );
}

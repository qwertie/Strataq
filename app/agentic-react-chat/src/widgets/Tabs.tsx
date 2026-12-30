import { m } from '@loyc/hydral/react';
import React, { type ReactNode } from 'react';

import { cx } from '../styles.js';

/** A tab of `Tabs`. */
export interface TabInfo {
    id: string;
    label: ReactNode;
}

/** Props for `Tabs`. */
export interface TabsProps {
    tabs: readonly TabInfo[];
    selectedId: string;
    onSelect(id: string): void;
    /** Gets the `id` of a tab's panel, for `aria-controls`. */
    getPanelId?(tabId: string): string;
    ariaLabel?: string;
    className?: string;
}

/** A row of tabs; the arrow keys, Home and End move between them. The caller shows the panels.
 *  `m.TabStrip` from `@loyc/hydral/react`, with ARC's props. */
export function Tabs(p: TabsProps) {
    return (
        <m.TabStrip tabs={p.tabs.map(tab => ({ ...tab, panelId: p.getPanelId?.(tab.id) }))}
            selected={{ get: () => p.selectedId, set: p.onSelect }} aria-label={p.ariaLabel}
            className={cx('arc-tabs', p.className)} />
    );
}

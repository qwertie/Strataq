import React, { type KeyboardEvent, type ReactNode } from 'react';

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

/** A row of tabs; the arrow keys, Home and End move between them. The caller shows the panels. */
export function Tabs(p: TabsProps) {
    return (
        <div role="tablist" aria-label={p.ariaLabel} className={cx('arc-tabs', p.className)} onKeyDown={onKeyDown}>
            {p.tabs.map(tab => (
                <button key={tab.id} type="button" role="tab" aria-selected={tab.id === p.selectedId}
                    aria-controls={p.getPanelId?.(tab.id)} tabIndex={tab.id === p.selectedId ? 0 : -1}
                    className="arc-tab" onClick={() => p.onSelect(tab.id)}>
                    {tab.label}
                </button>
            ))}
        </div>
    );

    function onKeyDown(e: KeyboardEvent<HTMLDivElement>) {
        const index = p.tabs.findIndex(tab => tab.id === p.selectedId);
        const targets: Record<string, number | undefined> = {
            ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: p.tabs.length - 1,
        };
        const target = targets[e.key];
        if (target !== undefined && p.tabs.length > 0) {
            e.preventDefault();
            const next = (target + p.tabs.length) % p.tabs.length;
            p.onSelect(p.tabs[next].id);
            (e.currentTarget.children[next] as HTMLElement | undefined)?.focus();
        }
    }
}

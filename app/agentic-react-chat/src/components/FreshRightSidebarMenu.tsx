import React, { useId } from 'react';

import { useChatConfig } from '../config.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { t } from '../i18n.js';
import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';

/** Props for `FreshRightSidebarMenu`. */
export interface FreshRightSidebarMenuProps {
    thread: ThreadViewModel;
    className?: string;
}

/** What the right panel offers when it has no tabs: the selected conversation's subagents, and a
 *  new terminal (if the view model has `terminals`), with a button that closes the panel. */
export const FreshRightSidebarMenu = reactive(function FreshRightSidebarMenu(p: FreshRightSidebarMenuProps) {
    const thread = p.thread;
    const vm = thread.vm;
    const config = useChatConfig();
    const headingId = useId();
    const subagents = thread.subagents;
    const isEmpty = subagents.length === 0 && !vm.terminals;
    return (
        <div className={cx('arc-fresh-sidebar-menu', p.className)}>
            <button type="button" className="arc-icon-btn arc-fresh-sidebar-menu-close"
                aria-label={t('Close right panel')} title={t('Close right panel')}
                onClick={() => thread.panes.setOpen('right', false)}>
                {config.icons.close}
            </button>
            {subagents.length > 0 && (
                <div className="arc-fresh-sidebar-menu-group" role="group" aria-labelledby={headingId}>
                    <div className="arc-fresh-sidebar-menu-heading" id={headingId}>{t('Subagent:')}</div>
                    {subagents.map(meta => (
                        <button key={meta.id} type="button" className="arc-fresh-sidebar-menu-item"
                            onClick={() => void vm.openSubagent(meta.id)}>
                            {meta.title}
                        </button>
                    ))}
                </div>
            )}
            {vm.terminals && (
                <button type="button" className="arc-fresh-sidebar-menu-item"
                    onClick={() => thread.openTerminal()}>
                    {config.icons.bottomTray}
                    {t('Open terminal')}
                </button>
            )}
            {isEmpty && <div className="arc-fresh-sidebar-menu-empty">{t('Nothing to show here yet.')}</div>}
        </div>
    );
});

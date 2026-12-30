import { c, m } from '@loyc/hydral/react';
import React, { useId } from 'react';

import { Slot, useChatConfig } from '../config.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';
import { t } from '../translation.js';

/** Props for `FreshRightSidebarMenu`. */
export interface FreshRightSidebarMenuProps {
    thread: ThreadViewModel;
    className?: string;
}

/** What the right sidebar offers when it has no tabs: the selected conversation's subagents, and a
 *  new terminal (if the view model has `terminals`), with a button that closes the panel. */
export const FreshRightSidebarMenu = reactive(function FreshRightSidebarMenu(p: FreshRightSidebarMenuProps) {
    const thread = p.thread;
    const vm = thread.vm;
    const config = useChatConfig();
    const headingId = useId();
    const subagents = thread.subagents;
    const isEmpty = subagents.length === 0 && !vm.terminals;
    return (
        <c.Div className={cx('arc-fresh-sidebar-menu', p.className)}>
            <m.Button className="arc-icon-btn arc-fresh-sidebar-menu-close"
                aria-label={t('Close right sidebar')} title={t('Close right sidebar')}
                onClick={() => thread.panes.setOpen('right', false)}>
                {config.icons.close}
            </m.Button>
            {subagents.length > 0 && (
                <c.Div className="arc-fresh-sidebar-menu-group" role="group" aria-labelledby={headingId}>
                    <c.Div className="arc-fresh-sidebar-menu-heading" id={headingId}>{t('Subagent:')}</c.Div>
                    {subagents.map(meta => (
                        <m.Button key={meta.id} className="arc-fresh-sidebar-menu-item"
                            onClick={() => void vm.openSubagent(meta.id)}>
                            {meta.title}
                        </m.Button>
                    ))}
                </c.Div>
            )}
            {vm.terminals && (
                <m.Button className="arc-fresh-sidebar-menu-item" onClick={() => thread.openTerminal()}>
                    {config.icons.bottomTray}
                    {t('Open terminal')}
                </m.Button>
            )}
            <Slot name="rightSidebarMenu.items" context={{ thread }} />
            {isEmpty && <c.Div className="arc-fresh-sidebar-menu-empty">{t('Nothing to show here yet.')}</c.Div>}
        </c.Div>
    );
});

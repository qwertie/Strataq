import { c, e, m } from '@loyc/hydral/react';
import type {} from '@loyc/hydral-html';
import React, { type ReactNode } from 'react';

import { Slot, useChatConfig } from '../config.js';
import type { ArcViewModel } from '../core/ArcViewModel.js';
import type { ThreadListPlugin } from '../plugins/thread-list-plugin.js';
import { reactive } from '../reactivity.js';
import { makePartProps } from '../styles.js';
import { t } from '../translation.js';
import { SettingsToolbar } from './SettingsToolbar.js';
import { ThreadList } from './ThreadList.js';

/** Props for `LeftSidebar`. */
export interface LeftSidebarProps {
    vm: ArcViewModel;
    /** Add sections, menu items and statuses to the `ThreadList` (default:
     *  `makeDefaultThreadListPlugins()`). */
    plugins?: readonly ThreadListPlugin[];
    /** The toolbar at the bottom (default: a `SettingsToolbar` without a Settings button). */
    toolbar?: ReactNode;
    className?: string;
    style?: React.CSSProperties;
}

/** The sidebar of conversations: a search box and a New chat button above the `ThreadList`, and
 *  a toolbar (`SettingsToolbar`) below it. */
export const LeftSidebar = reactive(function LeftSidebar(p: LeftSidebarProps) {
    const vm = p.vm;
    const catalog = vm.catalog;
    const { icons } = useChatConfig();
    return (
        <c.Div {...makePartProps(p, 'arc-left-sidebar')} role="complementary" aria-label={t('Conversations')}>
            <c.Div className="arc-left-sidebar-head">
                <e.TextBox
                    className="arc-thread-search"
                    value={{ get: () => catalog.searchQuery, set: query => void catalog.setSearchQuery(query) }}
                    placeholder={t('Search chats...')}
                    label={t('Search chats')}
                    labelPlacement="none"
                    htmlInput={{ type: 'search' }}
                />
                <m.Button
                    className="arc-icon-btn"
                    title={t('New chat')}
                    aria-label={t('New chat')}
                    onClick={() => void vm.newThread()}
                >
                    {icons.newChat}
                </m.Button>
            </c.Div>
            <Slot name="sidebar.top" context={{ vm }} />
            <ThreadList vm={vm} plugins={p.plugins} />
            <Slot name="sidebar.bottom" context={{ vm }} />
            {p.toolbar ?? <SettingsToolbar vm={vm} />}
        </c.Div>
    );
});

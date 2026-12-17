import React from 'react';

import { useChatConfig } from '../config.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { t } from '../i18n.js';
import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';

/** Props for `ChatToolbar`. */
export interface ChatToolbarProps {
    thread: ThreadViewModel;
    className?: string;
}

/** Buttons in the first row of the conversation (as `ThreadTranscriptProps.header`), at its top left
 *  and pinned there as it scrolls: they show or hide the BottomTray (if the view model has
 *  `terminals`) and the right panel. */
export const ChatToolbar = reactive(function ChatToolbar(p: ChatToolbarProps) {
    const thread = p.thread;
    const config = useChatConfig();
    const trayOpen = thread.isBottomTrayOpen;
    const panelOpen = thread.panes.isOpen('right');
    return (
        <div className={cx('arc-chat-toolbar', p.className)}>
            <div className="arc-chat-toolbar-buttons">
                {thread.vm.terminals && renderToggle(trayOpen, trayOpen ? t('Hide terminal') : t('Show terminal'),
                    config.icons.bottomTray, () => thread.setBottomTrayOpen(!trayOpen))}
                {renderToggle(panelOpen, panelOpen ? t('Hide right panel') : t('Show right panel'),
                    config.icons.rightPanel, () => thread.panes.setOpen('right', !panelOpen))}
            </div>
        </div>
    );

    function renderToggle(pressed: boolean, label: string, icon: React.ReactNode, toggle: () => void) {
        return (
            <button type="button" className="arc-icon-btn" aria-pressed={pressed} aria-label={label} title={label}
                onClick={toggle}>
                {icon}
            </button>
        );
    }
});

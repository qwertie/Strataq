import { m } from '@loyc/hydral/react';
import React from 'react';

import { Slot, useChatConfig } from '../config.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';
import { t } from '../translation.js';
import type { PaneTabBarProps } from '../types.js';
import type { PaneKinds } from './pane-kinds.js';
import { PaneGroup } from './PaneGroup.js';

/** Props for `BottomTray`. */
export interface BottomTrayProps {
    thread: ThreadViewModel;
    /** Draws the panes by kind (default: `makeDefaultPaneKinds()`). */
    paneKinds?: PaneKinds;
    renderPaneTabs?: (props: PaneTabBarProps) => React.ReactNode;
    className?: string;
}

/** The area below the conversation, which holds its `'bottom'` panes, e.g. its terminal
 *  (`ThreadViewModel.setBottomTrayOpen`). */
export const BottomTray = reactive(function BottomTray(p: BottomTrayProps) {
    const config = useChatConfig();
    return (
        <PaneGroup thread={p.thread} placement="bottom" paneKinds={p.paneKinds} renderTabs={p.renderPaneTabs}
            className={cx('arc-bottom-tray', p.className)}
            actions={<>
                <Slot name="bottomTray.toolbar" context={{ thread: p.thread }} />
                <m.Button className="arc-icon-btn" aria-label={t('Hide bottom tray')}
                    title={t('Hide bottom tray')} onClick={() => p.thread.setBottomTrayOpen(false)}>
                    {config.icons.close}
                </m.Button>
            </>} />
    );
});

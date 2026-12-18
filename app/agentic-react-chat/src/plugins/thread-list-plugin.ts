import type { ReactNode } from 'react';

import type { ChatIcons } from '../config.js';
import type { ArcViewModel } from '../core/ArcViewModel.js';
import type { ThreadMeta } from '../types.js';
import { makeIdleTimePlugin } from './idle-time-plugin.js';
import { makeArchivePlugin, makeSettlePlugin, makeWorkingSectionPlugin } from './section-plugins.js';
import { makeSnoozePlugin } from './snooze-plugin.js';

/** Adds sections, context menu items, statuses and settings to `ThreadList` and
 *  `SettingsView`. Optional thread list features are plugins, so leaving one out of
 *  `AgentChatProps.threadListPlugins` disables it. */
export interface ThreadListPlugin {
    readonly id: string;
    sections?: readonly ThreadSection[];
    /** Adds items to the context menu of `thread`. */
    getMenuItems?(thread: ThreadMeta, ctx: ThreadListContext): readonly ThreadMenuItem[];
    /** Gets the status shown at the top right of `thread` when `ArcViewModel.getThreadStatus`
     *  reports none. */
    getStatus?(thread: ThreadMeta, ctx: ThreadListContext): ThreadRowStatus | undefined;
    /** Gets a button shown at the top right of `thread` in place of its status while the pointer
     *  is over the thread or it has the focus, e.g. Settle. The button of the plugin whose section
     *  holds the thread wins, and then the first plugin's. */
    getCornerAction?(thread: ThreadMeta, ctx: ThreadListContext): ThreadCornerAction | undefined;
    /** Gets the earliest time after `ctx.now` when the plugin's sections or statuses of `threads`
     *  change, so that `ThreadList` is redrawn then. */
    getNextChange?(threads: readonly ThreadMeta[], ctx: ThreadListContext): number | undefined;
    /** Called when the user opens `thread`, and again while it is open whenever `ThreadList` is
     *  redrawn for a time from `getNextChange`. */
    onViewThread?(thread: ThreadMeta, ctx: ThreadListContext): void;
    /** Adds settings to `SettingsView`. */
    renderSettings?(vm: ArcViewModel): ReactNode;
}

/** What `ThreadListPlugin` methods see. */
export interface ThreadListContext {
    vm: ArcViewModel;
    /** The time `ThreadList` is drawn for (ms since the epoch). */
    now: number;
}

/** A section of `ThreadList`, under a divider showing its label. Threads that no section
 *  includes go in the main section at the top. */
export interface ThreadSection {
    id: string;
    /** English label, translated with `t`. */
    label: string;
    /** Position among the sections from the top, where the main section is at 0. */
    order: number;
    /** Decides which section gets a thread that several sections include: the highest. */
    priority: number;
    /** Whether Ctrl+1, Ctrl+2... can open the section's threads, as in the main section. */
    hasHotkeys?: boolean;
    /** Whether the section's threads show on one line: just the title and the status. */
    isCompact?: boolean;
    includes(thread: ThreadMeta, ctx: ThreadListContext): boolean;
}

/** An item of a thread's context menu in `ThreadList`. */
export interface ThreadMenuItem {
    label: string;
    /** Runs the item, unless it has a `submenu`. */
    onSelect?(): void;
    submenu?: readonly ThreadMenuItem[];
    disabled?: boolean;
    isDangerous?: boolean;
}

/** A button a plugin shows at the top right of a thread row (`ThreadListPlugin.getCornerAction`). */
export interface ThreadCornerAction extends Omit<ThreadMenuItem, 'submenu'> {
    /** An icon shown instead of the label, which becomes the button's tooltip. */
    icon?: keyof ChatIcons;
}

/** A status a plugin shows at the top right of a thread row. */
export interface ThreadRowStatus {
    label: string;
    /** Class of the status, e.g. `arc-woke`, to color it. */
    className: string;
}

/** Makes the built-in thread list plugins: Settle, Group working threads, Snooze, Archive and
 *  Idle time. */
export function makeDefaultThreadListPlugins(): ThreadListPlugin[] {
    return [
        makeSettlePlugin(), makeWorkingSectionPlugin(), makeSnoozePlugin(), makeArchivePlugin(), makeIdleTimePlugin(),
    ];
}

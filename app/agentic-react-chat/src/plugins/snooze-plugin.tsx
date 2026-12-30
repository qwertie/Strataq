import React from 'react';

import { SettingTextField } from '../components/SettingControls.js';
import { resolveTimeSpec } from '../time-spec.js';
import { t } from '../translation.js';
import type { ThreadMeta } from '../types.js';
import type { ThreadCornerAction, ThreadListContext, ThreadListPlugin } from './thread-list-plugin.js';

/** Key of the setting that lists the times offered by the Snooze menu, separated by commas. */
export const SNOOZE_TIMES_SETTING = 'snoozeTimes';
/** The default times offered by the Snooze menu. */
export const DEFAULT_SNOOZE_TIMES = '1 hour, 3 hours, 1 day, 9am, Sat 9am, Mon 9am';

/** Configuration options for `makeSnoozePlugin`. */
export interface SnoozePluginOptions {
    /** Default of the snooze times setting, e.g. `'30 min, 5pm, Mon 9am'` (see `resolveTimeSpec`;
     *  default: `DEFAULT_SNOOZE_TIMES`). */
    times?: string;
}

/** Makes a `ThreadListPlugin` that snoozes threads: a Snooze submenu moves a thread to a compact
 *  Snoozed section until a chosen time, when it returns with the status Woke until it is opened.
 *  In that section, a button unsnoozes a thread under the pointer. */
export function makeSnoozePlugin(options: SnoozePluginOptions = {}): ThreadListPlugin {
    const defaultTimes = options.times ?? DEFAULT_SNOOZE_TIMES;
    return {
        id: 'snooze',
        sections: [{ id: 'snoozed', label: 'Snoozed', order: 300, priority: 350, isCompact: true, includes: isSnoozed }],
        getMenuItems(thread, ctx) {
            if (isSnoozed(thread, ctx)) {
                return [makeUnsnoozeItem(thread, ctx)];
            }
            const submenu = getTimeSpecs(ctx).flatMap(spec => {
                const time = resolveTimeSpec(spec, new Date(ctx.now));
                return time ? [{
                    label: `${spec} (${formatTime(time)})`,
                    onSelect: () => snoozeUntil(thread, ctx, resolveTimeSpec(spec)?.getTime()),
                }] : [];
            });
            return [{ label: t('Snooze'), submenu }];
        },
        getCornerAction: (thread, ctx) => (isSnoozed(thread, ctx) ? makeUnsnoozeItem(thread, ctx) : undefined),
        getStatus: (thread, ctx) => (isWoke(thread, ctx) ? { label: t('Woke'), className: 'arc-woke' } : undefined),
        getNextChange(threads, ctx) {
            const times = threads.flatMap(thread => (isSnoozed(thread, ctx) ? [thread.snoozedUntil!] : []));
            return times.length > 0 ? Math.min(...times) : undefined;
        },
        onViewThread(thread, ctx) {
            if (isWoke(thread, ctx)) {
                snoozeUntil(thread, ctx, undefined);
            }
        },
        renderSettings(vm) {
            const times = vm.settings.get(SNOOZE_TIMES_SETTING, defaultTimes);
            const unknown = splitTimeSpecs(times).filter(spec => !resolveTimeSpec(spec));
            return (
                <SettingTextField key="snooze" label={t('Snooze times')} value={times}
                    hint={unknown.length > 0 && t('Not understood: {specs}', { specs: unknown.join(', ') })}
                    onCommit={value => vm.settings.set(SNOOZE_TIMES_SETTING, value)} />
            );
        },
    };

    function getTimeSpecs({ vm }: ThreadListContext): string[] {
        return splitTimeSpecs(vm.settings.get(SNOOZE_TIMES_SETTING, defaultTimes));
    }
}

function isSnoozed(thread: ThreadMeta, { now }: ThreadListContext): boolean {
    return thread.snoozedUntil !== undefined && thread.snoozedUntil > now;
}

function makeUnsnoozeItem(thread: ThreadMeta, ctx: ThreadListContext): ThreadCornerAction {
    return { label: t('Unsnooze'), icon: 'restore', onSelect: () => snoozeUntil(thread, ctx, undefined) };
}

function isWoke(thread: ThreadMeta, { now }: ThreadListContext): boolean {
    return thread.snoozedUntil !== undefined && thread.snoozedUntil <= now;
}

function snoozeUntil(thread: ThreadMeta, { vm }: ThreadListContext, time: number | undefined): void {
    void vm.catalog.update(thread.id, { snoozedUntil: time });
}

function splitTimeSpecs(list: string): string[] {
    return list.split(',').map(spec => spec.trim()).filter(Boolean);
}

function formatTime(time: Date): string {
    return time.toLocaleString(undefined, {
        weekday: 'short', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit',
    });
}

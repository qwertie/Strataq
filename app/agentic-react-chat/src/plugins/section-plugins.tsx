import React from 'react';

import { SettingToggle } from '../components/SettingControls.js';
import type { ArcViewModel } from '../core/ArcViewModel.js';
import { t } from '../translation.js';
import type { ThreadMeta } from '../types.js';
import type { ThreadCornerAction, ThreadListPlugin } from './thread-list-plugin.js';

/** Key of the setting that turns on the Working section of `makeWorkingSectionPlugin`. */
export const GROUP_WORKING_SETTING = 'groupWorking';

/** Makes a `ThreadListPlugin` that settles threads, moving them to a compact Settled section,
 *  from the context menu or a button that replaces the status of a thread under the pointer. */
export function makeSettlePlugin(): ThreadListPlugin {
    return {
        id: 'settle',
        sections: [{
            id: 'settled', label: 'Settled', order: 200, priority: 200, isCompact: true,
            includes: thread => !!thread.settled,
        }],
        getMenuItems: (thread, { vm }) => [makeSettleItem(thread, vm)],
        getCornerAction(thread, { vm }) {
            const item = makeSettleItem(thread, vm);
            return item.disabled ? undefined : item;
        },
    };

    function makeSettleItem(thread: ThreadMeta, vm: ArcViewModel): ThreadCornerAction {
        return {
            label: thread.settled ? t('Unsettle') : t('Settle'),
            icon: thread.settled ? 'restore' : undefined,
            disabled: !!vm.engine.getActivity(thread.id)?.isBusy,
            onSelect: () => void vm.catalog.setSettled(thread.id, !thread.settled),
        };
    }
}

/** Makes a `ThreadListPlugin` that archives threads, showing them (if the user chooses) in a
 *  compact Archived section, where a button unarchives a thread under the pointer. */
export function makeArchivePlugin(): ThreadListPlugin {
    return {
        id: 'archive',
        sections: [{
            id: 'archived', label: 'Archived', order: 400, priority: 400, isCompact: true,
            includes: thread => !!thread.archived,
        }],
        getMenuItems: (thread, { vm }) => [makeArchiveItem(thread, vm)],
        getCornerAction(thread, { vm }) {
            const item = makeArchiveItem(thread, vm);
            return thread.archived && !item.disabled ? item : undefined;
        },
        renderSettings: vm => (
            <SettingToggle key="archive" label={t('Show archived')} checked={vm.catalog.showArchived}
                onChange={checked => void vm.catalog.setShowArchived(checked)} />
        ),
    };

    function makeArchiveItem(thread: ThreadMeta, vm: ArcViewModel): ThreadCornerAction {
        return {
            label: thread.archived ? t('Unarchive') : t('Archive'),
            icon: thread.archived ? 'restore' : undefined,
            disabled: !!vm.engine.getActivity(thread.id)?.isBusy,
            onSelect: () => void vm.archiveThread(thread.id, !thread.archived),
        };
    }
}

/** Makes a `ThreadListPlugin` that, if the user chooses, moves working and waiting threads to
 *  a Working section above the Settled one. */
export function makeWorkingSectionPlugin(): ThreadListPlugin {
    return {
        id: 'working-section',
        sections: [{
            id: 'working',
            label: 'Working',
            order: 100,
            priority: 300,
            hasHotkeys: true,
            includes: (thread, { vm }) => vm.settings.get(GROUP_WORKING_SETTING, false)
                && ['working', 'waiting'].includes(vm.getThreadStatus(thread.id) ?? ''),
        }],
        renderSettings: vm => (
            <SettingToggle key="working-section" label={t('Group working threads')}
                checked={vm.settings.get(GROUP_WORKING_SETTING, false)}
                onChange={checked => vm.settings.set(GROUP_WORKING_SETTING, checked)} />
        ),
    };
}

import React, { type ReactNode } from 'react';

import type { ChatController } from '../core/ChatController.js';
import { t } from '../i18n.js';
import { reactive, useWatched } from '../reactivity.js';
import { makePartProps } from '../styles.js';
import type { PartStyle } from '../types.js';

/** Props for `SettingsView`. */
export interface SettingsViewProps extends PartStyle {
    controller: ChatController;
    /** Builds the settings from the built-in ones (default: just those), e.g. to add or omit some. */
    renderSettings?: (defaultItems: ReactNode) => ReactNode;
}

/** Settings that `AgentChat` shows in place of the conversation: Show archived, Auto-title and
 *  Group by working folder, plus whatever `renderSettings` adds. */
export const SettingsView = reactive(function SettingsView(p: SettingsViewProps) {
    const controller = useWatched(p.controller);
    const defaultItems = (
        <>
            <SettingToggle label={t('Show archived')} checked={controller.showArchived}
                onChange={checked => void controller.setShowArchived(checked)} />
            <SettingToggle label={t('Auto-title')} checked={controller.autoTitleEnabled}
                onChange={checked => controller.setAutoTitle(checked)} />
            <SettingToggle label={t('Group by working folder')} checked={controller.groupByFolder}
                onChange={checked => controller.setGroupByFolder(checked)} />
        </>
    );
    return (
        <section {...makePartProps(p, 'arc-settings')} aria-label={t('Settings')}>
            <h2 className="arc-settings-title">{t('Settings')}</h2>
            {p.renderSettings ? p.renderSettings(defaultItems) : defaultItems}
        </section>
    );
});

/** A labeled checkbox styled like the built-in settings of `SettingsView`. */
export function SettingToggle(p: { label: ReactNode; checked: boolean; onChange(checked: boolean): void }) {
    return (
        <label className="arc-setting">
            <input type="checkbox" checked={p.checked} onChange={e => p.onChange(e.target.checked)} />
            <span>{p.label}</span>
        </label>
    );
}

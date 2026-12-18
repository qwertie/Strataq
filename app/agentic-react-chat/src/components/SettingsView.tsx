import React, { useId, useState, type ReactNode } from 'react';

import { useChatConfig } from '../config.js';
import type { FollowupMode } from '../core/ActiveConversation.js';
import type { ArcViewModel } from '../core/ArcViewModel.js';
import { t } from '../i18n.js';
import { makeDefaultThreadListPlugins, type ThreadListPlugin } from '../plugins/thread-list-plugin.js';
import { reactive } from '../reactivity.js';
import { makePartProps } from '../styles.js';
import type { PartStyle } from '../types.js';
import { Tabs } from '../widgets/Tabs.js';
import { getHarnessName } from './ModelPicker.js';
import { ModelSettings } from './ModelSettings.js';
import { SettingSelect, SettingToggle } from './SettingControls.js';

const DEFAULT_PLUGINS = makeDefaultThreadListPlugins();

/** The `id` of the General tab of `SettingsView`. */
export const GENERAL_SETTINGS_TAB = 'general';

/** A tab of `SettingsView`. */
export interface SettingsTab {
    id: string;
    label: ReactNode;
    content: ReactNode;
}

/** Props for `SettingsView`. */
export interface SettingsViewProps extends PartStyle {
    vm: ArcViewModel;
    /** Add their settings after the built-in ones (default: `makeDefaultThreadListPlugins()`). */
    threadListPlugins?: readonly ThreadListPlugin[];
    /** Builds the General tab from the built-in settings (default: just those), e.g. to add or omit
     *  some. */
    renderSettings?: (defaultItems: ReactNode) => ReactNode;
    /** Builds the tabs from the built-in ones (default: just those): General, then one per harness
     *  with its `ModelSettings`. */
    renderTabs?: (defaultTabs: SettingsTab[]) => SettingsTab[];
}

/** Settings that `AgentChat` shows as an unlisted conversation, in tabs. The General tab has
 *  Generate titles, Group by working folder, Followup behavior and the settings of
 *  `threadListPlugins`, plus whatever `renderSettings` adds; each harness has a tab of its own. */
export const SettingsView = reactive(function SettingsView(p: SettingsViewProps) {
    const vm = p.vm;
    const { icons } = useChatConfig();
    const panelIdPrefix = useId();
    const [selectedId, setSelectedId] = useState(GENERAL_SETTINGS_TAB);
    const defaultItems = (
        <>
            <SettingToggle label={t('Generate titles')} checked={vm.autoTitleEnabled}
                onChange={checked => vm.setAutoTitle(checked)} />
            <SettingToggle label={t('Group by working folder')} checked={vm.groupByFolder}
                onChange={checked => vm.setGroupByFolder(checked)} />
            <SettingSelect<FollowupMode> label={t('Followup behavior')} value={vm.followupMode}
                info={t('What happens to a message sent while the agent is working.')}
                options={[
                    { value: 'queue', label: t('Queue message (send when agent stops)') },
                    { value: 'soon', label: t('Send soon (let thinking finish)') },
                    { value: 'now', label: t('Send immediately (interrupt tool calls)') },
                ]}
                onChange={mode => vm.setFollowupMode(mode)} />
            {(p.threadListPlugins ?? DEFAULT_PLUGINS).map(plugin => plugin.renderSettings?.(vm))}
        </>
    );
    const defaultTabs: SettingsTab[] = [
        {
            id: GENERAL_SETTINGS_TAB,
            label: t('General'),
            content: p.renderSettings ? p.renderSettings(defaultItems) : defaultItems,
        },
        ...vm.models.harnesses.map(harness => ({
            id: harness.id,
            label: getHarnessName(harness),
            content: <ModelSettings catalog={vm.models} harnessId={harness.id} />,
        })),
    ];
    const tabs = p.renderTabs ? p.renderTabs(defaultTabs) : defaultTabs;
    const selected = tabs.some(tab => tab.id === selectedId) ? selectedId : (tabs[0]?.id ?? GENERAL_SETTINGS_TAB);

    return (
        <section {...makePartProps(p, 'arc-settings')} aria-label={t('Settings')}>
            <div className="arc-settings-head">
                <h2 className="arc-settings-title">{t('Settings')}</h2>
                {vm.canGoBack && (
                    <button type="button" className="arc-icon-btn" title={t('Close settings')}
                        aria-label={t('Close settings')} onClick={() => void vm.goBack()}>
                        {icons.close}
                    </button>
                )}
            </div>
            {tabs.length > 1 && (
                <Tabs tabs={tabs} selectedId={selected} onSelect={setSelectedId} ariaLabel={t('Settings')}
                    getPanelId={getPanelId} />
            )}
            {/* Hidden panels stay mounted, keeping their state, e.g. a text field being edited */}
            {tabs.map(tab => (
                <div key={tab.id} id={getPanelId(tab.id)} role={tabs.length > 1 ? 'tabpanel' : undefined}
                    className="arc-settings-panel" hidden={tab.id !== selected}>
                    {tab.content}
                </div>
            ))}
        </section>
    );

    function getPanelId(tabId: string) {
        return `${panelIdPrefix}-${tabId}`;
    }
});

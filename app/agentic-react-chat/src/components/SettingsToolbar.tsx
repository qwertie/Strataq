import { c, m } from '@loyc/hydral/react';
import React, { type ReactNode } from 'react';

import { Slot, useChatConfig } from '../config.js';
import type { ArcViewModel } from '../core/ArcViewModel.js';
import { reactive } from '../reactivity.js';
import { makePartProps } from '../styles.js';
import { t } from '../translation.js';

/** Props for `SettingsToolbar`. */
export interface SettingsToolbarProps {
    vm: ArcViewModel;
    /** Opens the settings; without it, the toolbar has no Settings button. */
    onOpenSettings?(): void;
    /** Whether the settings are open, which shows the Settings button pressed. */
    isSettingsOpen?: boolean;
    /** Builds the toolbar from its built-in items (the Settings and Back buttons). */
    renderItems?(defaultItems: ReactNode): ReactNode;
    className?: string;
    style?: React.CSSProperties;
}

/** The toolbar at the bottom of `LeftSidebar`: a Settings button and a Back button that returns
 *  to the conversation the user was in before. */
export const SettingsToolbar = reactive(function SettingsToolbar(p: SettingsToolbarProps) {
    const vm = p.vm;
    const { icons } = useChatConfig();
    const items = (
        <>
            {p.onOpenSettings && (
                <m.Button
                    className="arc-icon-btn"
                    title={t('Settings')}
                    aria-label={t('Settings')}
                    aria-pressed={!!p.isSettingsOpen}
                    onClick={p.onOpenSettings}
                >
                    {icons.settings}
                </m.Button>
            )}
            <m.Button
                className="arc-icon-btn arc-back-btn"
                title={t('Back')}
                aria-label={t('Back')}
                disabled={!vm.canGoBack}
                onClick={() => void vm.goBack()}
            >
                {icons.back}
            </m.Button>
        </>
    );
    return (
        <c.Div {...makePartProps(p, 'arc-settings-toolbar')}>
            {p.renderItems ? p.renderItems(items) : items}
            <Slot name="settingsToolbar.items" context={{ vm }} />
        </c.Div>
    );
});

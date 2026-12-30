import { useEffect, useRef } from 'react';
import { GENERAL_SETTINGS_TAB, SettingTextField, SettingToggle, type SettingsTab } from 'agentic-react-chat';

import {
    API_HARNESSES, CLI_HARNESSES, type ApiHarnessId, type ApiSettings, type DemoSettings,
} from '../shared/api.js';

/** The demo's settings being edited, which take effect when the user leaves Settings, so
 *  that the server doesn't try to use half-typed ones. */
export interface DemoSettingsDraft {
    settings: DemoSettings;
    change(changes: Partial<DemoSettings>): void;
}

/** Makes the settings tabs: General, then a tab for each harness that the demo can offer, on or
 *  off, holding the demo's settings of the harness and its built-in tab, then other built-in tabs. */
export function makeDemoSettingsTabs(defaultTabs: SettingsTab[], draft: DemoSettingsDraft): SettingsTab[] {
    const { settings } = draft;
    return [
        ...defaultTabs.filter(tab => tab.id === GENERAL_SETTINGS_TAB),
        ...[...CLI_HARNESSES, ...API_HARNESSES].map(harness => ({
            id: harness.id,
            label: harness.name,
            content: (
                <>
                    <SettingToggle label="Enabled" checked={settings.harnesses.includes(harness.id)}
                        description="Takes effect when you leave Settings."
                        onChange={on => draft.change({ harnesses: listEnabled(harness.id, on) })} />
                    {isApiHarness(harness.id) && renderApiSettings(harness.id)}
                    {defaultTabs.find(tab => tab.id === harness.id)?.content}
                </>
            ),
        })),
        ...defaultTabs.filter(tab => tab.id !== GENERAL_SETTINGS_TAB && !isHarness(tab.id)),
    ];

    function renderApiSettings(id: ApiHarnessId) {
        const api = settings[id];
        const change = (changes: Partial<ApiSettings>) => draft.change({ [id]: { ...api, ...changes } });
        return (
            <>
                <SettingTextField label="Base URL" type="url" value={api.baseUrl}
                    placeholder={id === 'openai' ? 'http://127.0.0.1:8080/v1' : 'https://api.anthropic.com'}
                    onCommit={baseUrl => change({ baseUrl })} />
                <SettingTextField label="API key" type="password" value={api.apiKey}
                    onCommit={apiKey => change({ apiKey })} />
                <SettingTextField label="Model" value={api.model}
                    hint={!api.model && 'Required: the model to use until you pick another'}
                    onCommit={model => change({ model })} />
                <SettingToggle label="Let the agent start subagents" info="Offers it the spawn_agent tool."
                    checked={api.subagents} onChange={subagents => change({ subagents })} />
            </>
        );
    }

    function listEnabled(id: string, on: boolean): string[] {
        return [...CLI_HARNESSES, ...API_HARNESSES].map(harness => harness.id)
            .filter(item => (item === id ? on : settings.harnesses.includes(item)));
    }
}

/** Notes for the General tab, which also calls `onExit` when the user leaves Settings or the page. */
export function DemoSettingsNotes(p: { settings: DemoSettings; onExit(): void }) {
    const onExit = useRef(p.onExit);
    onExit.current = p.onExit;
    useEffect(() => {
        const exit = () => {
            // Text fields commit on blur, including when the page closes with a field focused.
            if (document.activeElement instanceof HTMLElement) {
                document.activeElement.blur();
            }
            onExit.current();
        };
        addEventListener('pagehide', exit);
        return () => {
            removeEventListener('pagehide', exit);
            exit();
        };
    }, []);

    return p.settings.harnesses.length ? null : (
        <p className="demo-settings-note" role="status">
            The chat needs at least one agent. With none enabled, it offers Claude Code and Codex.
        </p>
    );
}

function isApiHarness(id: string): id is ApiHarnessId {
    return API_HARNESSES.some(harness => harness.id === id);
}

function isHarness(id: string): boolean {
    return [...CLI_HARNESSES, ...API_HARNESSES].some(harness => harness.id === id);
}

// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { useRef, useState } from 'react';
import { afterEach, expect, it, vi } from 'vitest';

import { DEFAULT_SETTINGS, type DemoSettings } from '../shared/api.js';
import { DemoSettingsNotes, makeDemoSettingsTabs } from './DemoSettingsTabs.js';

afterEach(cleanup);

it('Regression_2026_12_1: saves text still focused when the page closes', () => {
    const onExit = vi.fn();
    render(<SettingsTab tabId="openai" onExit={onExit} />);
    const model = screen.getByLabelText('Model');
    model.focus();
    fireEvent.change(model, { target: { value: 'local-model' } });

    act(() => window.dispatchEvent(new Event('pagehide')));

    expect(onExit).toHaveBeenCalledWith(expect.objectContaining({
        openai: expect.objectContaining({ model: 'local-model' }),
    }));
});

it('enables a harness alongside the others', () => {
    const onExit = vi.fn();
    render(<SettingsTab tabId="anthropic" onExit={onExit} />);

    fireEvent.click(screen.getByRole('switch', { name: 'Enabled' }));
    act(() => window.dispatchEvent(new Event('pagehide')));

    expect(onExit).toHaveBeenCalledWith(expect.objectContaining({ harnesses: ['claude-code', 'codex', 'anthropic'] }));
});

/** Shows one demo tab with the General tab's notes, editing settings the way `DemoApp` does. */
function SettingsTab(p: { tabId: string; onExit(settings: DemoSettings): void }) {
    const [settings, setSettings] = useState(DEFAULT_SETTINGS);
    const latest = useRef(settings);
    const tabs = makeDemoSettingsTabs([], {
        settings,
        change: changes => {
            latest.current = { ...latest.current, ...changes };
            setSettings(latest.current);
        },
    });
    return (
        <>
            <DemoSettingsNotes settings={settings} onExit={() => p.onExit(latest.current)} />
            {tabs.find(tab => tab.id === p.tabId)?.content}
        </>
    );
}

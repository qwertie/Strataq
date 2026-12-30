import { installTheme } from '@loyc/hydral/react';
import { renderForTest, type TestTerminal } from '@loyc/hydral-tui';
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';

import { makeChatStyleSheet } from '../../chat-sheet.js';
import { AgentChat } from '../../components/AgentChat.js';
import { ChatConfig, textIcons } from '../../config.js';
import { ArcViewModel } from '../../core/ArcViewModel.js';
import { makeMemoryStore } from '../../store/memory-store.js';
import { makeMemorySettingsStorage } from '../../store/settings-store.js';
import { darkTheme } from '../../theme.js';

// AgentChat on @loyc/hydral-tui's head, drawn in an in-memory terminal

describe('AgentChat on the terminal head', () => {
    let removeTheme: () => void;
    let terminal: TestTerminal | undefined;
    beforeAll(() => {
        removeTheme = installTheme(makeChatStyleSheet(darkTheme, { isTerminal: true }));
    });
    afterAll(() => removeTheme());
    afterEach(() => {
        terminal?.app.exit();
        terminal = undefined;
        vi.restoreAllMocks();
    });

    it('sends a prompt with the keyboard and shows the reply and the thread list', async () => {
        const errors = vi.spyOn(console, 'error');
        const warnings = vi.spyOn(console, 'warn');
        const vm = await startVm('Intro:\n\n- a **bold** item that is long enough to wrap in a narrow terminal, '
            + 'since it has over sixty letters\n  - nested item');
        terminal = await renderForTest(
            <ChatConfig icons={textIcons} theme={darkTheme}><AgentChat vm={vm} placeholder="Ask me" /></ChatConfig>,
            { columns: 100, rows: 40 });
        expect(terminal.screen()).toContain('➤ Send');
        await clickText('Ask me');
        await terminal.type('Hi agent');
        await terminal.press('Enter');
        await vi.waitFor(async () => {
            await terminal!.settle();
            expect(terminal!.screen()).toContain('nested item');
        });
        const lines = terminal.lines();
        expect(terminal.screen(), 'the preview in the thread list is one line').toContain('Intro: - ');
        // In the thread list and in the transcript
        expect(terminal.screen().split('Hi agent').length).toBeGreaterThan(2);
        // An item's text wraps, and the list nested in it goes below it
        const [first, last, nested] = ['• a bold item that', 'letters', '• nested item'].map(text =>
            lines.findIndex(line => line.includes(text)));
        expect(first).toBeGreaterThan(0);
        expect(last).toBeGreaterThan(first!);
        expect(nested).toBe(last! + 1);
        await clickText('Default ▾');
        expect(terminal.screen()).toContain('Medium');
        await terminal.press('Escape');
        expect(terminal.screen()).not.toContain('Medium');
        await clickText('⚙');
        await vi.waitFor(async () => {
            await terminal!.settle();
            expect(terminal!.screen()).toContain('Generate titles');
        });
        expect([...errors.mock.calls, ...warnings.mock.calls]).toEqual([]);
        await vm.dispose();
    });

    it('selects a thread with a click and opens its menu with a right click', async () => {
        const vm = await startVm('A reply');
        await vm.active!.send('Alpha');
        const alphaId = vm.activeId;
        await vm.newThread();
        await vm.active!.send('Beta');
        terminal = await renderForTest(
            <ChatConfig icons={textIcons} theme={darkTheme}><AgentChat vm={vm} /></ChatConfig>,
            { columns: 100, rows: 40 });
        await clickText('Alpha');
        await vi.waitFor(() => expect(vm.activeId).toBe(alphaId));
        await clickText('Beta', 2);
        expect(terminal.screen()).toContain('Rename');
        await vm.dispose();
    });

    async function clickText(text: string, button = 0) {
        const lines = terminal!.lines();
        const row = lines.findIndex(line => line.includes(text));
        await terminal!.click(lines[row]!.indexOf(text), row, button);
    }
});

async function startVm(reply: string): Promise<ArcViewModel> {
    const vm = new ArcViewModel({
        provider: {
            id: 'mock',
            getCapabilities: () => ({ supportsVision: false, maxContext: 8192, modelName: 'mock-model' }),
            async *streamChat() {
                yield { kind: 'content' as const, text: reply };
                yield { kind: 'done' as const, finish: 'stop' as const, metrics: {} };
            },
        },
        settingsStorage: makeMemorySettingsStorage(),
        store: makeMemoryStore(),
        autoTitle: false,
    });
    await vm.init();
    return vm;
}

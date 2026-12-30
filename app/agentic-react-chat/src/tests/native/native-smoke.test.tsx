import '@testing-library/jest-dom/vitest';
import { installTheme } from '@loyc/hydral-native';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';

import { makeChatStyleSheet } from '../../chat-sheet.js';
import { AgentChat } from '../../components/AgentChat.js';
import { ArcViewModel } from '../../core/ArcViewModel.js';
import { makeMemoryStore } from '../../store/memory-store.js';
import { makeMemorySettingsStorage } from '../../store/settings-store.js';
import { lightTheme } from '../../theme.js';
import type { InferenceEvent, InferenceProvider } from '../../types.js';

// AgentChat on @loyc/hydral-native's head, which react-native-web renders in jsdom (see
// vitest.config.ts and setup.ts here), styled by makeChatStyleSheet. react-native-web renders
// Views as <div>s with inline styles, and logs an error for text outside a <Text>, which React
// Native would throw.

describe('T1 AgentChat on the React Native head', () => {
    let removeTheme: () => void;
    beforeAll(() => {
        removeTheme = installTheme(makeChatStyleSheet());
    });
    afterAll(() => removeTheme());
    afterEach(() => {
        cleanup();
        vi.restoreAllMocks();
    });

    it('shows a conversation laid out by the chat style sheet, with a margin note under its paragraph', async () => {
        const errors = vi.spyOn(console, 'error');
        const vm = await startVm('First paragraph.\n\nSecond paragraph.\n\nThird paragraph.');
        await act(() => vm.active!.send('Hello there'));
        vm.active!.addMarginNote(vm.active!.turns.at(-1)!.id, 'b1', 'Remember this');
        render(<AgentChat vm={vm} />);

        expect(screen.getByRole('complementary', { name: 'Conversations' })).toHaveTextContent('Hello there');
        expect(screen.getByRole('textbox', { name: /message/i })).toBeTruthy();
        const second = await screen.findByText('Second paragraph.');
        const note = screen.getByRole('textbox', { name: 'Margin note' });
        expect(note).toHaveProperty('value', 'Remember this');
        // Under its paragraph, not beside it, and at the right
        expect(screen.getByText('First paragraph.').compareDocumentPosition(second)
            & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
        expect(second.compareDocumentPosition(note) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
        const notesRow = findStyledAncestor(note, style => style.justifyContent === 'flex-end');
        expect(notesRow?.parentElement).toContainElement(second);
        expect(notesRow?.parentElement).not.toContainElement(screen.getByText('First paragraph.'));
        expect(notesRow?.parentElement).not.toContainElement(screen.getByText('Third paragraph.'));
        // The sheet's colors and layout reach the components
        // The user's message, after the thread's title in the sidebar
        const bubble = findStyledAncestor(screen.getAllByText('Hello there').at(-1)!,
            style => style.backgroundColor !== '');
        expect(bubble?.style.backgroundColor).toBe(toRgb(lightTheme.userBubbleBg!));
        expect(findStyledAncestor(note, style => style.borderLeftWidth === '3px')?.style.borderLeftColor)
            .toBe(toRgb(lightTheme.accent!));
        const sidebar = screen.getByRole('complementary', { name: 'Conversations' });
        expect([sidebar.style.backgroundColor, sidebar.style.borderRightWidth])
            .toEqual([toRgb(lightTheme.surface!), '1px']);
        expect(sidebar.parentElement?.parentElement?.style.flexDirection).toBe('row');
        expect(errors.mock.calls.filter(call => /text node|text strings/i.test(String(call[0])))).toEqual([]);
    });

    it('sends a prompt to the provider and shows the reply', async () => {
        const vm = await startVm('Hello from the provider!');
        render(<AgentChat vm={vm} />);
        fireEvent.change(screen.getByRole('textbox', { name: /message/i }), { target: { value: 'Hi agent' } });
        fireEvent.click(screen.getByRole('button', { name: 'Send' }));

        expect(await screen.findByText('Hello from the provider!')).toBeTruthy();
        expect(screen.getAllByText('Hi agent').length).toBeGreaterThan(0);
    });

    it('Regression_2026_12_PartialNativeTheme keeps default colors when overriding one color', async () => {
        removeTheme();
        removeTheme = installTheme(makeChatStyleSheet({ accent: '#123456' }));
        const vm = await startVm('Reply');
        render(<AgentChat vm={vm} />);
        expect(screen.getByRole('complementary', { name: 'Conversations' }).style.backgroundColor)
            .toBe(toRgb(lightTheme.surface!));
    });
});

async function startVm(reply: string): Promise<ArcViewModel> {
    const provider: InferenceProvider = {
        id: 'mock',
        getCapabilities: () => ({
            supportsVision: false, maxContext: 8192, maxConcurrency: 1, modelName: 'mock-model',
        }),
        async *streamChat(): AsyncIterable<InferenceEvent> {
            yield { kind: 'content', text: reply };
            yield { kind: 'done', finish: 'stop', metrics: {} };
        },
    };
    const vm = new ArcViewModel({ settingsStorage: makeMemorySettingsStorage(), store: makeMemoryStore(), provider,
        autoTitle: false });
    await vm.init();
    return vm;
}

/** Finds `element` or its nearest ancestor whose inline style passes `test`. */
function findStyledAncestor(element: HTMLElement, test: (style: CSSStyleDeclaration) => boolean) {
    let current: HTMLElement | null = element;
    while (current && !test(current.style)) {
        current = current.parentElement;
    }
    return current ?? undefined;
}

/** Converts a hex color to the `rgb()` form of jsdom's computed inline styles. */
function toRgb(hex: string): string {
    const [r, g, b] = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
    return `rgb(${r}, ${g}, ${b})`;
}

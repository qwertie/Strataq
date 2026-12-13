import '@testing-library/jest-dom/vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { AgentChat } from '../components/AgentChat.js';
import { ChatController } from '../core/ChatController.js';
import { makeHtmlPreviewPlugin } from '../plugins/html-preview-plugin.js';
import { makeQuestionPlugin } from '../plugins/question-plugin.js';
import { makeRemoteWorkspacePlugin } from '../plugins/remote-workspace.js';
import { makeMemoryStore } from '../store/memory-store.js';
import type { InferenceEvent, InferenceProvider } from '../types.js';

afterEach(() => {
    cleanup();
    localStorage.clear();
});

function makeMockProvider(replyText = 'See `src/app.ts` and `Widget`.'): InferenceProvider {
    return {
        id: 'mock',
        getCapabilities: () => ({
            supportsVision: true,
            maxContext: 8192,
            maxConcurrency: 2,
            modelName: 'mock-model',
        }),
        async *streamChat(): AsyncIterable<InferenceEvent> {
            yield { kind: 'content', text: replyText };
            yield {
                kind: 'done',
                finish: 'stop',
                metrics: { promptTokens: 420, outputTokens: 25, tokensPerSecond: 44.5 },
            };
        },
    };
}

describe('AgentChat end-to-end UI', () => {
    it('sends a prompt, shows metrics, rewinds a user turn, and toggles sidebar in place', async () => {
        const store = makeMemoryStore();
        const controller = new ChatController({
            provider: makeMockProvider('Hello from mock!'),
            store,
            autoTitle: false,
            plugins: [makeQuestionPlugin(), makeHtmlPreviewPlugin()],
        });

        const { container } = render(<AgentChat controller={controller} />);
        const textarea = screen.getByRole('textbox', { name: /message/i });
        fireEvent.change(textarea, { target: { value: 'Hi agent' } });
        fireEvent.keyDown(textarea, { key: 'Enter' });

        await waitFor(() => {
            expect(screen.getByText('Hello from mock!', { selector: '.arc-md-p' })).toBeInTheDocument();
        });
        expect(screen.getByText(/44\.5 tok\/s/)).toBeInTheDocument();

        // Sidebar toggle button stays anchored at .arc-sidebar-toggle-anchor
        const toggleBtn = container.querySelector('.arc-sidebar-toggle-anchor button') as HTMLButtonElement;
        expect(toggleBtn).toBeTruthy();
        fireEvent.click(toggleBtn);
        expect(container.querySelector('.arc-thread-list')).toBeNull();
        expect(container.querySelector('.arc-sidebar-toggle-anchor button')).toBeTruthy();

        // Rewind user message puts text back in composer and removes turn
        const rewindBtn = screen.getByTitle(/rewind/i);
        fireEvent.click(rewindBtn);
        await waitFor(() => {
            expect(screen.queryByText('Hello from mock!', { selector: '.arc-md-p' })).not.toBeInTheDocument();
        });
        expect((screen.getByRole('textbox', { name: /message/i }) as HTMLTextAreaElement).value).toBe('Hi agent');
    });

    it('shows Archive first in thread right-click menu and moves settled threads to bottom', async () => {
        const store = makeMemoryStore();
        const controller = new ChatController({
            provider: makeMockProvider('ok'),
            store,
            autoTitle: false,
        });
        await controller.init();
        await controller.send('First thread');
        await controller.newThread();
        await controller.send('Second thread');

        const { container } = render(<AgentChat controller={controller} />);
        await waitFor(() => {
            expect(container.querySelectorAll('.arc-thread-item').length).toBeGreaterThanOrEqual(2);
        });
        const items = container.querySelectorAll('.arc-thread-item');
        fireEvent.contextMenu(items[0]);

        const menuButtons = Array.from(document.querySelectorAll('.arc-context-menu-item')).map(b => b.textContent);
        expect(menuButtons[0]).toMatch(/Archive/i);
        expect(menuButtons[1]).toMatch(/Rename/i);
        expect(menuButtons[2]).toMatch(/Settle/i);
        expect(menuButtons[3]).toMatch(/Delete/i);

        fireEvent.click(screen.getByText(/^Settle$/i));
        await waitFor(() => {
            expect(screen.getByText(/^Settled$/i)).toBeInTheDocument();
        });
    });

    it('opens FileEditorTab on path click and splits SearchTab on result click with host context actions', async () => {
        const openInCode = vi.fn();
        const remotePlugin = makeRemoteWorkspacePlugin({
            transport: {
                readFiles: async paths => Object.fromEntries(paths.map(p => [p, { content: 'line1\nexport class Widget {}\n' }])),
                writeFiles: async files => Object.fromEntries(files.map(f => [f.path, { ok: true }])),
                listFiles: async () => [{ path: 'src/app.ts', size: 28 }],
                runScript: async () => ({ ok: true, text: 'ok' }),
                searchWorkspace: async () => [{ path: 'src/app.ts', line: 2, preview: 'export class Widget {}' }],
            },
            fileContextActions: [{ id: 'vscode', label: 'Open in VS Code', run: openInCode }],
        });

        const controller = new ChatController({
            provider: makeMockProvider('Check `src/app.ts` and `Widget`.'),
            store: makeMemoryStore(),
            autoTitle: false,
            plugins: [remotePlugin, makeQuestionPlugin(), makeHtmlPreviewPlugin()],
        });

        render(<AgentChat controller={controller} />);
        const textarea = screen.getByRole('textbox', { name: /message/i });
        fireEvent.change(textarea, { target: { value: 'find widget' } });
        fireEvent.keyDown(textarea, { key: 'Enter' });

        // Click symbol `Widget` -> opens SearchTab, then click search hit -> splits into FileEditorTab
        const symbolBtn = await screen.findByText('Widget');
        fireEvent.click(symbolBtn);

        const hit = await screen.findByText(/export class Widget/);
        fireEvent.click(hit);

        await waitFor(() => {
            expect(screen.getByDisplayValue(/export class Widget/)).toBeInTheDocument();
        });

        // Right-click file editor header -> custom desktop action runs
        const headerPath = screen.getByText('src/app.ts', { selector: '.arc-file-editor-head *' });
        fireEvent.contextMenu(headerPath);
        fireEvent.click(screen.getByText('Open in VS Code'));
        expect(openInCode).toHaveBeenCalledWith('src/app.ts', undefined);
    });

    it('Regression_2026_12_6 adds and resizes a note beside its own paragraph', async () => {
        const controller = new ChatController({ provider: makeMockProvider('First paragraph.\n\nSecond paragraph.'),
            store: makeMemoryStore() });
        await controller.send('test');
        render(<AgentChat controller={controller} />);
        const first = screen.getByText('First paragraph.', { selector: '.arc-md-p' }).closest<HTMLElement>('.arc-block')!;
        const second = screen.getByText('Second paragraph.', { selector: '.arc-md-p' }).closest<HTMLElement>('.arc-block')!;
        fireEvent.click(within(second).getByRole('button', { name: 'Add note' }));
        const note = await screen.findByRole('textbox', { name: 'Margin note' });
        expect(second).toContainElement(note);
        expect(first).not.toContainElement(note);
        const divider = screen.getByRole('separator', { name: 'Resize margin note' });
        fireEvent.keyDown(divider, { key: 'ArrowLeft' });
        expect(divider.parentElement).toHaveStyle({ width: '216px' });
        expect(divider).toHaveAttribute('aria-valuetext', '216 pixels');
    });

    it('Regression_2026_12_4 places the folder picker after archived folder choices', async () => {
        const pickFolder = vi.fn(async () => '/picked');
        const controller = new ChatController({
            provider: makeMockProvider(), store: makeMemoryStore(),
            plugins: [makeRemoteWorkspacePlugin({ baseUrl: '/workspace', pickFolder })],
        });
        controller.setWorkingFolder('/archived');
        const archived = await controller.newThread();
        await controller.archiveThread(archived.id, true);
        controller.setWorkingFolder('/current');
        render(<AgentChat controller={controller} />);
        fireEvent.click(screen.getByRole('button', { name: 'Show working folders' }));
        await screen.findByRole('option', { name: '/archived' });
        const choices = screen.getAllByRole('option').filter(el => el.closest('[role=listbox]'));
        expect(choices.at(-1)).toHaveTextContent('Browse folder...');
        fireEvent.click(choices.at(-1)!);
        await waitFor(() => expect(screen.getByRole('combobox', { name: 'Working folder' })).toHaveValue('/picked'));
    });

    it('Regression_2026_12_5 displays interleaved Markdown and calls in stream order after reload', async () => {
        const store = makeMemoryStore();
        let round = 0;
        const provider: InferenceProvider = {
            id: 'interleaved',
            async *streamChat() {
                if (round++ === 0) {
                    yield { kind: 'content', text: 'Before' };
                    yield { kind: 'tool_call', id: 'call', name: 'example', arguments: {} };
                    yield { kind: 'content', text: 'After' };
                }
            },
        };
        const options = { provider, store, autoTitle: false };
        const writer = new ChatController(options);
        await writer.send('test');
        const reader = new ChatController(options);
        await reader.init();
        const { container } = render(<AgentChat controller={reader} />);
        expect(container.querySelector('.arc-turn-assistant')?.textContent).toMatch(/Before.*example.*After/s);
        for (const paragraph of ['Before', 'After']) {
            const block = screen.getByText(paragraph, { selector: '.arc-md-p' }).closest('.arc-block');
            expect(block?.querySelector('.arc-gutter-controls button')).toHaveAccessibleName('Block style');
        }
    });

    it('supports pluggable renderPanelTabs', async () => {
        const controller = new ChatController({
            provider: makeMockProvider('ok'),
            store: makeMemoryStore(),
            autoTitle: false,
        });
        controller.openPanelTab({ id: 't1', kind: 'html', title: 'CustomReport.html', path: '/r.html' });

        render(
            <AgentChat
                controller={controller}
                renderPanelTabs={({ tabs }) => (
                    <div data-testid="custom-tabs">{tabs.map(t => t.title).join(',')}</div>
                )}
            />,
        );
        expect(screen.getByTestId('custom-tabs')).toHaveTextContent('CustomReport.html');
    });

    it('shows a yellow-tinted New conversation draft at the top and preserves it across thread & tab switches', async () => {
        const store = makeMemoryStore();
        const controller = new ChatController({
            provider: makeMockProvider('Saved reply'),
            store,
            autoTitle: false,
            draftStorageKey: 'test.arc.drafts',
        });
        await controller.init();
        await controller.send('Existing thread');

        const { container, unmount } = render(<AgentChat controller={controller} />);
        // Click "+" to start a new conversation and type a draft
        fireEvent.click(screen.getByRole('button', { name: /new chat/i }));
        const textarea = screen.getByRole('textbox', { name: /message/i }) as HTMLTextAreaElement;
        fireEvent.change(textarea, { target: { value: 'Unsent prompt I do not want to lose' } });

        // Yellow-tinted draft item appears as the very first item in ThreadList
        const items = container.querySelectorAll('.arc-thread-item');
        expect(items[0]).toHaveClass('arc-thread-draft');
        expect(items[0].textContent).toContain('New conversation');
        expect(items[0].textContent).toContain('Unsent prompt I do not want to lose');

        // Switch to existing thread: composer clears for that thread, draft row stays at top
        fireEvent.click(items[1]);
        await waitFor(() => {
            expect((screen.getByRole('textbox', { name: /message/i }) as HTMLTextAreaElement).value).toBe('');
        });
        expect(container.querySelector('.arc-thread-item.arc-thread-draft')).toBeTruthy();

        // Click New conversation draft row: restores unsent prompt
        fireEvent.click(container.querySelector('.arc-thread-item.arc-thread-draft')!);
        expect((screen.getByRole('textbox', { name: /message/i }) as HTMLTextAreaElement).value)
            .toBe('Unsent prompt I do not want to lose');

        // Simulate tab switch (unmount + new controller mounting against same store & localStorage)
        unmount();
        const controller2 = new ChatController({
            provider: makeMockProvider('Saved reply'),
            store,
            autoTitle: false,
            draftStorageKey: 'test.arc.drafts',
        });
        await controller2.init();
        expect(controller2.hasNewConversationDraft).toBe(true);
        expect(controller2.composerDraft).toBe('Unsent prompt I do not want to lose');
    });
});

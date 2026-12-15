import '@testing-library/jest-dom/vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { AgentChat } from '../components/AgentChat.js';
import { ChatController } from '../core/ChatController.js';
import { makeApiHarness } from '../harnesses/api-harness.js';
import { makeHtmlPreviewPlugin } from '../plugins/html-preview-plugin.js';
import { makeQuestionPlugin } from '../plugins/question-plugin.js';
import { makeRemoteWorkspacePlugin } from '../plugins/remote-workspace.js';
import { makeMemoryStore } from '../store/memory-store.js';
import type { AgentHarness, InferenceEvent, InferenceProvider } from '../types.js';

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
        expect(textarea.closest('.arc-message-list')).toBeTruthy();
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

    it('retries a failed response from its error box', async () => {
        let failNext = true;
        const provider = makeMockProvider('Recovered');
        const controller = new ChatController({
            provider: {
                ...provider,
                streamChat(request) {
                    if (failNext) {
                        failNext = false;
                        throw new Error('No model is loaded');
                    }
                    return provider.streamChat(request);
                },
            },
            store: makeMemoryStore(),
            autoTitle: false,
        });
        render(<AgentChat controller={controller} />);
        await controller.send('Hi');

        const alert = await screen.findByRole('alert');
        expect(alert).toHaveTextContent('No model is loaded');
        fireEvent.click(within(alert).getByRole('button', { name: 'Retry' }));
        await waitFor(() => {
            expect(screen.getByText('Recovered', { selector: '.arc-md-p' })).toBeInTheDocument();
        });
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    });

    it('shows Settle first in thread right-click menu and moves settled threads to bottom', async () => {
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
        expect(menuButtons[0]).toMatch(/Settle/i);
        expect(menuButtons[1]).toMatch(/Rename/i);
        expect(menuButtons[2]).toMatch(/Archive/i);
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
        expect(within(second).queryByRole('button', { name: 'Add note' })).toBeNull();
        fireEvent.mouseEnter(second);
        fireEvent.click(within(second).getByRole('button', { name: 'Add note' }));
        const note = await screen.findByRole('textbox', { name: 'Margin note' });
        expect(second.querySelector('.arc-block-body > .arc-note-float')).toContainElement(note);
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
            const block = screen.getByText(paragraph, { selector: '.arc-md-p' }).closest('.arc-block')!;
            fireEvent.mouseEnter(block);
            expect(block.querySelector('.arc-gutter-controls .arc-gutter-style')).toHaveAccessibleName('Block style');
        }
    });

    it('wraps finished work in a "Worked for" group, collapsed unless a member was expanded', async () => {
        const controller = new ChatController({
            provider: makeWorkerProvider(), store: makeMemoryStore(), autoTitle: false,
        });
        await controller.send('test');
        const { container } = render(<AgentChat controller={controller} />);
        expect(container.querySelector('.arc-work-group .arc-collapsed-line')).toHaveTextContent(/^Worked for \d+s$/);
        expect(screen.queryByText('Checking more.')).toBeNull();
        expect(screen.getByText('Here is the answer.')).toBeInTheDocument();

        await controller.setBlockAnnotation(controller.turns[1].id, 'tool:c1', { collapsed: false });
        expect(await screen.findByText('Checking more.')).toBeInTheDocument();

        fireEvent.click(container.querySelector('.arc-work-group .arc-block-header')!);
        await waitFor(() => expect(screen.queryByText('Checking more.')).toBeNull());
    });

    it('labels work from turns recorded without part timestamps "Worked for awhile"', async () => {
        const controller = new ChatController({
            provider: makeWorkerProvider(), store: makeMemoryStore(), autoTitle: false,
        });
        await controller.send('test');
        for (const part of controller.turns[1].parts!) {
            delete part.at;
        }
        const { container } = render(<AgentChat controller={controller} />);
        expect(container.querySelector('.arc-work-group .arc-collapsed-line')).toHaveTextContent(/^Worked for awhile$/);
    });

    it('offers a model picker and marks model handoffs in the conversation', async () => {
        const provider: InferenceProvider = {
            ...makeMockProvider(),
            listModels: async () => [
                { id: 'opus', name: 'Opus', isDefault: true },
                { id: 'haiku', name: 'Haiku', efforts: ['low'] },
            ],
        };
        const controller = new ChatController({ provider, store: makeMemoryStore(), autoTitle: false });
        await controller.init();
        await controller.send('one');
        const { container } = render(<AgentChat controller={controller} />);
        expect(container.querySelector('.arc-handoff')).toBeNull();

        selectOption(screen.getByRole('combobox', { name: 'Model' }), 'Haiku');
        expect(controller.model).toBe('haiku');
        const effortOptions = screen.getByRole('combobox', { name: 'Effort' }).querySelectorAll('option');
        expect([...effortOptions].map(option => option.textContent)).toEqual(['Default', 'Low']);

        await controller.send('two');
        const handoff = 'Model handoff: Opus → Haiku';
        await waitFor(() => expect(container.querySelector('.arc-handoff')).toHaveTextContent(handoff));
    });

    it('groups models by harness and marks reasoning the new harness can\'t see', async () => {
        const thinker: InferenceProvider = {
            id: 'thinker',
            async *streamChat() {
                yield { kind: 'reasoning', text: 'Hmm' };
                yield { kind: 'content', text: 'Thought about it.' };
                yield { kind: 'done', finish: 'stop', metrics: {} };
            },
        };
        const harnesses = [
            { ...makeApiHarness(thinker), name: 'Thinker' },
            { ...makeApiHarness(makeMockProvider()), name: 'Mock' },
        ];
        const controller = new ChatController({ harnesses, store: makeMemoryStore(), autoTitle: false });
        await controller.init();
        await controller.send('one');
        const { container } = render(<AgentChat controller={controller} />);
        const picker = screen.getByRole('combobox', { name: 'Model' });
        expect([...picker.querySelectorAll('optgroup')].map(group => group.label)).toEqual(['Thinker', 'Mock']);
        expect(container.querySelector('.arc-unseen')).toBeNull();

        selectOption(picker, 'Mock');
        expect(controller.harness.id).toBe('mock');
        expect(container.querySelector('.arc-unseen')).toHaveAttribute('title', "This isn't visible to the agent");
        await controller.send('two');
        await waitFor(() => expect(container.querySelector('.arc-handoff')).toHaveTextContent('Thinker → Mock'));
    });

    it('shows a subagent under its tool call and confirms before Stop stops it too', async () => {
        const stopped: string[] = [];
        const harness: AgentHarness = {
            id: 'fake',
            openSession: () => ({
                async *run({ context }) {
                    yield { kind: 'tool_start', id: 't1', name: 'spawn_agent', arguments: {} };
                    yield { kind: 'agent_start', agentId: 't1', parentToolCallId: 't1', name: 'helper' };
                    yield { kind: 'content', text: 'Subagent at work', agentId: 't1' };
                    await new Promise(resolve => context.signal.addEventListener('abort', resolve, { once: true }));
                },
                stopAgent: agentId => stopped.push(agentId),
            }),
        };
        const controller = new ChatController({ harnesses: [harness], store: makeMemoryStore(), autoTitle: false });
        const run = controller.send('go');
        const { container } = render(<AgentChat controller={controller} />);
        await waitFor(() => expect(container.querySelector('.arc-subagent')).toHaveTextContent('Subagent at work'));
        const subagent = container.querySelector<HTMLElement>('.arc-subagent')!;
        expect(within(subagent).getByText('helper')).toBeInTheDocument();
        fireEvent.click(within(subagent).getByRole('button', { name: 'Stop' }));
        expect(stopped).toEqual(['t1']);

        const getComposer = () => container.querySelector<HTMLElement>('.arc-composer')!;
        fireEvent.click(within(getComposer()).getByRole('button', { name: 'Stop' }));
        expect(controller.busy).toBe(true);
        expect(getComposer()).toHaveTextContent('Also stop 1 running subagent(s)?');

        // Bug_2026_12_stopConfirmReset: the confirmation doesn't follow the user to another conversation
        const threadId = controller.activeThreadId!;
        act(() => controller.startNewConversation());
        await act(() => controller.selectThread(threadId));
        expect(getComposer()).not.toHaveTextContent('Also stop');
        fireEvent.click(within(getComposer()).getByRole('button', { name: 'Stop' }));
        fireEvent.click(within(getComposer()).getByRole('button', { name: 'Stop all' }));
        await run;
        expect(controller.turns[1].toolCalls?.[0].agent?.status).toBe('stopped');
    });

    it('replaces Generate titles with a Settings button that shows settings in place of the conversation', async () => {
        const controller = new ChatController({
            provider: makeMockProvider(), store: makeMemoryStore(), autoTitle: false,
        });
        await controller.send('One');
        const { container } = render(<AgentChat controller={controller}
            renderSettings={items => <>{items}<span>Custom setting</span></>} />);
        expect(screen.queryByText('Generate titles')).toBeNull();

        fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
        expect(screen.getByRole('region', { name: 'Settings' })).toHaveTextContent('Custom setting');
        expect(container.querySelector('.arc-message-list')).toBeNull();
        expect(container.querySelector('.arc-active')).toBeNull();
        fireEvent.click(screen.getByRole('checkbox', { name: 'Generate titles' }));
        expect(controller.autoTitleEnabled).toBe(true);
        const followupBehavior = screen.getByRole('combobox', { name: 'Followup behavior' });
        expect([...followupBehavior.querySelectorAll('option')].map(option => option.textContent)).toEqual([
            'Queue message (send when agent stops)',
            'Send soon (let thinking finish)',
            'Send immediately (interrupt tool calls)',
        ]);
        expect(followupBehavior).toHaveValue('queue');
        fireEvent.change(followupBehavior, { target: { value: 'soon' } });
        expect(controller.followupMode).toBe('soon');

        fireEvent.click(container.querySelector('.arc-thread-item')!);
        await waitFor(() => expect(container.querySelector('.arc-message-list')).toBeTruthy());
        expect(container.querySelector('.arc-thread-item')).toHaveClass('arc-active');
    });

    it('pins messages sent while busy above the composer, each with Edit, Send soon and Interrupt', async () => {
        let calls = 0;
        const provider: InferenceProvider = {
            id: 'busy',
            async *streamChat({ signal }) {
                calls += 1;
                if (calls === 1) {
                    yield { kind: 'content', text: 'Working' };
                    await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
                    return;
                }
                yield { kind: 'content', text: 'Redirected' };
                yield { kind: 'done', finish: 'stop', metrics: {} };
            },
        };
        const controller = new ChatController({ provider, store: makeMemoryStore(), autoTitle: false });
        const { container } = render(<AgentChat controller={controller} />);
        const textarea = screen.getByRole('textbox', { name: /message/i });
        for (const text of ['first', 'second', 'third']) {
            fireEvent.change(textarea, { target: { value: text } });
            fireEvent.keyDown(textarea, { key: 'Enter' });
            await waitFor(() => expect(controller.busy).toBe(true));
        }
        expect(screen.getByRole('button', { name: 'Stop' })).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Send' })).toBeInTheDocument();

        const queued = [...container.querySelectorAll<HTMLElement>('.arc-followup')];
        expect(queued.map(item => item.querySelector('.arc-user-bubble')?.textContent)).toEqual(['second', 'third']);
        expect(queued[0].closest('.arc-composer-dock')).toContainElement(textarea);

        const soon = within(queued[0]).getByRole('button', { name: 'Send soon' });
        const check = soon.querySelector('.arc-followup-check')!;
        expect(check).toHaveTextContent('');
        fireEvent.click(soon);
        expect(soon).toHaveAttribute('aria-pressed', 'true');
        expect(soon.querySelector('.arc-followup-check')).toHaveTextContent('✓');
        fireEvent.click(soon);
        expect(soon).toHaveAttribute('aria-pressed', 'false');

        fireEvent.click(within(queued[1]).getByRole('button', { name: 'Edit' }));
        expect(textarea).toHaveValue('third');
        expect(container.querySelectorAll('.arc-followup')).toHaveLength(1);

        fireEvent.click(within(queued[0]).getByRole('button', { name: 'Interrupt' }));
        await waitFor(() => {
            expect(screen.getByText('Redirected', { selector: '.arc-md-p' })).toBeInTheDocument();
        });
        expect(container.querySelector('.arc-followup')).toBeNull();
        expect(screen.getByText('second', { selector: '.arc-turn-user .arc-user-bubble' })).toBeInTheDocument();
    });

    it('groups threads by working folder in active and settled trees that share one selection', async () => {
        const controller = new ChatController({
            provider: makeMockProvider(), store: makeMemoryStore(), autoTitle: false,
        });
        controller.setWorkingFolder('/repo/alpha');
        await controller.send('A');
        const alphaId = controller.activeThreadId!;
        await controller.setSettled(alphaId, true);
        controller.startNewConversation();
        controller.setWorkingFolder('/repo/beta');
        await controller.send('B');
        const { container } = render(<AgentChat controller={controller} />);
        const folderName = () => container.querySelector(`[data-thread-id="${alphaId}"] .arc-thread-folder-name`);
        expect(folderName()).toHaveTextContent(/^alpha$/);
        fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
        fireEvent.click(screen.getByRole('checkbox', { name: 'Group by working folder' }));
        expect(folderName()).toBeNull();

        const folders = [...container.querySelectorAll('.arc-thread-folder')].map(el => el.textContent);
        expect(folders).toEqual(['▾beta1', '▾alpha1']);
        const alphaRow = () => container.querySelector(`[data-thread-id="${alphaId}"]`)!;
        fireEvent.click(alphaRow());
        await waitFor(() => expect(alphaRow()).toHaveClass('arc-active'));
        expect(container.querySelectorAll('.arc-active')).toHaveLength(1);

        const alphaFolder = screen.getByRole('button', { name: /alpha/ });
        fireEvent.click(alphaFolder);
        expect(alphaFolder).toHaveAttribute('aria-expanded', 'false');
        expect(container.querySelector(`[data-thread-id="${alphaId}"]`)).toBeNull();
    });

    it('Regression_2026_12_8 keeps a rename box while other threads change', async () => {
        const controller = new ChatController({ provider: makeMockProvider(), store: makeMemoryStore() });
        await controller.send('A');
        const otherId = controller.activeThreadId!;
        controller.startNewConversation();
        await controller.send('B');
        const { container } = render(<AgentChat controller={controller} />);
        fireEvent.contextMenu(container.querySelector(`[data-thread-id="${controller.activeThreadId}"]`)!);
        fireEvent.click(screen.getByRole('menuitem', { name: 'Rename' }));
        const input = screen.getByRole('textbox', { name: 'Rename chat' });
        await controller.renameThread(otherId, 'Renamed elsewhere');
        await screen.findByText('Renamed elsewhere');
        expect(screen.getByRole('textbox', { name: 'Rename chat' })).toBe(input);
    });

    it('Regression_2026_12_9 keeps settings open when they open during thread creation', async () => {
        const controller = new ChatController({ provider: makeMockProvider(), store: makeMemoryStore() });
        const pending = controller.newThread();
        controller.openSettings();
        await pending;
        expect(controller.settingsOpen).toBe(true);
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

/** Makes a provider whose first reply works (reasoning, two tool calls and a line between them)
 *  and whose later replies answer in two paragraphs. */
function makeWorkerProvider(): InferenceProvider {
    let round = 0;
    return {
        id: 'worker',
        async *streamChat() {
            if (round++ === 0) {
                yield { kind: 'reasoning', text: 'Let me look.' };
                yield { kind: 'tool_call', id: 'c1', name: 'example', arguments: {} };
                yield { kind: 'content', text: 'Checking more.' };
                yield { kind: 'tool_call', id: 'c2', name: 'example', arguments: {} };
            } else {
                yield { kind: 'content', text: 'Here is the answer.\n\nIn two paragraphs.' };
            }
        },
    };
}

/** Picks the option labeled `label` in a `<select>`. */
function selectOption(select: HTMLElement, label: string): void {
    const option = within(select).getByRole('option', { name: label });
    fireEvent.change(select, { target: { value: option.getAttribute('value') } });
}

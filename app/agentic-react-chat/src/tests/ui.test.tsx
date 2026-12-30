import '@testing-library/jest-dom/vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { AgentChat } from '../components/AgentChat.js';
import { ChatConfig, Slot, type Slots } from '../config.js';
import { PromptArea } from '../components/PromptArea.js';
import { SettingsView } from '../components/SettingsView.js';
import { LeftSidebar } from '../components/LeftSidebar.js';
import { ThreadList } from '../components/ThreadList.js';
import { SELECTION_HIGHLIGHT_SETTING, ThreadTranscript } from '../components/ThreadTranscript.js';
import type { PaneKinds } from '../components/pane-kinds.js';
import { ArcViewModel, type ArcViewModelOptions } from '../core/ArcViewModel.js';
import { makeFilePane, makeHtmlPane } from '../core/panes.js';
import { makeApiHarness } from '../harnesses/api-harness.js';
import { CODEX_ICON } from '../harnesses/harness-icons.js';
import { makeHtmlPreviewPlugin } from '../plugins/html-preview-plugin.js';
import { makeQuestionPlugin } from '../plugins/question-plugin.js';
import { makeRemoteWorkspacePlugin } from '../plugins/remote-workspace.js';
import { GROUP_WORKING_SETTING } from '../plugins/section-plugins.js';
import { makeMemoryStore } from '../store/memory-store.js';
import { makeMemorySettingsStorage } from '../store/settings-store.js';
import { InfoTip } from '../widgets/InfoTip.js';
import { getToolCalls, getTurnText } from '../turns.js';
import type {
    AgentHarness, ChatTurn, InferenceEvent, InferenceProvider, ThreadMeta, ToolPlugin, TranscriptDecorationContext,
} from '../types.js';
import { makeTextTurn } from './turn-helpers.js';

afterEach(() => {
    cleanup();
    localStorage.clear();
    vi.unstubAllGlobals();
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
        const vm = await startVm({
            provider: makeMockProvider('Hello from mock!'),
            store: makeMemoryStore(),
            autoTitle: false,
            plugins: [makeQuestionPlugin(), makeHtmlPreviewPlugin()],
        });

        const { container } = render(<AgentChat vm={vm} />);
        const textarea = screen.getByRole('textbox', { name: /message/i });
        expect(textarea.closest('.arc-thread-transcript')).toBeTruthy();
        fireEvent.focus(textarea);
        fireEvent.change(textarea, { target: { value: 'Hi agent' } });
        fireEvent.keyDown(textarea, { key: 'Enter' });
        // Sending clears the prompt, though it still has the focus
        expect(textarea).toHaveValue('');

        await waitFor(() => {
            expect(screen.getByText('Hello from mock!', { selector: '.arc-md-p' })).toBeInTheDocument();
        });
        expect(screen.getByText(/44\.5 tok\/s/)).toBeInTheDocument();

        // Sidebar toggle button stays anchored at .arc-sidebar-toggle-anchor
        const toggleBtn = container.querySelector('.arc-sidebar-toggle-anchor button') as HTMLButtonElement;
        expect(toggleBtn).toBeTruthy();
        fireEvent.click(toggleBtn);
        expect(container.querySelector('.arc-left-sidebar')).toBeNull();
        expect(container.querySelector('.arc-sidebar-toggle-anchor button')).toBeTruthy();

        // Rewind user message puts text back in prompt area and removes turn
        const rewindBtn = screen.getByTitle(/rewind/i);
        fireEvent.click(rewindBtn);
        await waitFor(() => {
            expect(screen.queryByText('Hello from mock!', { selector: '.arc-md-p' })).not.toBeInTheDocument();
        });
        expect((screen.getByRole('textbox', { name: /message/i }) as HTMLTextAreaElement).value).toBe('Hi agent');
    });

    it('draws the decorations of plugins over user and assistant text, and reveals them', async () => {
        const scrollIntoView = vi.fn();
        Element.prototype.scrollIntoView = scrollIntoView;
        let reveal: TranscriptDecorationContext['reveal'] | undefined;
        const marker: ToolPlugin = {
            id: 'marker',
            tools: [],
            decorateTranscript(ctx) {
                reveal = ctx.reveal;
                return new Map(ctx.turns.map(turn => {
                    const start = getTurnText(turn).indexOf('mark');
                    const id = `m-${turn.role}`;
                    return [turn.id, start < 0 ? [] : [{ id, start, end: start + 4, className: 'x-mark' }]];
                }));
            },
        };
        const vm = await startVm({
            provider: makeMockProvider('Please **mark** this.'),
            store: makeMemoryStore(),
            autoTitle: false,
            plugins: [marker],
        });
        const { container } = render(<AgentChat vm={vm} />);
        await act(() => vm.active!.send('Do not mark me'));

        await waitFor(() => expect(container.querySelectorAll('.x-mark')).toHaveLength(2));
        expect(container.querySelector('.arc-user-bubble .x-mark')).toHaveTextContent('mark');
        expect(container.querySelector('.arc-markdown .strong .x-mark')).toHaveTextContent('mark');
        act(() => reveal?.(vm.active!.turns[1].id, 'm-assistant'));
        expect(scrollIntoView.mock.contexts.at(-1)).toBe(container.querySelector('.arc-markdown .strong .x-mark'));
        expect(container.querySelector('.arc-markdown .strong .x-mark')).toHaveClass('arc-decoration-flash');
    });

    it('highlights the text selected in the prompt or the transcript, ignoring footnotes', async () => {
        vi.stubGlobal('Highlight', class extends Set<AbstractRange> {});
        vi.stubGlobal('CSS', { highlights: new Map<string, Set<AbstractRange>>() });
        const footnoter: ToolPlugin = {
            id: 'footnoter',
            tools: [],
            decorateTranscript: ctx => new Map(ctx.turns.filter(turn => turn.role === 'assistant').map(turn => {
                const start = getTurnText(turn).indexOf('foo');
                return [turn.id, [{ start, end: start + 3, after: <sup className="x-note">1</sup> }]];
            })),
        };
        const vm = await startVm({
            provider: makeMockProvider('First **foo** bar. Then foo  bar.'),
            store: makeMemoryStore(),
            autoTitle: false,
            plugins: [footnoter],
        });
        const { container } = render(<AgentChat vm={vm} />);
        await act(() => vm.active!.send('Say foo bar'));
        await waitFor(() => expect(container.querySelector('.x-note')).not.toBeNull());
        const matchTexts = () => Array.from(CSS.highlights.get('arc-selection-match') ?? [], range => `${range}`);

        // In the prompt
        const prompt = screen.getByRole('textbox', { name: /message/i }) as HTMLTextAreaElement;
        fireEvent.change(prompt, { target: { value: 'foo bar' } });
        prompt.focus();
        prompt.setSelectionRange(0, 7);
        fireEvent(document, new Event('selectionchange'));
        await waitFor(() => expect(matchTexts()).toEqual(['foo bar', 'foo1 bar', 'foo  bar']));
        // Searches again with the new setting, though the selection is the same
        act(() => vm.settings.set(SELECTION_HIGHLIGHT_SETTING, 'exact'));
        await waitFor(() => expect(matchTexts()).toEqual(['foo bar', 'foo1 bar']));
        act(() => vm.settings.set(SELECTION_HIGHLIGHT_SETTING, 'loose'));

        // In the transcript, across the footnote, which the highlights leave in place
        prompt.blur();
        const strong = container.querySelector('.arc-markdown .strong')!;
        const range = document.createRange();
        range.setStart(strong.querySelector('span')!.firstChild!, 0);
        range.setEnd(strong.nextSibling!, 4);
        document.getSelection()!.removeAllRanges();
        document.getSelection()!.addRange(range);
        fireEvent(document, new Event('selectionchange'));
        await waitFor(() => expect(matchTexts()).toEqual(['foo bar', 'foo1 bar', 'foo  bar']));
        expect(document.getSelection()!.toString()).toBe('foo1 bar');

        document.getSelection()!.removeAllRanges();
        fireEvent(document, new Event('selectionchange'));
        await waitFor(() => expect(matchTexts()).toEqual([]));
    });

    it('retries a failed response from its error box', async () => {
        let failNext = true;
        const provider = makeMockProvider('Recovered');
        const vm = await startVm({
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
        render(<AgentChat vm={vm} />);
        await act(() => vm.active!.send('Hi'));

        const alert = await screen.findByRole('alert');
        expect(alert).toHaveTextContent('No model is loaded');
        fireEvent.click(within(alert).getByRole('button', { name: 'Retry' }));
        await waitFor(() => {
            expect(screen.getByText('Recovered', { selector: '.arc-md-p' })).toBeInTheDocument();
        });
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    });

    it('shows plugins\' items in the thread right-click menu and moves settled threads to a section', async () => {
        const vm = await startVm({ provider: makeMockProvider('ok'), store: makeMemoryStore(), autoTitle: false });
        await vm.active!.send('First thread');
        await (await vm.newThread()).send('Second thread');

        const { container } = render(<AgentChat vm={vm} />);
        await waitFor(() => {
            expect(container.querySelectorAll('.arc-thread-item').length).toBeGreaterThanOrEqual(2);
        });
        const items = container.querySelectorAll('.arc-thread-item');
        fireEvent.contextMenu(items[0]);

        expect(getMenuLabels()).toEqual(['Mark as unread', 'Settle', 'Snooze›', 'Archive', 'Rename', 'Delete']);

        fireEvent.click(screen.getByRole('menuitem', { name: 'Settle' }));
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

        const vm = await startVm({
            provider: makeMockProvider('Check `src/app.ts` and `Widget`.'),
            store: makeMemoryStore(),
            autoTitle: false,
            plugins: [remotePlugin, makeQuestionPlugin(), makeHtmlPreviewPlugin()],
        });

        render(<AgentChat vm={vm} />);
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
        const vm = await startVm({ provider: makeMockProvider('First paragraph.\n\nSecond paragraph.'),
            store: makeMemoryStore() });
        await vm.active!.send('test');
        render(<AgentChat vm={vm} />);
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

    it('hides margin notes and the Add note button where ChatConfig.allowNotes is false', async () => {
        const vm = await startVm({ provider: makeMockProvider('A paragraph.'), store: makeMemoryStore() });
        await vm.active!.send('test');
        const turnId = vm.active!.turns.at(-1)!.id;
        const { rerender } = render(<AgentChat vm={vm} />);
        const block = screen.getByText('A paragraph.', { selector: '.arc-md-p' }).closest<HTMLElement>('.arc-block')!;
        fireEvent.mouseEnter(block);
        fireEvent.click(within(block).getByRole('button', { name: 'Add note' }));
        expect(await screen.findByRole('textbox', { name: 'Margin note' })).toBeInTheDocument();
        expect(vm.active!.annotations.notes.map(note => note.turnId)).toEqual([turnId]);

        rerender(<ChatConfig allowNotes={false}><AgentChat vm={vm} /></ChatConfig>);
        const hidden = screen.getByText('A paragraph.', { selector: '.arc-md-p' }).closest<HTMLElement>('.arc-block')!;
        fireEvent.mouseEnter(hidden);
        expect(screen.queryByRole('textbox', { name: 'Margin note' })).toBeNull();
        expect(within(hidden).queryByRole('button', { name: 'Add note' })).toBeNull();
    });

    it('hides the buttons beside blocks, but not their notes, where ChatConfig.blockControls is false', async () => {
        const vm = await startVm({ provider: makeMockProvider('A paragraph.'), store: makeMemoryStore() });
        await vm.active!.send('test');
        const { rerender } = render(<ChatConfig blockControls><AgentChat vm={vm} /></ChatConfig>);
        const getBlock = () => screen.getByText('A paragraph.', { selector: '.arc-md-p' })
            .closest<HTMLElement>('.arc-block')!;
        fireEvent.mouseEnter(getBlock());
        fireEvent.click(within(getBlock()).getByRole('button', { name: 'Add note' }));
        await screen.findByRole('textbox', { name: 'Margin note' });
        fireEvent.click(within(getBlock()).getByRole('button', { name: 'Block style' }));
        expect(within(getBlock()).getByRole('menu', { name: 'Block style options' })).toBeInTheDocument();

        rerender(<ChatConfig blockControls={false}><AgentChat vm={vm} /></ChatConfig>);
        fireEvent.mouseEnter(getBlock());
        for (const name of ['Add note', 'Collapse block', 'Block style']) {
            expect(within(getBlock()).queryByRole('button', { name })).toBeNull();
        }
        expect(within(getBlock()).queryByRole('menu', { name: 'Block style options' })).toBeNull();
        expect(within(getBlock()).getByRole('textbox', { name: 'Margin note' })).toBeInTheDocument();
    });

    it('Regression_2026_12_4 places the folder picker after archived folder choices', async () => {
        const pickFolder = vi.fn(async () => '/picked');
        const vm = await startVm({
            provider: makeMockProvider(), store: makeMemoryStore(),
            plugins: [makeRemoteWorkspacePlugin({ baseUrl: '/workspace', pickFolder })],
        });
        const archived = vm.active!;
        archived.setWorkingFolder('/archived');
        await vm.archiveThread(archived.id, true);
        vm.active!.setWorkingFolder('/current');
        render(<AgentChat vm={vm} />);
        const combo = screen.getByRole('combobox', { name: 'Working folder' });
        fireEvent.focus(combo);
        fireEvent.keyDown(combo, { key: 'ArrowDown' });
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
        const writer = await startVm(options);
        await writer.active!.send('test');
        const reader = await startVm(options);
        const { container } = render(<AgentChat vm={reader} />);
        expect(container.querySelector('.arc-thread-transcript')?.textContent).toMatch(/test.*Before.*example.*After/s);
        for (const paragraph of ['Before', 'After']) {
            const block = screen.getByText(paragraph, { selector: '.arc-md-p' }).closest('.arc-block')!;
            fireEvent.mouseEnter(block);
            expect(block.querySelector('.arc-gutter-controls .arc-gutter-style')).toHaveAccessibleName('Block style');
        }
    });

    it('wraps finished work in a "Worked for" group, collapsed unless a member was expanded', async () => {
        const vm = await startVm({ provider: makeWorkerProvider(), store: makeMemoryStore(), autoTitle: false });
        const thread = vm.active!;
        await thread.send('test');
        const { container } = render(<AgentChat vm={vm} />);
        expect(container.querySelector('.arc-list-block-work .arc-collapsed-line')).toHaveTextContent(/^Worked for \d+s$/);
        expect(screen.queryByText('Checking more.')).toBeNull();
        expect(screen.getByText('Here is the answer.')).toBeInTheDocument();

        act(() => thread.setBlockAnnotation(thread.turns[1].id, 'tool:c1', { collapsed: false }));
        expect(await screen.findByText('Checking more.')).toBeInTheDocument();

        fireEvent.click(container.querySelector('.arc-list-block-work .arc-block-header')!);
        await waitFor(() => expect(screen.queryByText('Checking more.')).toBeNull());
    });

    it('labels work from turns recorded without part timestamps "Worked for awhile"', async () => {
        const vm = await startVm({ provider: makeWorkerProvider(), store: makeMemoryStore(), autoTitle: false });
        await vm.active!.send('test');
        for (const part of vm.active!.turns[1].parts) {
            delete part.at;
        }
        const { container } = render(<AgentChat vm={vm} />);
        expect(container.querySelector('.arc-list-block-work .arc-collapsed-line')).toHaveTextContent(/^Worked for awhile$/);
    });

    it('offers a model picker and marks model handoffs in the conversation', async () => {
        const provider: InferenceProvider = {
            ...makeMockProvider(),
            listModels: async () => [
                { id: 'opus', name: 'Opus', isDefault: true },
                { id: 'haiku', name: 'Haiku', efforts: ['low'] },
            ],
        };
        const vm = await startVm({ provider, store: makeMemoryStore(), autoTitle: false });
        const thread = vm.active!;
        await thread.send('one');
        const { container } = render(<AgentChat vm={vm} />);
        expect(container.querySelector('.arc-handoff')).toBeNull();

        pickModel('Haiku');
        expect(thread.model).toBe('haiku');
        const efforts = within(screen.getByRole('listbox', { name: 'Effort' })).getAllByRole('option');
        expect(efforts.map(option => option.textContent)).toEqual(['Default', 'Low']);

        await act(() => thread.send('two'));
        const handoff = 'Model handoff: Opus → Haiku';
        await waitFor(() => expect(container.querySelector('.arc-handoff')).toHaveTextContent(handoff));
    });

    it('shows an InfoTip bubble while its icon is focused or hovered', () => {
        vi.useFakeTimers();
        render(<InfoTip>Help text</InfoTip>);
        const icon = screen.getByRole('img', { name: 'More information' });
        fireEvent.focus(icon);
        expect(screen.getByRole('tooltip')).toHaveTextContent('Help text');
        fireEvent.blur(icon);
        act(() => vi.advanceTimersByTime(200));
        expect(screen.queryByRole('tooltip')).toBeNull();
        fireEvent.mouseEnter(icon);
        expect(icon).toHaveAccessibleDescription('Help text');
        vi.useRealTimers();
    });

    it('keeps an InfoTip bubble open while the pointer moves into it, so its buttons can be clicked', () => {
        vi.useFakeTimers();
        const onClick = vi.fn();
        const { container } = render(
            <InfoTip variant="error"><button type="button" onClick={onClick}>Retry</button></InfoTip>,
        );
        const tip = container.querySelector('.arc-infotip')!;
        fireEvent.mouseEnter(tip);
        fireEvent.mouseLeave(tip);
        act(() => vi.advanceTimersByTime(50));
        fireEvent.mouseEnter(tip);
        act(() => vi.advanceTimersByTime(200));
        fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
        expect(onClick).toHaveBeenCalled();
        expect(screen.getByRole('img', { name: 'Error' })).toBeInTheDocument();
        vi.useRealTimers();
    });

    it('Bug_2026_12_infoTipFocus keeps focused help open when the pointer leaves', () => {
        render(<InfoTip>Help text</InfoTip>);
        const icon = screen.getByRole('img', { name: 'More information' });
        fireEvent.mouseEnter(icon);
        fireEvent.focus(icon);
        fireEvent.mouseLeave(icon);
        expect(screen.getByRole('tooltip')).toHaveTextContent('Help text');
        fireEvent.keyDown(icon, { key: 'Escape' });
        expect(screen.queryByRole('tooltip')).toBeNull();
    });

    it('Bug_2026_12_modelPopupBounds keeps the effort list inside the viewport and supports the keyboard', async () => {
        const vm = await startVm({ provider: makeMockProvider(), store: makeMemoryStore() });
        const thread = vm.active!;
        render(<PromptArea thread={thread} />);
        const getBounds = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect')
            .mockReturnValue(new DOMRect(window.innerWidth - 100, 0, 300, 200));
        fireEvent.click(screen.getByTitle('Model and effort'));
        getBounds.mockRestore();

        expect(screen.getByRole('dialog', { name: 'Model and effort' })).toHaveStyle({ right: '208px' });
        const defaultOption = screen.getByRole('option', { name: 'Default' });
        expect(defaultOption).toHaveFocus();
        fireEvent.keyDown(defaultOption, { key: 'ArrowDown' });
        const off = screen.getByRole('option', { name: 'Off' });
        expect(off).toHaveFocus();
        fireEvent.keyDown(off, { key: 'Enter' });
        expect(thread.effort).toBe('none');
        expect(screen.queryByRole('dialog', { name: 'Model and effort' })).toBeNull();
        expect(screen.getByTitle('Model and effort')).toHaveFocus();
    });

    it('hides the models turned off in Settings and starts models at their default effort', async () => {
        const provider: InferenceProvider = {
            ...makeMockProvider(),
            listModels: async () => [
                { id: 'opus', name: 'Opus', isDefault: true, efforts: ['low', 'high'], defaultEffort: 'high' },
                { id: 'haiku', name: 'Haiku', efforts: ['low', 'high'] },
                { id: 'sonnet', name: 'Sonnet' },
            ],
        };
        const vm = await startVm({ provider, store: makeMemoryStore(), autoTitle: false });
        render(<><SettingsView vm={vm} /><PromptArea thread={vm.active!} /></>);

        fireEvent.click(screen.getByRole('tab', { name: 'mock' }));
        fireEvent.click(screen.getByRole('switch', { name: 'Sonnet' }));
        expect(screen.queryByRole('combobox', { name: 'Default effort of Sonnet' })).toBeNull();
        expect(listOptions(screen.getByRole('combobox', { name: 'Default effort of Opus' }))).toEqual(['Low', 'High']);
        const haikuEffort = screen.getByRole('combobox', { name: 'Default effort of Haiku' });
        expect(listOptions(haikuEffort)).toEqual(['Low', 'High', 'Default']);
        selectOption(haikuEffort, 'Low');
        const defaultModel = screen.getByRole('combobox', { name: 'Default model' });
        expect(listOptions(defaultModel)).toEqual(['Opus', 'Haiku']);
        selectOption(defaultModel, 'Haiku');
        expect(vm.models.getDefaultModel('mock')).toBe('haiku');
        selectOption(defaultModel, 'Opus');

        expect(screen.getByTitle('Model and effort')).toHaveTextContent('Opus · High');
        pickModel('Haiku');
        expect(listOptions(screen.getByRole('listbox', { name: 'Model' }))).toEqual(['Opus', 'Haiku']);
        expect(listOptions(screen.getByRole('listbox', { name: 'Effort' }))).toEqual(['Low', 'High']);
        expect(screen.getByTitle('Model and effort')).toHaveTextContent('Haiku · Low');
    });

    it('lists harnesses as icons, which switch to their default model, and marks reasoning the new harness '
        + 'can\'t see', async () => {
        const thinker: InferenceProvider = {
            id: 'thinker',
            async *streamChat() {
                yield { kind: 'reasoning', text: 'Hmm' };
                yield { kind: 'content', text: 'Thought about it.' };
                yield { kind: 'done', finish: 'stop', metrics: {} };
            },
        };
        const mock: InferenceProvider = {
            ...makeMockProvider(),
            listModels: async () => [{ id: 'small', name: 'Small', isDefault: true }, { id: 'big', name: 'Big' }],
        };
        const harnesses = [
            makeApiHarness(thinker, { name: 'Thinker', icon: '/thinker.png' }),
            makeApiHarness(mock, { name: 'Mock Agent', icon: CODEX_ICON }),
            makeApiHarness({ ...makeMockProvider(), id: 'openai' }, { name: 'OpenAI' }),
            makeApiHarness({ ...makeMockProvider(), id: 'local' }, { name: 'Local llama' }),
        ];
        const vm = await startVm({ harnesses, store: makeMemoryStore(), autoTitle: false });
        const thread = vm.active!;
        vm.models.setDefaultModel('mock', 'big');
        await thread.send('one');
        const { container } = render(<AgentChat vm={vm} />);
        fireEvent.click(screen.getByTitle('Model and effort'));
        const harnessList = screen.getByRole('listbox', { name: 'Harness' });
        expect(listOptionNames(harnessList)).toEqual(['Thinker', 'Mock Agent', 'OpenAI', 'Local llama']);
        const [thinkerIcon, mockIcon, openaiIcon, localIcon] = harnessList.querySelectorAll('.arc-harness-icon');
        expect(thinkerIcon).toHaveAttribute('src', '/thinker.png');
        expect(mockIcon!.querySelector('#arc-codex-icon-fill')).not.toBeNull();
        expect(openaiIcon!.querySelector('#arc-openai-badge-mask')).not.toBeNull();
        expect(localIcon).toHaveTextContent('LL');
        expect(listOptions(screen.getByRole('listbox', { name: 'Model' }))).toEqual(['Thinker']);
        expect(container.querySelector('.arc-thread-harness img')).toHaveAttribute('src', '/thinker.png');
        expect(container.querySelector('.arc-unseen')).toBeNull();

        fireEvent.click(within(harnessList).getByRole('option', { name: 'Mock Agent' }));
        expect(thread.harness.id).toBe('mock');
        expect(thread.model).toBe('big');
        expect(listOptions(screen.getByRole('listbox', { name: 'Model' }))).toEqual(['Small', 'Big']);
        expect(container.querySelector('.arc-unseen')).toHaveAttribute('title', "This isn't visible to the agent");
        await act(() => thread.send('two'));
        await waitFor(() => expect(container.querySelector('.arc-handoff')).toHaveTextContent('Thinker → Mock'));
    });

    it('opens a subagent from its tool call or its row in the right sidebar, and confirms before Stop stops it too',
        async () => {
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
        const vm = await startVm({ harnesses: [harness], store: makeMemoryStore(), autoTitle: false });
        const thread = vm.active!;
        const run = thread.send('go');
        const { container } = render(<AgentChat vm={vm} />);
        await waitFor(() => expect(container.querySelector('.arc-subagent')).toHaveTextContent('helperRunning'));
        const subagent = container.querySelector<HTMLElement>('.arc-subagent')!;
        fireEvent.click(within(subagent).getByRole('button', { name: 'Open' }));
        await waitFor(() => expect(container.querySelector('.arc-subagent-tab')).toHaveTextContent('Subagent at work'));
        expect(container.querySelector('.arc-subagent-tab .arc-prompt-area')).toBeNull();
        fireEvent.click(within(subagent).getByRole('button', { name: 'Stop' }));
        expect(stopped).toEqual(['t1']);

        act(() => thread.panes.close(thread.panes.getPanes('right')[0].id));
        // Clicking the selected conversation shows its subagents, and again hides them
        expect(container.querySelector('.arc-thread-subagent')).toBeNull();
        const parentRow = () => container.querySelector<HTMLElement>(
            `.arc-thread-item[data-thread-id="${vm.activeId}"]`)!;
        fireEvent.click(parentRow());
        fireEvent.click(parentRow());
        expect(container.querySelector('.arc-thread-subagent')).toBeNull();
        fireEvent.click(parentRow());
        const row = container.querySelector<HTMLElement>('.arc-thread-subagent')!;
        expect(row).toHaveTextContent('helperWorking');
        // Bug_2026_12_subagentIndent: under a folder, a subagent is indented one level more than its thread
        const getIndentDepth = (el: Element) =>
            el.parentElement!.querySelector<HTMLElement>('.arc-thread-indent')?.style.getPropertyValue('--arc-depth');
        expect(getIndentDepth(row)).toBe('1');
        act(() => vm.setGroupByFolder(true));
        expect(getIndentDepth(parentRow())).toBe('1');
        expect(getIndentDepth(container.querySelector('.arc-thread-subagent')!)).toBe('2');
        act(() => vm.setGroupByFolder(false));
        fireEvent.click(row);
        await waitFor(() => expect(container.querySelector('.arc-subagent-tab')).toHaveTextContent('Subagent at work'));

        const getPromptArea = () => container.querySelector<HTMLElement>('.arc-prompt-area')!;
        fireEvent.click(within(getPromptArea()).getByRole('button', { name: 'Stop' }));
        expect(thread.isBusy).toBe(true);
        expect(getPromptArea()).toHaveTextContent('Also stop 1 running subagent(s)?');

        // Bug_2026_12_stopConfirmReset: the confirmation doesn't follow the user to another conversation
        await act(() => vm.newThread());
        expect(container.querySelector('.arc-thread-subagent')).toBeNull();
        await act(() => vm.select(thread.id));
        expect(getPromptArea()).not.toHaveTextContent('Also stop');
        fireEvent.click(within(getPromptArea()).getByRole('button', { name: 'Stop' }));
        fireEvent.click(within(getPromptArea()).getByRole('button', { name: 'Stop all' }));
        await act(() => run);
        expect(getToolCalls(thread.turns[1])[0].agent?.status).toBe('stopped');
    });

    it('replaces Generate titles with a Settings button that shows settings in place of the conversation', async () => {
        const vm = await startVm({ provider: makeMockProvider(), store: makeMemoryStore(), autoTitle: false });
        await vm.active!.send('One');
        const { container } = render(<AgentChat vm={vm}
            renderSettings={items => <>{items}<span>Custom setting</span></>} />);
        expect(screen.queryByText('Generate titles')).toBeNull();

        fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
        expect(await screen.findByRole('region', { name: 'Settings' })).toHaveTextContent('Custom setting');
        expect(container.querySelector('.arc-thread-transcript')).toBeNull();
        expect(container.querySelector('.arc-active')).toBeNull();
        fireEvent.click(screen.getByRole('switch', { name: 'Generate titles' }));
        expect(vm.autoTitleEnabled).toBe(true);
        const followupBehavior = screen.getByRole('combobox', { name: 'Followup behavior' });
        expect([...followupBehavior.querySelectorAll('option')].map(option => option.textContent)).toEqual([
            'Queue message (send when agent stops)',
            'Send soon (let thinking finish)',
            'Send immediately (interrupt tool calls)',
        ]);
        expect(followupBehavior).toHaveDisplayValue('Queue message (send when agent stops)');
        selectOption(followupBehavior, 'Send soon (let thinking finish)');
        expect(vm.followupMode).toBe('soon');

        fireEvent.click(container.querySelector('.arc-thread-item')!);
        await waitFor(() => expect(container.querySelector('.arc-thread-transcript')).toBeTruthy());
        expect(container.querySelector('.arc-thread-item')).toHaveClass('arc-active');
    });

    it('pins messages sent while busy above the prompt area, each with Edit, Send soon and Interrupt', async () => {
        const vm = await startVm({
            provider: makeBusyProvider('Redirected'), store: makeMemoryStore(), autoTitle: false,
        });
        const thread = vm.active!;
        const { container } = render(<AgentChat vm={vm} />);
        const textarea = screen.getByRole('textbox', { name: /message/i });
        for (const text of ['first', 'second', 'third']) {
            fireEvent.change(textarea, { target: { value: text } });
            fireEvent.keyDown(textarea, { key: 'Enter' });
            await waitFor(() => expect(thread.isBusy).toBe(true));
        }
        expect(screen.getByRole('button', { name: 'Stop' })).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Send' })).toBeInTheDocument();

        const queued = [...container.querySelectorAll<HTMLElement>('.arc-followup')];
        expect(queued.map(item => item.querySelector('.arc-user-bubble')?.textContent)).toEqual(['second', 'third']);
        expect(queued[0].closest('.arc-prompt-area-dock')).toContainElement(textarea);

        const soon = within(queued[0]).getByRole('button', { name: 'Send soon' });
        const check = soon.querySelector('.arc-followup-check')!;
        expect(check).toHaveTextContent('');
        fireEvent.click(soon);
        expect(soon).toHaveAttribute('aria-pressed', 'true');
        expect(soon.querySelector('.arc-followup-check')).toHaveTextContent('✓');
        fireEvent.click(soon);
        expect(soon).toHaveAttribute('aria-pressed', 'false');

        fireEvent.click(within(queued[1]).getByRole('button', { name: 'Edit' }));
        await waitFor(() => expect(textarea).toHaveValue('third'));
        expect(container.querySelectorAll('.arc-followup')).toHaveLength(1);

        fireEvent.click(within(queued[0]).getByRole('button', { name: 'Interrupt' }));
        await waitFor(() => {
            expect(screen.getByText('Redirected', { selector: '.arc-md-p' })).toBeInTheDocument();
        });
        expect(container.querySelector('.arc-followup')).toBeNull();
        expect(screen.getByText('second', { selector: '.arc-turn-user .arc-user-bubble' })).toBeInTheDocument();
    });

    it('offers Resume for a blank prompt while follow-ups wait after Stop, and Resume delivers them', async () => {
        const vm = await startVm({
            provider: makeBusyProvider('Answered'), store: makeMemoryStore(), autoTitle: false,
        });
        const thread = vm.active!;
        const { container } = render(<AgentChat vm={vm} />);
        const textarea = screen.getByRole('textbox', { name: /message/i });
        expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled();
        for (const text of ['first', 'second']) {
            fireEvent.change(textarea, { target: { value: text } });
            fireEvent.keyDown(textarea, { key: 'Enter' });
            await waitFor(() => expect(thread.isBusy).toBe(true));
        }
        await waitFor(() => expect(container.querySelectorAll('.arc-followup')).toHaveLength(1));

        fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
        const resume = await screen.findByRole('button', { name: 'Resume' });
        expect(thread.isBusy).toBe(false);
        expect(container.querySelectorAll('.arc-followup')).toHaveLength(1);
        expect(resume).toBeEnabled();
        expect(screen.queryByRole('button', { name: 'Send' })).toBeNull();

        fireEvent.click(resume);
        await waitFor(() => {
            expect(screen.getByText('Answered', { selector: '.arc-md-p' })).toBeInTheDocument();
        });
        expect(screen.getByText('second', { selector: '.arc-turn-user .arc-user-bubble' })).toBeInTheDocument();
        expect(container.querySelector('.arc-followup')).toBeNull();
        expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled();
    });

    it('groups threads by working folder in active and settled trees that share one selection', async () => {
        const vm = await startVm({ provider: makeMockProvider(), store: makeMemoryStore(), autoTitle: false });
        const alpha = vm.active!;
        alpha.setWorkingFolder('/repo/alpha');
        await alpha.send('A');
        await vm.catalog.setSettled(alpha.id, true);
        const beta = await vm.newThread({ workingFolder: '/repo/beta' });
        await beta.send('B');
        const { container } = render(<AgentChat vm={vm} />);
        const folderName = () => container.querySelector(`[data-thread-id="${beta.id}"] .arc-thread-path-tail`);
        expect(folderName()).toHaveTextContent(/^\/beta$/);
        fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
        fireEvent.click(await screen.findByRole('switch', { name: 'Group by working folder' }));
        expect(folderName()).toBeNull();

        const folders = [...container.querySelectorAll('.arc-thread-folder')].map(el => el.textContent);
        expect(folders).toEqual(['beta▾1', 'alpha▾1']);
        const alphaRow = () => container.querySelector(`[data-thread-id="${alpha.id}"]`)!;
        fireEvent.click(alphaRow());
        await waitFor(() => expect(alphaRow()).toHaveClass('arc-active'));
        expect(container.querySelectorAll('.arc-active')).toHaveLength(1);

        const alphaFolder = screen.getByRole('button', { name: /alpha.*▾/ });
        fireEvent.click(alphaFolder);
        expect(alphaFolder).toHaveAttribute('aria-expanded', 'false');
        expect(container.querySelector(`[data-thread-id="${alpha.id}"]`)).toBeNull();
    });

    it('Regression_2026_12_8 keeps a rename box while other threads change', async () => {
        const vm = await startVm({ provider: makeMockProvider(), store: makeMemoryStore() });
        const other = vm.active!;
        await other.send('A');
        await (await vm.newThread()).send('B');
        const { container } = render(<AgentChat vm={vm} />);
        fireEvent.contextMenu(container.querySelector(`[data-thread-id="${vm.activeId}"]`)!);
        fireEvent.click(screen.getByRole('menuitem', { name: 'Rename' }));
        const input = screen.getByRole('textbox', { name: 'Rename chat' });
        await act(() => vm.catalog.rename(other.id, 'Renamed elsewhere'));
        await screen.findByText('Renamed elsewhere');
        expect(screen.getByRole('textbox', { name: 'Rename chat' })).toBe(input);
    });

    it('Regression_2026_12_9 keeps settings open when they open during thread creation', async () => {
        const vm = await startVm({ provider: makeMockProvider(), store: makeMemoryStore() });
        render(<AgentChat vm={vm} />);
        const pending = vm.newThread();
        fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
        await act(() => pending);
        await waitFor(() => expect(vm.active?.type).toBe('settings'));
    });

    it('Regression_2026_12_A shows settings without the right sidebar, and goes back with Back or X', async () => {
        const vm = await startVm({ provider: makeMockProvider(), store: makeMemoryStore() });
        vm.active!.panes.open(makeFilePane('a.ts', 'a.ts'));
        render(<AgentChat vm={vm} />);
        for (const leave of ['Back', 'Close settings']) {
            fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
            await screen.findByRole('region', { name: 'Settings' });
            expect(screen.queryByRole('tab', { name: /a\.ts/ })).toBeNull();
            fireEvent.click(screen.getByRole('button', { name: leave }));
            await screen.findByRole('tab', { name: /a\.ts/ });
        }
    });

    it('shows conversations of a custom type in their view', async () => {
        const vm = await startVm({ provider: makeMockProvider(), store: makeMemoryStore() });
        await vm.newThread({ type: 'image' });
        render(<AgentChat vm={vm} conversationViews={{ image: () => <p>Image studio</p> }} />);
        expect(screen.getByText('Image studio')).toBeInTheDocument();
    });

    it('supports pluggable renderPaneTabs', async () => {
        const vm = await startVm({ provider: makeMockProvider('ok'), store: makeMemoryStore(), autoTitle: false });
        vm.active!.panes.open(makeHtmlPane('/r.html', 'CustomReport.html'));

        render(
            <AgentChat
                vm={vm}
                renderPaneTabs={({ panes }) => (
                    <div data-testid="custom-tabs">{panes.map(pane => pane.title).join(',')}</div>
                )}
            />,
        );
        expect(screen.getByTestId('custom-tabs')).toHaveTextContent('CustomReport.html');
    });

    it('draws panes of a custom kind from paneKinds, as tabs that close', async () => {
        const vm = await startVm({ provider: makeMockProvider(), store: makeMemoryStore() });
        const thread = vm.active!;
        const paneKinds: PaneKinds = {
            custom: (pane, paneThread) => (
                <p>{`${pane.title} ${(pane.data as { size: number }).size} in ${paneThread.id}`}</p>
            ),
        };
        render(<AgentChat vm={vm} paneKinds={paneKinds} />);
        act(() => thread.panes.open({
            id: 'chart', kind: 'custom', title: 'Chart', placement: 'right', data: { size: 3 },
        }));
        expect(screen.getByText(`Chart 3 in ${thread.id}`)).toBeInTheDocument();
        expect(screen.getByRole('tab', { name: /Chart/ })).toHaveAttribute('aria-selected', 'true');

        // The × of a tab is no button (the Delete key closes the tab too)
        fireEvent.click(within(screen.getByRole('tab', { name: /Chart/ })).getByTitle('Close'));
        expect(screen.queryByText(`Chart 3 in ${thread.id}`)).toBeNull();
        expect(thread.panes.isOpen('right')).toBe(false);
    });

    it('keeps the unsent prompt of a new conversation, tinting its row, across thread switches and reloads',
        async () => {
        const options = { provider: makeMockProvider('Saved reply'), store: makeMemoryStore(), autoTitle: false };
        const vm = await startVm(options);
        const existing = vm.active!;
        await existing.send('Existing thread');

        const { container, unmount } = render(<AgentChat vm={vm} />);
        fireEvent.click(screen.getByRole('button', { name: /new chat/i }));
        await waitFor(() => expect(vm.active?.id).not.toBe(existing.id));
        const draftId = vm.activeId!;
        const getPromptAreaText = () => (screen.getByRole('textbox', { name: /message/i }) as HTMLTextAreaElement).value;
        const getRow = (id: string) => container.querySelector(`.arc-thread-item[data-thread-id="${id}"]`)!;
        fireEvent.change(screen.getByRole('textbox', { name: /message/i }),
            { target: { value: 'Unsent prompt I do not want to lose' } });
        expect(getRow(draftId)).toHaveClass('arc-has-draft');
        expect(getRow(draftId)).toHaveTextContent('New chat');

        // Switching to the existing thread shows its own prompt, and keeps the new conversation, which
        // has an unsent prompt
        fireEvent.click(getRow(existing.id));
        await waitFor(() => expect(getPromptAreaText()).toBe(''));
        await act(() => vm.catalog.settleWrites());
        expect(getRow(draftId)).toHaveClass('arc-has-draft');

        fireEvent.click(getRow(draftId));
        await waitFor(() => expect(getPromptAreaText()).toBe('Unsent prompt I do not want to lose'));

        // As after reloading the page: a new view model of the same store
        unmount();
        await vm.catalog.settleWrites();
        const reloaded = await startVm(options);
        await reloaded.select(draftId);
        expect(reloaded.catalog.getMeta(draftId)?.draftPreview).toBe('Unsent prompt I do not want to lose');
        expect(reloaded.active!.draftText).toBe('Unsent prompt I do not want to lose');
    });
});

describe('ThreadList rows', () => {
    it('show the working folder, status, draft tint and harness badge', async () => {
        let release!: () => void;
        const released = new Promise<void>(resolve => {
            release = resolve;
        });
        const provider: InferenceProvider = {
            id: 'mock',
            async *streamChat() {
                await released;
                yield { kind: 'content', text: 'Reply' };
            },
        };
        const vm = await startVm({
            provider, store: makeMemoryStore(), autoTitle: false,
            initialWorkingFolder: 'C:\\AI-models\\agentic-react-chat',
        });
        const { container } = render(<ThreadList vm={vm} />);
        const first = vm.active!;
        const sent = first.send('First prompt');
        const row = await waitFor(() => getThreadRow(container, 'First prompt'));
        expect(row.querySelector('.arc-thread-path-head')).toHaveTextContent('C:\\AI-models');
        expect(row.querySelector('.arc-thread-path-tail')).toHaveTextContent('\\agentic-react-chat');
        expect(row.querySelector('.arc-thread-path .arc-folder-icon')).toHaveAttribute('data-initials', 'AC');
        expect(row.querySelector('.arc-thread-status')).toHaveTextContent('Working');
        expect(within(row).queryByRole('button', { name: 'Settle' })).toBeNull();

        await act(async () => {
            await vm.newThread();
            release();
            await sent;
        });
        expect(getThreadRow(container, 'First prompt').querySelector('.arc-thread-status')).toHaveTextContent('Done');
        expect(getThreadRow(container, 'First prompt').querySelector('.arc-thread-harness')).toHaveTextContent('MO');

        await act(() => vm.select(first.id));
        act(() => first.setDraftText('Unsent'));
        expect(getThreadRow(container, 'First prompt')).toHaveClass('arc-has-draft');
        expect(getThreadRow(container, 'First prompt').querySelector('.arc-thread-status')).toHaveTextContent('1m');
    });

    it('show how long threads with turns have been idle', async () => {
        const now = Date.now();
        const vm = await makeVmWithThreads([
            { title: 'new', turnCount: 0, draftPreview: 'Unsent' },
            { title: 'recent', turnCount: 2, updatedAt: now - 89 * 60_000 },
            { title: 'old', turnCount: 2, updatedAt: now - 37 * 3_600_000 },
        ]);
        const { container } = render(<ThreadList vm={vm} />);
        expect(getThreadRow(container, 'new').querySelector('.arc-thread-status')).toBeNull();
        expect(getThreadRow(container, 'recent').querySelector('.arc-thread-status')).toHaveTextContent('89m');
        expect(getThreadRow(container, 'old').querySelector('.arc-thread-status')).toHaveTextContent('2d');
    });

    it('offer a Settle button in the corner that settles a thread without opening it', async () => {
        const vm = await makeVmWithThreads([{ title: 'a', turnCount: 1 }, { title: 'b', settled: true }]);
        await vm.select('t1');
        const { container } = render(<ThreadList vm={vm} />);
        fireEvent.click(within(getThreadRow(container, 'a')).getByRole('button', { name: 'Settle' }));
        await waitFor(() => expect(getSectionsAndTitles(container)).toEqual(['Settled', 'a', 'b']));
        expect(vm.activeId).toBe('t1');

        fireEvent.click(within(getThreadRow(container, 'b')).getByRole('button', { name: 'Unsettle' }));
        await waitFor(() => expect(getSectionsAndTitles(container)).toEqual(['b', 'Settled', 'a']));
    });

    it('show a tooltip beside a thread with its folder, branch, model and subagents', async () => {
        const getBranch = vi.fn(async (folder?: string) => `branch of ${folder}`);
        const vm = await makeVmWithThreads([
            { title: 'main', turnCount: 1, workingFolder: 'C:\\work\\proj', model: 'gpt-x', effort: 'high',
                contextTokens: 42_000 },
            { title: 'Explorer', parentId: 't0', createdAt: 1, turnCount: 1, agent: { id: 'a1', status: 'done' } },
            { title: 'Linter', parentId: 't0', createdAt: 2, turnCount: 1, agent: { id: 'a2', status: 'failed' } },
            { title: 'Tester', parentId: 't0', createdAt: 3, turnCount: 1, agent: { id: 'a3', status: 'running' },
                contextTokens: 1_500 },
        ], undefined, [{
            id: 'workspace', tools: [], workspace: {
                mode: 'folder', getBranch, listFiles: async () => [], readFiles: async () => ({}),
                writeFiles: async () => ({}),
            },
        }]);
        const { container } = render(<ThreadList vm={vm} />);
        const row = getThreadRow(container, 'main');
        fireEvent.mouseEnter(row);
        const tip = await screen.findByRole('tooltip');
        await waitFor(() => expect(tip).toHaveTextContent('Branchbranch of C:\\work\\proj'));
        expect(getBranch).toHaveBeenCalledWith('C:\\work\\proj');
        expect(row).toHaveAttribute('aria-describedby', tip.id);
        expect(tip).toHaveTextContent('inC:\\work\\proj');
        expect(tip).not.toHaveTextContent('Model');
        expect(tip).toHaveTextContent(/gpt-x · High42\.0k/);
        expect(within(tip).getByRole('list', { name: 'Subagents' })).toBeInTheDocument();
        expect([...tip.querySelectorAll('li')].map(item => item.textContent))
            .toEqual(['TesterWorking1.5k', '2 completed']);

        fireEvent.mouseLeave(row);
        expect(screen.queryByRole('tooltip')).toBeNull();
    });

    it('shows folder favicons, or else initials, beside folder names', async () => {
        const readFiles = async (paths: readonly string[], folder?: string) => Object.fromEntries(paths.map(path => [
            path, folder === '/w/site' && path === 'favicon.svg' ? { content: '<svg/>' } : { content: '', error: 'No' },
        ]));
        const vm = await makeVmWithThreads([
            { title: 'a', workingFolder: '/w/agentic-react-chat' },
            { title: 'b', workingFolder: '/w/site' },
            { title: 'c', workingFolder: '/w/myProject' },
            { title: 'd', workingFolder: '/w/demo' },
        ], undefined, [{
            id: 'workspace', tools: [], workspace: {
                mode: 'folder', listFiles: async () => [], readFiles, writeFiles: async () => ({}),
            },
        }]);
        vm.setGroupByFolder(true);
        const { container } = render(<ThreadList vm={vm} />);
        const getIcons = () => [...container.querySelectorAll('.arc-thread-folder .arc-folder-icon')]
            .map(icon => icon.getAttribute('data-initials') ?? icon.getAttribute('src'));
        expect(getIcons()).toEqual(['AC', 'S', 'MP', 'D']);
        await waitFor(() => expect(getIcons()).toEqual([
            'AC', 'data:image/svg+xml;charset=utf-8,%3Csvg%2F%3E', 'MP', 'D',
        ]));

        fireEvent.error(container.querySelector('img.arc-folder-icon')!);
        expect(getIcons()).toEqual(['AC', 'S', 'MP', 'D']);
    });

    it('starts a new chat in a folder from its + button', async () => {
        const vm = await makeVmWithThreads([
            { title: 'a', turnCount: 1, workingFolder: '/w/alpha' },
            { title: 'b', turnCount: 1, workingFolder: '/w/beta' },
        ]);
        await vm.select('t1');
        vm.setGroupByFolder(true);
        const { container } = render(<ThreadList vm={vm} />);
        fireEvent.click(screen.getByRole('button', { name: 'New chat in alpha' }));
        await waitFor(() => expect(vm.active?.workingFolder).toBe('/w/alpha'));
        act(() => vm.active!.setDraftText('Hi'));
        expect(getThreadRow(container, 'New chat')).toHaveClass('arc-active');
        expect(vm.catalog.getMeta('t1')?.workingFolder).toBe('/w/beta');
        expect(screen.getByRole('button', { name: /alpha.*▾/ })).toHaveAttribute('aria-expanded', 'true');
    });

    it('Regression_2026_12_folder_initials: preserves letters outside the BMP', async () => {
        const vm = await makeVmWithThreads([{ title: 'a', workingFolder: '/w/𐐀-project' }]);
        vm.setGroupByFolder(true);
        const { container } = render(<ThreadList vm={vm} />);
        expect(container.querySelector('.arc-folder-monogram')).toHaveAttribute('data-initials', '𐐀P');
    });

    it('Regression_2026_12_corner: honors a plugin corner action being disabled', async () => {
        const vm = await makeVmWithThreads([{ title: 'a' }]);
        const onSelect = vi.fn();
        render(<ThreadList vm={vm} plugins={[{
            id: 'disabled-action',
            getCornerAction: () => ({ label: 'Unavailable', disabled: true, onSelect }),
        }]} />);
        const button = screen.getByRole('button', { name: 'Unavailable' });
        expect(button).toBeDisabled();
        fireEvent.click(button);
        expect(onSelect).not.toHaveBeenCalled();
    });

    it('Regression_2026_12_subagent_idle: refreshes a subagent idle label at its own boundary', async () => {
        vi.useFakeTimers();
        try {
            const now = Date.now();
            const vm = await makeVmWithThreads([
                { title: 'main', turnCount: 1, updatedAt: now - 100 * 86_400_000 },
                { title: 'Explorer', parentId: 't0', turnCount: 1, updatedAt: now - 60_000,
                    agent: { id: 'a1', status: 'done' } },
            ]);
            const { container } = render(<ThreadList vm={vm} />);
            await act(() => vm.select('t0'));
            fireEvent.click(getThreadRow(container, 'main'));
            expect(getThreadRow(container, 'Explorer')).toHaveTextContent('1m');
            await act(() => vi.advanceTimersByTimeAsync(500));
            await act(() => vi.advanceTimersByTimeAsync(29_500));
            expect(getThreadRow(container, 'Explorer')).toHaveTextContent('2m');
        } finally {
            vi.useRealTimers();
        }
    });

    it('show a new conversation once its prompt is started, deleted once left empty but kept with an '
        + 'unsent prompt', async () => {
        const vm = await startVm({ provider: makeMockProvider('Reply'), store: makeMemoryStore(), autoTitle: false });
        const { container } = render(<LeftSidebar vm={vm} />);
        const first = vm.active!;
        expect(getSectionsAndTitles(container)).toEqual([]);
        act(() => first.setDraftText('first'));
        expect(getSectionsAndTitles(container)).toEqual(['New chat']);
        expect(getRow(first.id)).toHaveClass('arc-active');
        expect(getRow(first.id)).toHaveClass('arc-has-draft');

        fireEvent.click(screen.getByRole('button', { name: /new chat/i }));
        await waitFor(() => expect(vm.active?.id).not.toBe(first.id));
        const second = vm.activeId!;
        expect(getSectionsAndTitles(container)).toEqual(['New chat']);
        expect(getRow(first.id)).not.toHaveClass('arc-active');

        fireEvent.click(getRow(first.id));
        await waitFor(() => expect(vm.catalog.getMeta(second)).toBeUndefined());
        expect(getSectionsAndTitles(container)).toEqual(['New chat']);
        expect(getRow(first.id)).toHaveClass('arc-active');
        expect(vm.active!.draftText).toBe('first');

        function getRow(id: string): Element {
            return container.querySelector(`.arc-thread-item[data-thread-id="${id}"]`)!;
        }
    });

    it('show Ctrl+N on unsettled threads while Ctrl is held, and Ctrl+N opens one', async () => {
        const vm = await startVm({ provider: makeMockProvider('Reply'), store: makeMemoryStore(), autoTitle: false });
        await vm.active!.send('one');
        for (const prompt of ['two', 'three']) {
            await (await vm.newThread()).send(prompt);
        }
        await vm.catalog.setSettled(vm.catalog.threads.find(thread => thread.title === 'two')!.id, true);
        const { container } = render(<ThreadList vm={vm} />);

        fireEvent.keyDown(window, { key: 'Control', ctrlKey: true });
        const rows = [...container.querySelectorAll('.arc-thread-item:not(.arc-settled)')];
        expect(rows.map(row => row.querySelector('.arc-thread-hotkey')?.textContent)).toEqual(['Ctrl+1', 'Ctrl+2']);
        expect(getThreadRow(container, 'two')).not.toHaveTextContent('Ctrl+');

        fireEvent.keyDown(window, { key: '2', ctrlKey: true });
        await waitFor(() => expect(rows[1]).toHaveClass('arc-active'));
        fireEvent.keyUp(window, { key: 'Control' });
        expect(container).not.toHaveTextContent('Ctrl+');
    });

    it('put threads in the sections of plugins, in order, or in the main section without them', async () => {
        const vm = await makeVmWithThreads([
            { title: 'main' },
            { title: 'settled', settled: true },
            { title: 'snoozed', snoozedUntil: Date.now() + 60_000, settled: true },
            { title: 'archived', archived: true, snoozedUntil: Date.now() + 60_000 },
        ]);
        await vm.catalog.setShowArchived(true);
        const { container, rerender } = render(<ThreadList vm={vm} />);
        expect(getSectionsAndTitles(container)).toEqual([
            'main', 'Settled', 'settled', 'Snoozed', 'snoozed', 'Archived', 'archived',
        ]);

        rerender(<ThreadList vm={vm} plugins={[]} />);
        expect(getSectionsAndTitles(container)).toEqual(['main', 'archived', 'settled', 'snoozed']);
        fireEvent.contextMenu(getThreadRow(container, 'settled'));
        expect(getMenuLabels()).toEqual(['Mark as unread', 'Rename', 'Delete']);
    });

    it('show compact rows in Settled, Snoozed and Archived, whose section\'s plugin restores them', async () => {
        const meta = { turnCount: 1, workingFolder: 'C:\\work', preview: 'Some preview', harness: 'mock' };
        const vm = await makeVmWithThreads([
            { title: 'main', ...meta },
            { title: 'settled', settled: true, ...meta },
            { title: 'snoozed', snoozedUntil: Date.now() + 60_000, settled: true, ...meta },
            { title: 'archived', archived: true, settled: true, ...meta },
        ]);
        await vm.catalog.setShowArchived(true);
        const { container } = render(<ThreadList vm={vm} />);
        const main = getThreadRow(container, 'main');
        expect(main).not.toHaveClass('arc-compact');
        expect(main.querySelector('.arc-thread-meta')).not.toBeNull();
        expect(within(main).getByRole('button', { name: 'Settle' })).toHaveTextContent('Settle');
        for (const [title, action] of [['settled', 'Unsettle'], ['snoozed', 'Unsnooze'], ['archived', 'Unarchive']]) {
            const row = getThreadRow(container, title);
            expect(row).toHaveClass('arc-compact');
            expect(row.querySelector('.arc-thread-meta, .arc-thread-path')).toBeNull();
            expect(row.querySelector('.arc-thread-status')).toHaveTextContent(/\d/);
            const button = within(row).getByRole('button', { name: action });
            expect(button.textContent).toBe('');
            expect(button.querySelector('svg')).not.toBeNull();
        }

        fireEvent.click(within(getThreadRow(container, 'archived')).getByRole('button', { name: 'Unarchive' }));
        await waitFor(() => expect(getSectionsAndTitles(container)).toEqual([
            'main', 'Settled', 'settled', 'archived', 'Snoozed', 'snoozed',
        ]));

        fireEvent.click(within(getThreadRow(container, 'snoozed')).getByRole('button', { name: 'Unsnooze' }));
        await waitFor(() => expect(getSectionsAndTitles(container)).toEqual([
            'main', 'Settled', 'settled', 'snoozed', 'archived',
        ]));
    });

    it('collapse and expand a section by clicking its header, which counts its threads', async () => {
        const vm = await makeVmWithThreads([
            { title: 'main' }, { title: 'a', settled: true }, { title: 'b', settled: true },
        ]);
        const { container, unmount } = render(<ThreadList vm={vm} />);
        const header = screen.getByRole('button', { name: /Settled \(2\)/ });
        expect(header).toHaveAttribute('aria-expanded', 'true');
        fireEvent.click(header);
        expect(header).toHaveAttribute('aria-expanded', 'false');
        expect(getSectionsAndTitles(container)).toEqual(['main', 'Settled']);
        unmount();

        const { container: remounted } = render(<ThreadList vm={vm} />);
        expect(getSectionsAndTitles(remounted)).toEqual(['main', 'Settled']);
        fireEvent.click(screen.getByRole('button', { name: /Settled \(2\)/ }));
        expect(getSectionsAndTitles(remounted)).toEqual(['main', 'Settled', 'a', 'b']);
    });

    it('list all sections in one tree, leaving free space above the first compact section', async () => {
        const vm = await makeVmWithThreads([
            { title: 'main' }, { title: 'settled', settled: true },
            { title: 'snoozed', snoozedUntil: Date.now() + 60_000 },
        ]);
        const { container } = render(<ThreadList vm={vm} />);
        expect(container.querySelectorAll('.arc-thread-tree')).toHaveLength(1);
        const pushedDown = [...container.querySelectorAll('.arc-thread-push-down')];
        expect(pushedDown.map(row => row.textContent)).toEqual(['Settled (1)▾']);
        expect(pushedDown[0].parentElement).toBe(getThreadRow(container, 'main').parentElement!.parentElement);
        expect(pushedDown[0].parentElement).toBe(getThreadRow(container, 'settled').parentElement!.parentElement);

        fireEvent.click(pushedDown[0]);
        expect(getSectionsAndTitles(container)).toEqual(['main', 'Settled', 'Snoozed', 'snoozed']);
        expect(screen.getByRole('button', { name: /Settled \(1\)/ })).toHaveAttribute('aria-expanded', 'false');
    });

    it('lists search hits by relevance with up to 3 snippets, showing matches in bold', async () => {
        const vm = await makeVmWithThreads([
            { title: 'agent', settled: true,
                turns: [makeTextTurn('user', 'hi'), makeTextTurn('assistant', 'Pixels: pix')] },
            { title: 'prompt',
                turns: [makeTextTurn('user', 'a\n\npix 1'), makeTextTurn('user', 'pix 2'), makeTextTurn('user', 'pix 3'),
                makeTextTurn('user', 'pix 4')] },
        ]);
        const { container } = render(<ThreadList vm={vm} />);
        await act(() => vm.catalog.setSearchQuery('pix'));
        expect(getSectionsAndTitles(container)).toEqual(['prompt', 'Settled', 'agent']);
        const snippets = [...container.querySelectorAll('.arc-thread-snippet')];
        expect(snippets.map(snippet => snippet.innerHTML)).toEqual([
            `${bold('pix')} 1`, `${bold('pix')} 2`, `${bold('pix')} 4`, `${bold('Pix')}els: ${bold('pix')}`,
        ]);
    });

    it('Regression_2026_12_search_collapse: shows counted hits without changing section collapse', async () => {
        const vm = await makeVmWithThreads([
            { title: 'main' }, { title: 'match', settled: true }, { title: 'other', settled: true },
        ]);
        const { container } = render(<ThreadList vm={vm} />);
        fireEvent.click(screen.getByRole('button', { name: /Settled \(2\)/ }));

        await act(() => vm.catalog.setSearchQuery('match'));
        const header = screen.getByRole('button', { name: /Settled \(1\)/ });
        expect(header).toHaveAttribute('aria-expanded', 'true');
        expect(header).toBeDisabled();
        expect(getSectionsAndTitles(container)).toEqual(['Settled', 'match']);

        await act(() => vm.catalog.setSearchQuery(''));
        expect(getSectionsAndTitles(container)).toEqual(['main', 'Settled']);
        expect(screen.getByRole('button', { name: /Settled \(2\)/ })).toBeEnabled();
    });

    it('snooze a thread from the menu until it wakes, showing Woke until it is opened', async () => {
        const vm = await makeVmWithThreads([{ title: 'later' }, { title: 'open' }]);
        const { container } = render(<ThreadList vm={vm} />);
        fireEvent.contextMenu(getThreadRow(container, 'later'));
        fireEvent.mouseEnter(screen.getByRole('menuitem', { name: 'Snooze' }));
        const hourItem = screen.getByRole('menuitem', { name: /^1 hour \(/ });
        const before = Date.now();
        fireEvent.click(hourItem);
        await waitFor(() => expect(getSectionsAndTitles(container)).toEqual(['open', 'Snoozed', 'later']));
        const laterId = vm.catalog.threads.find(thread => thread.title === 'later')!.id;
        expect(vm.catalog.threads.find(thread => thread.id === laterId)!.snoozedUntil)
            .toBeGreaterThanOrEqual(before + 3_600_000);

        await act(() => vm.catalog.update(laterId, { snoozedUntil: Date.now() + 30 }));
        await waitFor(() => expect(getSectionsAndTitles(container)).toEqual(['later', 'open']));
        expect(getThreadRow(container, 'later').querySelector('.arc-woke')).toHaveTextContent('Woke');
        await act(() => vm.select(laterId));
        await waitFor(() => expect(getThreadRow(container, 'later').querySelector('.arc-woke')).toBeNull());
        expect(vm.catalog.threads.find(thread => thread.id === laterId)!.snoozedUntil).toBeUndefined();
    });

    it('move working threads to a Working section if the user chooses', async () => {
        let release!: () => void;
        const released = new Promise<void>(resolve => {
            release = resolve;
        });
        const provider: InferenceProvider = {
            id: 'mock',
            async *streamChat() {
                await released;
                yield { kind: 'content', text: 'Reply' };
            },
        };
        const vm = await makeVmWithThreads([{ title: 'idle' }], provider);
        vm.settings.set(GROUP_WORKING_SETTING, true);
        const thread = await vm.newThread();
        const { container } = render(<ThreadList vm={vm} />);
        const sent = thread.send('busy');
        await waitFor(() => expect(getSectionsAndTitles(container)).toEqual(['idle', 'Working', 'busy']));
        await act(async () => {
            release();
            await sent;
        });
        expect(getSectionsAndTitles(container)).toEqual(['busy', 'idle']);
    });

    it('offer the snooze times of the setting, pointing out ones it does not understand', async () => {
        const vm = await makeVmWithThreads([{ title: 'a' }]);
        render(<SettingsView vm={vm} />);
        const field = screen.getByRole('textbox', { name: 'Snooze times' });
        expect(field).toHaveValue('1 hour, 3 hours, 1 day, 9am, Sat 9am, Mon 9am');
        fireEvent.change(field, { target: { value: '2 hours, someday' } });
        fireEvent.blur(field);
        expect(screen.getByText('Not understood: someday')).toBeInTheDocument();

        const { container } = render(<ThreadList vm={vm} />);
        fireEvent.contextMenu(getThreadRow(container, 'a'));
        fireEvent.mouseEnter(screen.getByRole('menuitem', { name: 'Snooze' }));
        const submenu = screen.getAllByRole('menu')[1];
        expect(within(submenu).getAllByRole('menuitem').map(item => item.textContent)).toEqual([
            expect.stringMatching(/^2 hours \(/),
        ]);

        fireEvent.change(field, { target: { value: 'someday' } });
        fireEvent.blur(field);
        const snooze = screen.getByRole('menuitem', { name: 'Snooze' });
        expect(snooze).toHaveAttribute('aria-disabled', 'true');
        fireEvent.mouseEnter(snooze);
        expect(screen.getAllByRole('menu')).toHaveLength(1);
    });

    /** Makes a view model of conversations with `metas` (ids `t0`, `t1`...), loaded but with none
     *  selected. */
    async function makeVmWithThreads(
        metas: ReadonlyArray<Partial<ThreadMeta> & { turns?: ChatTurn[] }>,
        provider = makeMockProvider('Reply'),
        plugins: readonly ToolPlugin[] = [],
    ): Promise<ArcViewModel> {
        const store = makeMemoryStore();
        for (const [index, { turns, ...meta }] of metas.entries()) {
            const id = `t${index}`;
            await store.saveThreadMeta({
                id, title: '', createdAt: 0, updatedAt: metas.length - index, turnCount: 1, ...meta,
            });
            if (turns) {
                await store.saveTurns(id, turns);
            }
        }
        const vm = new ArcViewModel({
            provider, store, plugins, autoTitle: false, settingsStorage: makeMemorySettingsStorage(),
        });
        // Unlike `init`, which would select a conversation
        await vm.settings.load();
        await vm.models.load();
        await vm.catalog.refresh();
        return vm;
    }

    /** Gets the section dividers and thread titles of `container`, from the top. */
    function getSectionsAndTitles(container: HTMLElement): string[] {
        const elements = container.querySelectorAll('.arc-thread-divider-label, .arc-thread-item .arc-thread-title');
        return [...elements].map(element => element.textContent ?? '');
    }

    function getThreadRow(container: HTMLElement, title: string): HTMLElement {
        const rows = [...container.querySelectorAll<HTMLElement>('.arc-thread-item')];
        const row = rows.find(item => item.querySelector('.arc-thread-title')?.textContent === title);
        if (!row) {
            throw new Error(`No thread row titled ${title}`);
        }
        return row;
    }
});

/** Makes a view model with settings in memory and initializes it, which selects the latest
 *  conversation, or else a new one. */
async function startVm(options: ArcViewModelOptions): Promise<ArcViewModel> {
    const vm = new ArcViewModel({ settingsStorage: makeMemorySettingsStorage(), ...options });
    await vm.init();
    return vm;
}

/** Makes a provider whose first reply works until it is stopped, and whose later replies are
 *  `reply`. */
function makeBusyProvider(reply: string): InferenceProvider {
    let calls = 0;
    return {
        id: 'busy',
        async *streamChat({ signal }) {
            calls += 1;
            if (calls === 1) {
                yield { kind: 'content', text: 'Working' };
                await new Promise(resolve => signal!.addEventListener('abort', resolve, { once: true }));
                return;
            }
            yield { kind: 'content', text: reply };
            yield { kind: 'done', finish: 'stop', metrics: {} };
        },
    };
}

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

/** Gets the labels of the top level of the open context menu. */
function getMenuLabels(): string[] {
    const items = [...document.querySelector('.arc-context-menu')!.children].filter(item => item.role === 'menuitem');
    return items.map(item => item.textContent ?? '');
}

/** Gets the HTML of `text` in bold, as `m.Span` renders it. */
function bold(text: string): string {
    return `<b class="h-Span b">${text}</b>`;
}

/** Lists the labels of a native select or a popup listbox. */
function listOptions(list: HTMLElement): string[] {
    return within(list).getAllByRole('option').map(option => option.textContent ?? '');
}

/** Lists the accessible names of the options of a popup listbox. */
function listOptionNames(list: HTMLElement): string[] {
    return within(list).getAllByRole('option').map(option => option.getAttribute('aria-label') ?? '');
}

/** Chooses a model in the prompt area's model picker, opening it if needed. */
function pickModel(label: string): void {
    if (!screen.queryByRole('dialog', { name: 'Model and effort' })) {
        fireEvent.click(screen.getByTitle('Model and effort'));
    }
    fireEvent.click(within(screen.getByRole('listbox', { name: 'Model' })).getByRole('option', { name: label }));
}

/** Picks the option labeled `label` in a `<select>`. */
function selectOption(select: HTMLElement, label: string): void {
    const option = within(select).getByRole('option', { name: label });
    fireEvent.change(select, { target: { value: option.getAttribute('value') } });
}

describe('Slot', () => {
    it('shows the contents of every ambient ChatConfig, outer first, calling functions with its context', () => {
        const meta = { id: 't1', title: 'Hello' } as ThreadMeta;
        render(
            <ChatConfig slots={{ 'threadList.item': 'outer;', 'question.footer': 'unrelated' }}>
                <ChatConfig slots={{ 'threadList.item': [c => `inner ${c.meta.title};`, 'last'] }}>
                    <div data-testid="slot"><Slot name="threadList.item" context={{ meta }} /></div>
                </ChatConfig>
            </ChatConfig>,
        );
        expect(screen.getByTestId('slot').textContent).toBe('outer;inner Hello;last');
    });

    it("tells what is wrong with a conversation's files", async () => {
        const store = makeMemoryStore();
        const loadWindow = store.loadWindow.bind(store);
        store.loadWindow = async (id, options) => ({
            ...await loadWindow(id, options), damage: { folder: 'C:/chats/x', problems: ['Bad line', 'Bad notes'] },
        });
        const vm = await startVm({ provider: makeMockProvider(), store, autoTitle: false });
        const thread = vm.getThread('stored');
        await thread.load();
        render(<ThreadTranscript thread={thread} />);
        await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent(/C:\/chats\/x:• Bad line• Bad notes$/));

        store.loadWindow = () => Promise.reject(new Error('Disk is offline'));
        const other = vm.getThread('other');
        await expect(other.load()).rejects.toThrow('Disk is offline');
        cleanup();
        render(<ThreadTranscript thread={other} />);
        expect(screen.getByRole('alert')).toHaveTextContent("can't be loaded:• Disk is offline");
        store.loadWindow = loadWindow;
        await act(() => other.load());
        expect(screen.queryByRole('alert')).toBeNull();
    });

    it('shows nothing for a slot without contents', () => {
        render(<div data-testid="slot"><Slot name="question.footer" /></div>);
        expect(screen.getByTestId('slot').textContent).toBe('');
    });

    it('shows the slots of the prompt area, transcript, thread list, model picker and settings', async () => {
        const vm = await startVm({ provider: makeMockProvider('Reply'), store: makeMemoryStore(), autoTitle: false });
        const thread = vm.active!;
        const slots: Slots = {
            'prompt.above': 'above;', 'prompt.toolbar.start': 'start;', 'prompt.toolbar.end': ';end',
            'transcript.top': 'top;', 'transcript.bottom': 'bottom;', 'transcript.empty': c => `empty ${c.thread.id};`,
            'threadList.item': c => `item ${c.meta.title};`, 'settings.top': c => `settings of ${c.vm === vm};`,
            'modelPicker.footer': 'footer;',
        };
        const { container } = render(
            <ChatConfig slots={slots}>
                <SettingsView vm={vm} />
                <ThreadList vm={vm} />
                <ThreadTranscript thread={thread} />
                <PromptArea thread={thread} />
            </ChatConfig>,
        );
        const transcript = container.querySelector('.arc-thread-transcript')!;
        expect(transcript).toHaveTextContent(`empty ${thread.id};`);
        await act(() => thread.send('Hello'));
        await waitFor(() => expect(transcript).toHaveTextContent(/^top;.*Reply.*bottom;$/));
        expect(container.querySelector('.arc-prompt-area')).toHaveTextContent(/^above;/);
        expect(container.querySelector('.arc-prompt-area-toolbar')).toHaveTextContent(/^start;.*;end$/);
        expect(container.querySelector('.arc-thread-item')).toHaveTextContent(/item Hello;$/);
        expect(screen.getByRole('region', { name: 'Settings' })).toHaveTextContent(/^Settingssettings of true;/);
        fireEvent.click(screen.getByTitle('Model and effort'));
        expect(screen.getByRole('dialog', { name: 'Model and effort' })).toHaveTextContent(/footer;$/);
    });
});

describe('view options', () => {
    it('hides the model picker of a PromptArea, and its pictures, when asked', async () => {
        const vm = await startVm({ provider: makeMockProvider(), store: makeMemoryStore() });
        const thread = vm.active!;
        const { unmount } = render(<PromptArea thread={thread} />);
        expect(screen.getByTitle('Model and effort')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Attach picture' })).toBeInTheDocument();
        unmount();

        render(<PromptArea thread={thread} showModelPicker={false} allowPictures={false} />);
        expect(screen.queryByTitle('Model and effort')).toBeNull();
        expect(screen.queryByRole('button', { name: 'Attach picture' })).toBeNull();
        const picture = new File(['x'], 'a.png', { type: 'image/png' });
        fireEvent.paste(screen.getByRole('textbox', { name: /message/i }), {
            clipboardData: { items: [{ kind: 'file', type: 'image/png', getAsFile: () => picture }], files: [] },
        });
        await new Promise(resolve => setTimeout(resolve, 20));
        expect(thread.draftPictures).toEqual([]);
    });

    it('shows only the turns that a ThreadTranscript\'s turnFilter accepts, e.g. one at a time', async () => {
        const vm = await startVm({ provider: makeMockProvider('Reply'), store: makeMemoryStore(), autoTitle: false });
        const thread = vm.active!;
        await thread.send('First question');
        await thread.send('Second question');
        const indexes: number[] = [];
        const secondIndex = thread.turns.findIndex(turn => getTurnText(turn) === 'Second question');
        const { container, rerender } = render(<ThreadTranscript thread={thread} turnFilter={(turn, index) => {
            indexes.push(index);
            return index < secondIndex;
        }} />);
        const transcript = container.querySelector('.arc-thread-transcript')!;
        expect(transcript).toHaveTextContent('First question');
        expect(transcript).not.toHaveTextContent('Second question');
        expect(new Set(indexes)).toEqual(new Set(thread.turns.keys()));
        rerender(<ThreadTranscript thread={thread} turnFilter={(turn, index) => index >= secondIndex} />);
        expect(transcript).toHaveTextContent('Second question');
        expect(transcript).not.toHaveTextContent('First question');
    });
});

describe('AgentChat slots', () => {
    it('shows the slots of the sidebars, the toolbars and the bottom tray', async () => {
        const vm = await startVm({ provider: makeMockProvider(), store: makeMemoryStore(), autoTitle: false });
        const thread = vm.active!;
        act(() => {
            thread.setBottomTrayOpen(true);
            thread.panes.setOpen('right', true);
        });
        const slots: Slots = {
            'sidebar.top': c => `top of ${c.vm === vm};`, 'sidebar.bottom': 'sidebar bottom;',
            'settingsToolbar.items': 'settings item;', 'chatToolbar.start': c => `start ${c.thread.id};`,
            'chatToolbar.end': ';end', 'rightSidebar.top': 'right top;', 'rightSidebarMenu.items': 'menu item;',
            'bottomTray.toolbar': 'tray tool;',
        };
        const { container } = render(<ChatConfig slots={slots}><AgentChat vm={vm} /></ChatConfig>);
        const sidebar = container.querySelector('.arc-left-sidebar')!;
        expect(sidebar).toHaveTextContent(/top of true;.*sidebar bottom;settings item;$/);
        expect(container.querySelector('.arc-chat-toolbar')).toHaveTextContent(new RegExp(`^start ${thread.id};;end$`));
        expect(container.querySelector('.arc-right-sidebar')).toHaveTextContent(/^right top;.*menu item;/);
        expect(container.querySelector('.arc-bottom-tray .arc-pane-group-head')).toHaveTextContent('tray tool;');
    });
});

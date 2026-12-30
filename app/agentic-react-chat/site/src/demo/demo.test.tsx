import '@testing-library/jest-dom/vitest';
import 'fake-indexeddb/auto';
import { initUi, m, useClipboard } from '@loyc/hydral/react';
import { htmlHead } from '@loyc/hydral-html';
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { ArcViewModel, ChatConfig, makeMemorySettingsStorage, makeMemoryStore, Slot } from 'agentic-react-chat';

import { DemoControls } from './DemoControls.js';
import { getDefaultSettings, useDemoSettings, type WidgetSetId } from './demo-settings.js';
import { makeEasterEggConfig } from './easter-eggs.js';
import { LiveDemo } from './LiveDemo.js';
import { CustomerServiceView } from './views/CustomerServiceView.js';
import { DefaultView } from './views/DefaultView.js';
import { PROJECTS, ProjectsView } from './views/ProjectsView.js';
import { WizardView } from './views/WizardView.js';
import { DEMO_THEMES } from './themes.js';
import { useWidgetSet, WidgetStage, WidgetTheme } from './widget-sets.js';

vi.mock('@loyc/hydral-html-3d', () => {
    throw new Error('Stage download failed');
});

afterEach(() => {
    cleanup();
    localStorage.clear();
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    initUi({ heads: htmlHead });
});

describe('Homepage demo', () => {
    it('navigates wizard steps and follows a new prompt sent from an earlier step', async () => {
        const vm = await startVm();
        const thread = vm.active!;
        await thread.send('First question');
        await thread.send('Second question');
        render(<WizardView vm={vm} gate="Model gate" placeholder="Message" />);
        expect(screen.getByText('Second question')).toBeInTheDocument();
        fireEvent.click(screen.getByRole('button', { name: /Previous/ }));
        expect(screen.getByText('First question', { selector: '.arc-user-bubble' })).toBeInTheDocument();
        expect(screen.queryByText('Second question')).toBeNull();
        fireEvent.click(screen.getByRole('button', { name: /Next/ }));
        expect(screen.getByText('Second question')).toBeInTheDocument();
        fireEvent.click(screen.getByRole('button', { name: /Previous/ }));
        fireEvent.change(screen.getByRole('textbox', { name: /Message/ }), { target: { value: 'Third question' } });
        fireEvent.keyDown(screen.getByRole('textbox', { name: /Message/ }), { key: 'Enter' });
        await screen.findByText('Third question');
        expect(screen.getByText('Step 3 of 3')).toBeInTheDocument();
        expect(screen.queryByText('First question', { selector: '.arc-user-bubble' })).toBeNull();
        await waitFor(() => expect(thread.isBusy).toBe(false));
        await vm.dispose();
    });

    it('loads the preceding wizard step across a stored page boundary', async () => {
        const vm = await startVm();
        const thread = vm.active!;
        await thread.send('Older question');
        await thread.send('Newer question');
        const reloaded = await startVm(vm.catalog.store, 2);
        render(<WizardView vm={reloaded} gate="Model gate" placeholder="Message" />);
        fireEvent.click(screen.getByRole('button', { name: /Previous/ }));
        await screen.findByText('Older question');
        expect(screen.queryByText('Newer question')).toBeNull();
        await reloaded.dispose();
        await vm.dispose();
    });

    it('creates conversations in each project and shares selection with the other views', async () => {
        const vm = await startVm();
        const { rerender } = render(<ProjectsView vm={vm} gate="Model gate" placeholder="Message" />);
        fireEvent.click(screen.getByRole('button', { name: 'Project Barbarosa' }));
        await waitFor(() => expect(vm.active?.workingFolder).toBe(PROJECTS[1].folder));
        await act(() => vm.active!.send('Barbarosa question'));
        const barbarosaId = vm.activeId;
        fireEvent.click(screen.getByRole('button', { name: 'Project Charlie' }));
        await waitFor(() => expect(vm.active?.workingFolder).toBe(PROJECTS[2].folder));
        fireEvent.click(screen.getByRole('button', { name: 'New chat' }));
        expect(vm.active?.workingFolder).toBe(PROJECTS[2].folder);
        fireEvent.click(screen.getByRole('button', { name: 'Project Barbarosa' }));
        await waitFor(() => expect(vm.activeId).toBe(barbarosaId));
        rerender(<CustomerServiceView vm={vm} gate="Model gate" placeholder="Message" />);
        openChatIfCollapsed();
        expect(screen.getByText('Barbarosa question')).toBeInTheDocument();
        await vm.dispose();
    });

    it.each([DefaultView, WizardView, CustomerServiceView, ProjectsView])(
        'shows the model gate in an empty conversation (%#)', async View => {
            vi.stubGlobal('matchMedia', () => ({ matches: false }));
            const vm = await startVm();
            render(<View vm={vm} gate={<button>Load model</button>} placeholder="Message" />);
            openChatIfCollapsed();
            expect(screen.getByRole('button', { name: 'Load model' })).toBeInTheDocument();
            await vm.dispose();
        },
    );

    it('replaces and restores registry widgets when switching between HTML and Retro 95', () => {
        function Widgets(p: { retro: boolean }) {
            const { set } = useWidgetSet(p.retro ? 'retro' : 'html');
            return <div key={set}><m.Button>Example</m.Button></div>;
        }
        const { rerender } = render(<Widgets retro={false} />);
        expect(screen.getByRole('button')).not.toHaveClass('w95-btn');
        rerender(<Widgets retro />);
        expect(screen.getByRole('button')).toHaveClass('w95-btn');
        rerender(<Widgets retro={false} />);
        expect(screen.getByRole('button')).not.toHaveClass('w95-btn');
    });

    it('loads and installs the MUI widget set on demand', async () => {
        function Widgets() {
            const { set } = useWidgetSet('mui');
            return (
                <WidgetTheme key={set} set={set} theme={DEMO_THEMES.default.light}>
                    <m.Button>Example</m.Button>
                </WidgetTheme>
            );
        }
        render(<Widgets />);
        expect(screen.getByRole('button')).not.toHaveClass('MuiButton-root');
        await waitFor(() => expect(screen.getByRole('button')).toHaveClass('MuiButton-root'), { timeout: 15000 });
    });

    it.each(['native', 'terminal'] as const)('shows the same conversation in the %s set, beside HTML controls',
        async set => {
            stubLayoutApis();
            const vm = await startVm();
            await vm.active!.send('Which head is this?');
            const { container, rerender } = render(<Demo vm={vm} wanted={set} />);
            const chat = () => container.querySelector('.chat')!;
            expect(chat().querySelector('.arc-shell')).not.toBeNull();
            await waitFor(() => expect(container.querySelector(`.set-${set}`)).toHaveTextContent('A reply.'),
                { timeout: 15000 });
            expect(chat()).toHaveTextContent('Which head is this?');
            expect(chat().querySelector('.arc-shell, .h-Button')).toBeNull();
            expect(screen.getByRole('button', { name: 'Page button' })).toHaveClass('h-Button');
            await act(() => vm.active!.send('And now?'));
            await waitFor(() => expect(chat()).toHaveTextContent('And now?'));

            rerender(<Demo vm={vm} wanted="html" />);
            expect(chat().querySelector('.arc-shell')).toHaveTextContent('And now?');
            await vm.dispose();
        }, 20000);

    it('Bug_2026_12_NativeClipboard copies text through the browser in the Native demo', async () => {
        stubLayoutApis();
        const writeText = vi.fn().mockResolvedValue(undefined);
        Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
        function CopyButton() {
            const clipboard = useClipboard();
            return <m.Button onClick={() => clipboard.writeText('Copied text')}>Copy text</m.Button>;
        }
        function Widgets() {
            const { set } = useWidgetSet('native');
            return <div key={set} data-set={set}>
                <WidgetStage set={set} theme={DEMO_THEMES.default.light}><CopyButton /></WidgetStage>
            </div>;
        }
        try {
            const { container } = render(<Widgets />);
            await waitFor(() => expect(container.querySelector('[data-set=native]')).not.toBeNull());
            fireEvent.click(screen.getByRole('button', { name: 'Copy text' }));
            expect(writeText).toHaveBeenCalledWith('Copied text');
        } finally {
            Reflect.deleteProperty(navigator, 'clipboard');
        }
    });

    it('keeps the controls usable while the terminal shows the chat', async () => {
        stubLayoutApis();
        vi.stubGlobal('IntersectionObserver', class {
            observe() {}
            disconnect() {}
        });
        localStorage.setItem('arc-site-demo-settings', JSON.stringify({ widgets: 'terminal', easterEggs: true }));
        const { container } = render(<LiveDemo />);
        const terminal = await screen.findByRole('application', { name: /Terminal/ }, { timeout: 15000 });
        await waitFor(() => expect(terminal).toHaveTextContent('Load Falcon'));
        for (const view of ['Wizard', 'Projects', 'Customer Service']) {
            fireEvent.click(screen.getByRole('radio', { name: view }));
            const text = { Wizard: 'Start over', Projects: 'Project Barbarosa' }[view] ?? 'Chat with us!';
            await waitFor(() => expect(container.querySelector('.demo-terminal')).toHaveTextContent(text));
        }
        fireEvent.click(screen.getByRole('radio', { name: 'HTML' }));
        expect(container.querySelector('.demo-terminal')).toBeNull();
        expect(container.querySelector('.fake-co')).toBeInTheDocument();
    }, 20000);

    it('Bug_2026_12_MuiControls keeps the controls in HTML while MUI draws the window', async () => {
        stubLayoutApis();
        vi.stubGlobal('IntersectionObserver', class {
            observe() {}
            disconnect() {}
        });
        const { container } = render(<LiveDemo />);
        fireEvent.click(screen.getByRole('radio', { name: 'MUI' }));
        await waitFor(() => expect(container.querySelector('.demo-menubar .MuiButton-root')).not.toBeNull(),
            { timeout: 15000 });
        expect(container.querySelector('.demo-body .MuiButton-root')).not.toBeNull();
        expect(screen.getByRole('radio', { name: 'MUI' })).toBeChecked();
        expect(screen.getByRole('radio', { name: 'MUI' })).toHaveClass('h-option');
        expect(container.querySelector('.demo-controls [class*=Mui]')).toBeNull();
    }, 20000);

    it('groups the widget sets by platform, with only the chosen one checked', () => {
        const onChange = vi.fn();
        render(<DemoControls settings={{ ...getDefaultSettings(), widgets: 'native' }} onChange={onChange} />);
        const sets = within(screen.getByRole('group', { name: 'Widget set' }));
        const labels = ['Browser', 'Phone', 'Terminal'].map(name =>
            within(sets.getByRole('radiogroup', { name })).getAllByRole('radio').map(radio => radio.textContent));
        expect(labels).toEqual([['HTML', 'MUI', '3D', 'Retro 95'], ['React Native'], ['Text UI']]);
        expect(sets.getByRole('radio', { checked: true })).toHaveTextContent('React Native');
        fireEvent.click(sets.getByRole('radio', { name: 'Text UI' }));
        expect(onChange).toHaveBeenCalledWith({ widgets: 'terminal' });
    });

    it('starts with the sidebar closed on a phone', async () => {
        vi.stubGlobal('matchMedia', () => ({ matches: false }));
        const vm = await startVm();
        render(<DefaultView vm={vm} gate="Model gate" placeholder="Message" isPhone />);
        expect(screen.getByRole('button', { name: 'Show sidebar' })).toBeInTheDocument();
        await vm.dispose();
    });

    it('explains the extension point in the tooltip of its Easter egg', () => {
        render(<ChatConfig {...makeEasterEggConfig()}><Slot name="question.footer" /></ChatConfig>);
        expect(screen.getByRole('img', { name: "ChatConfig.slots['question.footer']" })).toHaveAttribute('title',
            "This demonstrates the extension point `ChatConfig.slots['question.footer']`, which is a place for an "
            + "app's own elements at the bottom of each question that the agent asks the user.");
    });

    it('Regression_2026_12_8 falls back to HTML and reports a failed 3D widget download', async () => {
        const { result } = renderHook(() => useWidgetSet('3d'));
        await waitFor(() => expect(result.current.error).toBeTruthy());
        expect(result.current.set).toBe('html');
    });

    it('Regression_2026_12_5 validates persisted settings instead of accepting non-boolean values', () => {
        localStorage.setItem('arc-site-demo-settings', JSON.stringify({
            view: 'missing', widgets: 'retro', theme: 'paper', mode: 'dim', allowNotes: 'false', showMenu: 0,
            easterEggs: [],
        }));
        const { result } = renderHook(useDemoSettings);
        expect(result.current[0]).toEqual({
            view: 'default', widgets: 'retro', theme: 'paper', mode: 'light', allowNotes: true, showMenu: true,
            easterEggs: false,
        });
    });

    it('defaults to the Christmas theme in December only, and saves only the settings chosen', () => {
        vi.useFakeTimers({ toFake: ['Date'] });
        vi.setSystemTime(new Date(2026, 11, 20));
        const december = renderHook(useDemoSettings).result;
        expect(december.current[0].theme).toBe('christmas');
        act(() => december.current[1]({ view: 'wizard' }));
        act(() => december.current[1]({ mode: 'dark' }));
        expect(JSON.parse(localStorage.getItem('arc-site-demo-settings')!)).toEqual({ view: 'wizard', mode: 'dark' });
        vi.setSystemTime(new Date(2027, 0, 2));
        const january = renderHook(useDemoSettings).result;
        expect(january.current[0]).toMatchObject({ view: 'wizard', mode: 'dark', theme: 'default' });
    });

    it('turns features on and off with push buttons', () => {
        const onChange = vi.fn();
        render(<DemoControls settings={getDefaultSettings()} onChange={onChange} />);
        const button = screen.getByRole('button', { name: 'Easter eggs' });
        expect(button).toHaveAttribute('aria-pressed', 'false');
        fireEvent.click(button);
        expect(onChange).toHaveBeenCalledWith({ easterEggs: true });
    });

    it('opens the support chat from its launcher, without the buttons beside blocks, and minimizes it', async () => {
        const vm = await startVm();
        await vm.active!.send('Hello');
        render(<CustomerServiceView vm={vm} gate="Model gate" placeholder="Message" />);
        expect(screen.queryByRole('textbox', { name: 'Message' })).toBeNull();
        fireEvent.click(screen.getByRole('button', { name: 'Chat with us' }));
        const block = screen.getByText('A reply.').closest<HTMLElement>('.arc-block')!;
        fireEvent.mouseEnter(block);
        expect(screen.queryByRole('button', { name: 'Collapse block' })).toBeNull();
        fireEvent.click(screen.getByRole('button', { name: 'Minimize chat' }));
        expect(screen.queryByRole('textbox', { name: 'Message' })).toBeNull();
        expect(screen.getByRole('button', { name: 'Chat with us' })).toBeInTheDocument();
        await vm.dispose();
    });

    it('keeps settings usable when browser storage is blocked', () => {
        vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => { throw new Error('Blocked'); });
        vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new Error('Blocked'); });
        const { result } = renderHook(useDemoSettings);
        act(() => result.current[1]({ view: 'wizard' }));
        expect(result.current[0].view).toBe('wizard');
    });

    it('Regression_2026_12_6 keeps the customer-service draft while confirming an IME composition', async () => {
        const vm = await startVm();
        render(<CustomerServiceView vm={vm} gate="Model gate" placeholder="Message" />);
        openChatIfCollapsed();
        const input = screen.getByRole('textbox', { name: 'Message' });
        fireEvent.change(input, { target: { value: 'こんにちは' } });
        fireEvent.keyDown(input, { key: 'Enter', isComposing: true });
        expect(input).toHaveValue('こんにちは');
        expect(vm.active!.isBusy).toBe(false);
        fireEvent.keyDown(input, { key: 'Enter' });
        await screen.findByText('こんにちは');
        await waitFor(() => expect(vm.active!.isBusy).toBe(false));
        await vm.dispose();
    });

    it('Regression_2026_12_7 returns to a chat when switching from Settings to a custom view', async () => {
        vi.stubGlobal('matchMedia', () => ({ matches: false }));
        vi.stubGlobal('IntersectionObserver', class {
            observe() {}
            disconnect() {}
        });
        const { container } = render(<LiveDemo />);
        await screen.findByRole('button', { name: /Load Falcon/ });
        fireEvent.click(await screen.findByRole('button', { name: 'Settings' }));
        await screen.findByRole('region', { name: 'Settings' });
        fireEvent.click(screen.getByRole('radio', { name: 'Wizard' }));
        await waitFor(() => expect(container.querySelector('.demo-wizard-title')).not.toHaveTextContent('Settings'));
        expect(screen.getByRole('button', { name: /Load Falcon/ })).toBeInTheDocument();
    });
});

/** The demo's chat in a widget set, beside a button of the page. */
function Demo(p: { vm: ArcViewModel; wanted: WidgetSetId }) {
    const { set } = useWidgetSet(p.wanted);
    return (
        <div key={set} className={`set-${set}`}>
            <m.Button>Page button</m.Button>
            <div className="chat">
                <WidgetStage set={set} theme={DEMO_THEMES.default.light}>
                    <DefaultView vm={p.vm} gate="Model gate" placeholder="Message" />
                </WidgetStage>
            </div>
        </div>
    );
}

/** Stubs what jsdom lacks of the APIs that tell about layout. */
function stubLayoutApis() {
    class Observer {
        observe() {}
        unobserve() {}
        disconnect() {}
    }
    vi.stubGlobal('matchMedia', () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
    vi.stubGlobal('ResizeObserver', Observer);
    vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(700);
}

/** Opens the customer-service chat if its launcher is showing. */
function openChatIfCollapsed() {
    const launcher = screen.queryByRole('button', { name: 'Chat with us' });
    if (launcher) {
        fireEvent.click(launcher);
    }
}

/** Makes the homepage's view model with an in-memory store and an immediate mock reply. */
async function startVm(store = makeMemoryStore(), windowSize = 20) {
    const vm = new ArcViewModel({
        provider: {
            id: 'demo-test',
            getCapabilities: () => ({ supportsVision: false }),
            async *streamChat() {
                yield { kind: 'content' as const, text: 'A reply.' };
                yield { kind: 'done' as const, finish: 'stop' as const, metrics: {} };
            },
        },
        store,
        windowSize,
        settingsStorage: makeMemorySettingsStorage(),
        autoTitle: false,
        initialWorkingFolder: PROJECTS[0].folder,
    });
    await vm.init();
    return vm;
}

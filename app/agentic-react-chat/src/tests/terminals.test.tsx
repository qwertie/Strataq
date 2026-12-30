import '@testing-library/jest-dom/vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { AgentChat } from '../components/AgentChat.js';
import { ArcViewModel, type ArcViewModelOptions } from '../core/ArcViewModel.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { makeTerminalHost, type Pty, type SpawnPty } from '../backend/terminal-host.js';
import type { MessageSocket } from '../socket.js';
import { makeMemoryStore } from '../store/memory-store.js';
import { makeMemorySettingsStorage } from '../store/settings-store.js';
import { makeRemoteTerminals } from '../terminals/remote-terminals.js';
import type { TerminalBackend, TerminalSession } from '../terminals/terminal-types.js';
import type { AgentHarness, HarnessBilling } from '../types.js';

afterEach(() => {
    cleanup();
    localStorage.clear();
});

// jsdom can't draw xterm.js's canvas, and has no ResizeObserver
vi.mock('@xterm/xterm', () => ({
    Terminal: class {
        cols = 80;
        rows = 24;
        loadAddon() {}
        open() {}
        write() {}
        onData = () => ({ dispose() {} });
        onResize = () => ({ dispose() {} });
        dispose() {}
    },
}));
vi.mock('@xterm/addon-fit', () => ({ FitAddon: class { fit() {} } }));
globalThis.ResizeObserver ??= class {
    observe() {}
    unobserve() {}
    disconnect() {}
};

describe('makeTerminalHost and makeRemoteTerminals', () => {
    it('starts a shell, passes keys and output, and replays recent output to a later attachment', async () => {
        const { backend, ptys, spawn } = makeRemoteSetup();
        const first = attach(backend.open({ id: 'a', cwd: '/repo', cols: 80, rows: 24 }));
        await vi.waitFor(() => expect(ptys).toHaveLength(1));
        expect(spawn.mock.calls[0][2]).toMatchObject({ cwd: '/repo', cols: 80, rows: 24 });
        ptys[0].emit('hello ');
        first.session.write('ls\r');
        await vi.waitFor(() => expect(ptys[0].written).toEqual(['ls\r']));
        await vi.waitFor(() => expect(first.output()).toBe('hello '));

        first.session.detach();
        ptys[0].emit('world');
        const second = attach(backend.open({ id: 'a', cols: 100, rows: 30 }));
        await vi.waitFor(() => expect(second.output()).toBe('hello world'));
        expect(ptys).toHaveLength(1);
        expect(ptys[0].sizes).toEqual([[100, 30]]);
        expect(first.output()).toBe('hello ');
    });

    it('Regression_2026_12_A gives a quick reattachment the recent output once', async () => {
        const { backend, ptys } = makeRemoteSetup();
        const setup = attach(backend.open({ id: 'a', cols: 80, rows: 24 }));
        await vi.waitFor(() => expect(ptys).toHaveLength(1));
        ptys[0].emit('ready');
        await vi.waitFor(() => expect(setup.output()).toBe('ready'));
        setup.session.detach();
        // As React's StrictMode does: attach, detach and attach again at once
        backend.open({ id: 'a', cols: 80, rows: 24 }).detach();
        const view = attach(backend.open({ id: 'a', cols: 80, rows: 24 }));
        await new Promise(resolve => setTimeout(resolve, 10));
        expect(view.output()).toBe('ready');
    });

    it('Regression_2026_12_B starts one shell when two connections open the same terminal together', async () => {
        const { backend, connect, ptys } = makeRemoteSetup();
        const other = makeRemoteTerminals({ connect });
        const first = attach(backend.open({ id: 'shared', cols: 80, rows: 24 }));
        const second = attach(other.open({ id: 'shared', cols: 80, rows: 24 }));
        await new Promise(resolve => setTimeout(resolve, 10));
        expect(ptys).toHaveLength(1);
        ptys[0].emit('shared output');
        await vi.waitFor(() => {
            expect(first.output()).toBe('shared output');
            expect(second.output()).toBe('shared output');
        });
    });

    it('Regression_2026_12_C does not start a queued shell after the host closes', async () => {
        const { backend, host, ptys } = makeRemoteSetup();
        backend.open({ id: 'a', cols: 80, rows: 24 });
        host.close();
        await new Promise(resolve => setTimeout(resolve, 10));
        expect(ptys).toHaveLength(0);
    });

    it('Regression_2026_12_D ignores queued input after its connection closes', async () => {
        const spawn = vi.fn<SpawnPty>(() => new FakePty());
        const host = makeTerminalHost({ spawn });
        const [client, server] = makeSocketPair();
        host.serve(server);
        client.send(JSON.stringify({ type: 'open', id: 'a', attachment: 1, cols: 80, rows: 24 }));
        client.close();
        await new Promise(resolve => setTimeout(resolve, 10));
        expect(spawn.mock.calls.length).toBe(0);
    });

    it('reports a shell\'s exit, and kills one', async () => {
        const { backend, ptys } = makeRemoteSetup();
        const view = attach(backend.open({ id: 'a', cols: 80, rows: 24 }));
        await vi.waitFor(() => expect(ptys).toHaveLength(1));
        backend.kill('a');
        await vi.waitFor(() => expect(ptys[0].killed).toBe(true));
        ptys[0].exit(3);
        await vi.waitFor(() => expect(view.exitCodes).toEqual([3]));
    });

    it('shows why a shell didn\'t start', async () => {
        const { backend } = makeRemoteSetup(() => {
            throw new Error('no shell');
        });
        const view = attach(backend.open({ id: 'a', cols: 80, rows: 24 }));
        await vi.waitFor(() => expect(view.exitCodes).toEqual([undefined]));
        expect(view.output()).toContain("The terminal didn't start. no shell");
    });
});

describe('ThreadViewModel terminals', () => {
    it('opens a terminal pane that types its input once, and kills it when closed', async () => {
        const terminals = makeFakeBackend();
        const thread = await startChat({ provider: makeNullProvider(), store: makeMemoryStore(), terminals });
        thread.openTerminal('Sign in', 'codex login\r');
        const pane = thread.panes.panes[0];
        expect(pane).toMatchObject({ kind: 'terminal', title: 'Sign in' });
        expect(thread.panes.isOpen('right')).toBe(true);
        expect(thread.takeTerminalInput(pane.id)).toBe('codex login\r');
        expect(thread.takeTerminalInput(pane.id)).toBeUndefined();
        thread.panes.close(pane.id);
        expect(terminals.killed).toEqual([pane.id]);
    });

    it('Regression_2026_12_E gives successive new conversations separate BottomTray terminals', async () => {
        const thread = await startChat({
            provider: makeNullProvider(), store: makeMemoryStore(), terminals: makeFakeBackend(), autoTitle: false,
        });
        thread.setBottomTrayOpen(true);
        const first = getTrayTerminalId(thread);
        await thread.send('hi');
        expect(getTrayTerminalId(thread)).toBe(first);
        const next = await thread.vm.newThread();
        next.setBottomTrayOpen(true);
        expect(getTrayTerminalId(next)).not.toBe(first);
    });

    it('Regression_2026_12_F forgets unsent terminal input when its pane or conversation closes', async () => {
        const thread = await startChat({
            provider: makeNullProvider(), store: makeMemoryStore(), terminals: makeFakeBackend(),
        });
        thread.openTerminal('Sign in', 'codex login\r');
        const closedPane = thread.panes.panes[0].id;
        thread.panes.close(closedPane);
        expect(thread.takeTerminalInput(closedPane)).toBeUndefined();
        thread.openTerminal('Sign in', 'codex login\r');
        const deletedPane = thread.panes.panes[0].id;
        await thread.vm.deleteThread(thread.id);
        expect(thread.takeTerminalInput(deletedPane)).toBeUndefined();
    });

    it('Regression_2026_12_G kills a saved conversation\'s tray terminal after reloading', async () => {
        const terminals = makeFakeBackend();
        const store = makeMemoryStore();
        const options = { provider: makeNullProvider(), store, terminals, autoTitle: false };
        const first = await startChat(options);
        await first.send('hi');
        first.setBottomTrayOpen(true);
        const terminalId = getTrayTerminalId(first);
        const reloaded = await startChat(options);
        await reloaded.vm.deleteThread(first.id);
        expect(terminals.killed).toEqual([terminalId]);
    });

    it('keeps the BottomTray open per conversation, and kills its terminal with the conversation', async () => {
        const terminals = makeFakeBackend();
        const thread = await startChat({ provider: makeNullProvider(), store: makeMemoryStore(), terminals });
        const vm = thread.vm;
        await thread.send('hi');
        thread.setBottomTrayOpen(true);
        const terminalId = getTrayTerminalId(thread);
        const next = await vm.newThread();
        expect(next.isBottomTrayOpen).toBe(false);
        await vm.select(thread.id);
        expect(vm.active!.isBottomTrayOpen).toBe(true);
        expect(getTrayTerminalId(vm.active!)).toBe(terminalId);
        expect(terminals.killed).not.toContain(terminalId);
        await vm.deleteThread(thread.id);
        expect(terminals.killed.filter(id => id === terminalId)).toEqual([terminalId]);
    });
});

describe('ChatToolbar, BottomTray and FreshRightSidebarMenu', () => {
    it('toggles the BottomTray and the right sidebar, whose empty state offers subagents and a terminal',
        async () => {
        const harness: AgentHarness = {
            id: 'fake',
            openSession: () => ({
                async *run() {
                    yield { kind: 'tool_start', id: 't1', name: 'spawn_agent', arguments: {} };
                    yield { kind: 'agent_start', agentId: 't1', parentToolCallId: 't1', name: 'helper' };
                    yield { kind: 'agent_end', agentId: 't1', status: 'done' };
                    yield { kind: 'tool_end', id: 't1', result: { ok: true, text: 'done' } };
                },
            }),
        };
        const terminals = makeFakeBackend();
        const thread = await startChat({ harnesses: [harness], store: makeMemoryStore(), autoTitle: false, terminals });
        const { container } = render(<AgentChat vm={thread.vm} />);
        await act(() => thread.send('go'));

        fireEvent.click(screen.getByRole('button', { name: 'Show terminal' }));
        const tray = container.querySelector<HTMLElement>('.arc-bottom-tray')!;
        expect(tray).toBeInTheDocument();
        expect(within(tray).getByRole('tab', { name: /Terminal/ })).toHaveAttribute('aria-selected', 'true');
        expect(thread.panes.getPanes('bottom').map(pane => pane.id)).toEqual([getTrayTerminalId(thread)]);
        fireEvent.click(screen.getByRole('button', { name: 'Hide terminal', pressed: true }));
        expect(container.querySelector('.arc-bottom-tray')).toBeNull();
        fireEvent.click(screen.getByRole('button', { name: 'Show terminal' }));
        fireEvent.click(screen.getByRole('button', { name: 'Hide bottom tray' }));
        expect(container.querySelector('.arc-bottom-tray')).toBeNull();

        fireEvent.click(screen.getByRole('button', { name: 'Show right sidebar' }));
        const menu = container.querySelector<HTMLElement>('.arc-fresh-sidebar-menu')!;
        expect(within(menu).getByRole('group', { name: 'Subagent:' })).toHaveTextContent('helper');
        fireEvent.click(within(menu).getByRole('button', { name: 'helper' }));
        await waitFor(() => expect(thread.panes.getPanes('right')).toMatchObject([{ kind: 'subagent' }]));
        act(() => {
            thread.panes.close(thread.panes.getPanes('right')[0].id);
            thread.panes.setOpen('right', true);
        });
        fireEvent.click(await screen.findByRole('button', { name: 'Open terminal' }));
        const [pane] = thread.panes.getPanes('right');
        expect(pane).toMatchObject({ kind: 'terminal', title: 'Terminal' });
    });

    it('hides "Subagent:" and the terminal button when there are neither', async () => {
        const thread = await startChat({ provider: makeNullProvider(), store: makeMemoryStore() });
        thread.panes.setOpen('right', true);
        const { container } = render(<AgentChat vm={thread.vm} />);
        expect(screen.queryByRole('button', { name: 'Show terminal' })).toBeNull();
        expect(container.querySelector('.arc-fresh-sidebar-menu')).toHaveTextContent('Nothing to show here yet.');
        fireEvent.click(screen.getByRole('button', { name: 'Close right sidebar' }));
        expect(thread.panes.isOpen('right')).toBe(false);
    });

    it('offers to sign in to a harness that bills an API key, in a terminal', async () => {
        const billing: HarnessBilling = { kind: 'metered', label: 'OpenAI API key' };
        const harness: AgentHarness = {
            id: 'codex', name: 'Codex', signInCommand: 'codex login',
            listModels: async () => [{ id: 'a', isDefault: true }, { id: 'b' }],
            getBilling: async () => billing,
            openSession: () => ({ async *run() {} }),
        };
        const thread = await startChat({
            harnesses: [harness], store: makeMemoryStore(), terminals: makeFakeBackend(),
        });
        render(<AgentChat vm={thread.vm} />);
        fireEvent.click(screen.getByTitle('Model and effort'));
        fireEvent.click(await screen.findByRole('button', { name: 'Sign in' }));
        const pane = thread.panes.panes[0];
        expect(pane).toMatchObject({ kind: 'terminal', title: 'Sign in: Codex' });
        // Before the terminal (which loads xterm.js first) takes it
        expect(thread.takeTerminalInput(pane.id)).toBe('codex login\r');
    });
});

/** Makes a view model with settings in memory, initializes it, and returns its selected (new)
 *  conversation. */
async function startChat(options: ArcViewModelOptions): Promise<ThreadViewModel> {
    const vm = new ArcViewModel({ settingsStorage: makeMemorySettingsStorage(), ...options });
    await vm.init();
    return vm.active!;
}

/** Gets the id of the terminal in the BottomTray of `thread`. */
function getTrayTerminalId(thread: ThreadViewModel): string | undefined {
    return thread.panes.getPanes('bottom').find(pane => pane.kind === 'terminal')?.id;
}

/** A terminal host with fake shells, and a `makeRemoteTerminals` connected to it. */
function makeRemoteSetup(start?: () => FakePty) {
    const ptys: FakePty[] = [];
    const spawn = vi.fn<SpawnPty>(() => {
        const pty = start?.() ?? new FakePty();
        ptys.push(pty);
        return pty;
    });
    const host = makeTerminalHost({ spawn, shell: 'sh' });
    const connect = async () => {
        const [client, server] = makeSocketPair();
        host.serve(server);
        return client;
    };
    const backend = makeRemoteTerminals({ connect });
    return { backend, connect, host, ptys, spawn };
}

/** Collects what a terminal session receives. */
function attach(session: TerminalSession) {
    let text = '';
    const exitCodes: (number | undefined)[] = [];
    session.onData(data => {
        text += data;
    });
    session.onExit(code => exitCodes.push(code));
    return { session, exitCodes, output: () => text };
}

class FakePty implements Pty {
    written: string[] = [];
    sizes: [number, number][] = [];
    killed = false;
    private readonly dataListeners: ((data: string) => void)[] = [];
    private readonly exitListeners: ((event: { exitCode: number }) => void)[] = [];

    onData(listener: (data: string) => void) {
        this.dataListeners.push(listener);
    }

    onExit(listener: (event: { exitCode: number }) => void) {
        this.exitListeners.push(listener);
    }

    write(data: string) {
        this.written.push(data);
    }

    resize(cols: number, rows: number) {
        this.sizes.push([cols, rows]);
    }

    kill() {
        this.killed = true;
    }

    emit(data: string) {
        this.dataListeners.forEach(listener => listener(data));
    }

    exit(exitCode: number) {
        this.exitListeners.forEach(listener => listener({ exitCode }));
    }
}

/** A backend whose terminals do nothing, recording which ones were opened and killed. */
function makeFakeBackend(): TerminalBackend & { opened: string[]; killed: string[] } {
    const opened: string[] = [];
    const killed: string[] = [];
    return {
        opened,
        killed,
        open: ({ id }) => {
            opened.push(id);
            return {
                write() {},
                resize() {},
                onData: () => () => {},
                onExit: () => () => {},
                detach() {},
            };
        },
        kill: id => killed.push(id),
    };
}

function makeNullProvider() {
    return {
        id: 'null',
        async *streamChat() {
            yield { kind: 'done' as const, finish: 'stop' as const, metrics: {} };
        },
    };
}

/** Two connected in-memory sockets. */
function makeSocketPair(): [MessageSocket, MessageSocket] {
    const ends = [0, 1].map(() => ({
        message: [] as ((event: { data: unknown }) => void)[],
        close: [] as (() => void)[],
    }));
    return ends.map((own, index): MessageSocket => ({
        send: data => queueMicrotask(() => ends[1 - index].message.forEach(listener => listener({ data }))),
        close: () => ends.forEach(end => end.close.forEach(listener => listener())),
        addEventListener: (type: 'message' | 'close', listener: never) => void own[type].push(listener),
    })) as [MessageSocket, MessageSocket];
}

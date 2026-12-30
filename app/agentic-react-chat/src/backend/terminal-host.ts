import { parseFolder } from '../folder-ref.js';
import { parseSocketMessage, type MessageSocket } from '../socket.js';
import type {
    TerminalClientMessage,
    TerminalServerMessage,
    TerminalUpdate,
} from '../terminals/terminal-protocol.js';

/** Options for `makeTerminalHost`. */
export interface TerminalHostOptions {
    /** Shell to start (default: `powershell.exe` on Windows, else `$SHELL` or `/bin/bash`). */
    shell?: string;
    shellArgs?: readonly string[];
    /** Folder of terminals that name none (default: the process's). */
    cwd?: string;
    /** How many characters of recent output each terminal keeps, to show a browser that attaches
     *  to it (default 200,000). */
    scrollback?: number;
    /** Starts a shell in a pseudoterminal (default: `spawn` from `node-pty`, an optional peer
     *  dependency); for tests. */
    spawn?: SpawnPty;
}

/** Starts `shell` in a pseudoterminal, as `node-pty`'s `spawn` does. */
export type SpawnPty = (
    shell: string,
    args: string[],
    options: { name: string; cwd: string; cols: number; rows: number; env: NodeJS.ProcessEnv },
) => Pty;

/** The part of `node-pty`'s `IPty` that the host uses. */
export interface Pty {
    onData(listener: (data: string) => void): unknown;
    onExit(listener: (event: { exitCode: number }) => void): unknown;
    write(data: string): void;
    resize(cols: number, rows: number): void;
    kill(): void;
}

/** Serves terminals to browsers using `makeRemoteTerminals`. */
export interface TerminalHost {
    /** Serves one browser connection until it closes; its terminals keep running. */
    serve(socket: MessageSocket): void;
    /** Ends every terminal. */
    close(): void;
}

type OpenMessage = Extract<TerminalClientMessage, { type: 'open' }>;

interface Terminal {
    pty: Pty;
    /** Recent output, replayed to browsers that attach. */
    output: string;
    /** Tell the attached connections about the terminal, one function per connection. */
    viewers: Set<(update: TerminalUpdate) => void>;
}

/** Makes a host for shells in pseudoterminals, which keeps each terminal running (and its recent
 *  output) while no browser is attached, until its shell exits or a browser kills it. Accept
 *  WebSocket connections with any server (e.g. the `ws` package) and pass each to `serve`. Its
 *  shells can run anything, so serve only trusted pages. */
export function makeTerminalHost(options: TerminalHostOptions = {}): TerminalHost {
    const terminals = new Map<string, Terminal>();
    /** Shells starting across all connections, so simultaneous opens share one shell. */
    const starting = new Map<string, Promise<Terminal>>();
    let closed = false;
    const scrollback = options.scrollback ?? 200_000;
    let spawnPty: Promise<SpawnPty> | undefined;
    return {
        serve,
        close() {
            closed = true;
            for (const terminal of terminals.values()) {
                terminal.pty.kill();
            }
            terminals.clear();
        },
    };

    function serve(socket: MessageSocket): void {
        let connected = true;
        /** This connection's attachment to each terminal, by id (`open`'s `attachment`). */
        const attachments = new Map<string, number>();
        const view = (update: TerminalUpdate) => {
            const attachment = attachments.get(update.id);
            if (connected && attachment !== undefined) {
                const message: TerminalServerMessage = { ...update, attachment };
                socket.send(JSON.stringify(message));
            }
        };
        // Messages are handled in order, though starting a shell waits for `node-pty` to load
        let queue = Promise.resolve();
        socket.addEventListener('message', event => {
            queue = queue.then(() => receive(parseSocketMessage(event.data))).catch(() => socket.close());
        });
        socket.addEventListener('close', () => {
            connected = false;
            for (const terminal of terminals.values()) {
                terminal.viewers.delete(view);
            }
        });

        async function receive(message: TerminalClientMessage): Promise<void> {
            if (closed || !connected) {
                return;
            }
            const terminal = terminals.get(message.id);
            switch (message.type) {
                case 'open': {
                    attachments.set(message.id, message.attachment);
                    const needsResize = !!terminal || starting.has(message.id);
                    await getTerminal(message).then(attachedTo => {
                        if (connected) {
                            if (needsResize) {
                                attachedTo.pty.resize(message.cols, message.rows);
                            }
                            attachedTo.viewers.add(view);
                            view({ type: 'attached', id: message.id, output: attachedTo.output });
                        }
                    }, error => view({
                        type: 'exit',
                        id: message.id,
                        error: `The terminal didn't start. ${error instanceof Error ? error.message : error}`,
                    }));
                    break;
                }
                case 'input':
                    terminal?.pty.write(message.data);
                    break;
                case 'resize':
                    terminal?.pty.resize(message.cols, message.rows);
                    break;
                case 'detach':
                    attachments.delete(message.id);
                    terminal?.viewers.delete(view);
                    break;
                case 'kill':
                    terminal?.pty.kill();
                    break;
            }
        }
    }

    async function getTerminal(message: OpenMessage): Promise<Terminal> {
        const existing = terminals.get(message.id);
        if (existing) {
            return existing;
        }
        const pending = starting.get(message.id) ?? start(message);
        starting.set(message.id, pending);
        try {
            return await pending;
        } finally {
            starting.delete(message.id);
        }
    }

    async function start({ id, cwd, cols, rows }: OpenMessage): Promise<Terminal> {
        spawnPty ??= options.spawn ? Promise.resolve(options.spawn) : loadNodePty();
        spawnPty.catch(() => {
            spawnPty = undefined;
        });
        const spawn = await spawnPty;
        if (closed) {
            throw new Error('The terminal host is closed.');
        }
        const machine = cwd && parseFolder(cwd).machine;
        if (machine) {
            throw new Error(`Terminals run on this machine only, and the folder is on ${machine}.`);
        }
        const isWindows = process.platform === 'win32';
        const shell = options.shell ?? (isWindows ? 'powershell.exe' : process.env.SHELL ?? '/bin/bash');
        const pty = spawn(shell, [...options.shellArgs ?? []], {
            name: 'xterm-256color',
            cwd: cwd ?? options.cwd ?? process.cwd(),
            cols,
            rows,
            env: process.env,
        });
        const terminal: Terminal = { pty, output: '', viewers: new Set() };
        terminals.set(id, terminal);
        pty.onData(data => {
            terminal.output = (terminal.output + data).slice(-scrollback);
            for (const view of terminal.viewers) {
                view({ type: 'output', id, data });
            }
        });
        pty.onExit(({ exitCode }) => {
            if (terminals.get(id) === terminal) {
                terminals.delete(id);
            }
            for (const view of terminal.viewers) {
                view({ type: 'exit', id, exitCode });
            }
        });
        return terminal;
    }
}

async function loadNodePty(): Promise<SpawnPty> {
    try {
        const nodePty = await import('node-pty');
        return nodePty.spawn;
    } catch {
        throw new Error('Install node-pty to run terminals (npm install node-pty).');
    }
}

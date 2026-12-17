import { openWebSocket, parseSocketMessage, type MessageSocket } from '../socket.js';
import type { TerminalClientMessage, TerminalServerMessage } from './terminal-protocol.js';
import type { TerminalBackend, TerminalOpenOptions, TerminalSession } from './terminal-types.js';

/** Options for `makeRemoteTerminals`. */
export interface RemoteTerminalsOptions {
    /** WebSocket URL of the terminal host (e.g. `makeTerminalHost` on a Node server). */
    url?: string;
    /** Opens the socket, resolving once it is open (default: a `WebSocket` to `url`). */
    connect?: () => Promise<MessageSocket>;
}

interface Listeners {
    /** Numbers the `open` message, which the host's messages for this attachment repeat. */
    attachment: number;
    data: Set<(data: string) => void>;
    exit: Set<(exitCode: number | undefined) => void>;
}

/** Makes a `TerminalBackend` whose shells run on a terminal host, such as `makeTerminalHost` on
 *  a Node server, over one WebSocket that reconnects when next needed. */
export function makeRemoteTerminals(options: RemoteTerminalsOptions): TerminalBackend {
    let socket: Promise<MessageSocket> | undefined;
    let nextAttachment = 1;
    /** The attached terminals, by id. */
    const attached = new Map<string, Listeners>();
    return {
        open,
        kill: id => send({ type: 'kill', id }),
    };

    function open({ id, cwd, cols, rows }: TerminalOpenOptions): TerminalSession {
        const listeners: Listeners = { attachment: nextAttachment++, data: new Set(), exit: new Set() };
        attached.set(id, listeners);
        send({ type: 'open', id, attachment: listeners.attachment, cwd, cols, rows });
        return {
            write: data => send({ type: 'input', id, data }),
            resize: (newCols, newRows) => send({ type: 'resize', id, cols: newCols, rows: newRows }),
            onData: listener => addListener(listeners.data, listener),
            onExit: listener => addListener(listeners.exit, listener),
            detach() {
                if (attached.get(id) === listeners) {
                    attached.delete(id);
                    send({ type: 'detach', id });
                }
            },
        };
    }

    function send(message: TerminalClientMessage): void {
        void getSocket().then(opened => opened.send(JSON.stringify(message))).catch(error => {
            end(message.id, error instanceof Error ? error.message : String(error));
        });
    }

    function getSocket(): Promise<MessageSocket> {
        socket ??= (options.connect ?? connectToUrl)().then(opened => {
            opened.addEventListener('message', event => receive(parseSocketMessage(event.data)));
            opened.addEventListener('close', disconnect);
            return opened;
        });
        socket.catch(() => {
            socket = undefined;
        });
        return socket;
    }

    function receive(message: TerminalServerMessage): void {
        const listeners = attached.get(message.id);
        if (listeners?.attachment !== message.attachment) {
            return;
        }
        if (message.type === 'exit') {
            end(message.id, message.error, message.exitCode);
        } else {
            const data = message.type === 'attached' ? message.output : message.data;
            for (const listener of data ? listeners.data : []) {
                listener(data);
            }
        }
    }

    function disconnect(): void {
        socket = undefined;
        for (const id of [...attached.keys()]) {
            end(id, 'Lost the connection to the terminal host.');
        }
    }

    /** Reports that terminal `id` ended, after showing `error` in it. */
    function end(id: string, error?: string, exitCode?: number): void {
        const listeners = attached.get(id);
        if (listeners) {
            attached.delete(id);
            if (error) {
                for (const listener of listeners.data) {
                    listener(`\r\n${error}\r\n`);
                }
            }
            for (const listener of listeners.exit) {
                listener(exitCode);
            }
        }
    }

    function connectToUrl(): Promise<MessageSocket> {
        return options.url
            ? openWebSocket(options.url, 'terminal host')
            : Promise.reject(new Error('makeRemoteTerminals needs a url or connect option.'));
    }
}

function addListener<T>(listeners: Set<T>, listener: T): () => void {
    listeners.add(listener);
    return () => listeners.delete(listener);
}

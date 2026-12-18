/** Opens terminals: shells on a server (`makeRemoteTerminals`), or anything else that reads keys
 *  and writes text, such as a fake one for a demo. */
export interface TerminalBackend {
    /** Opens the terminal `options.id`, starting it if it isn't running, or else attaching to it
     *  and replaying its recent output. */
    open(options: TerminalOpenOptions): TerminalSession;
    /** Ends the shell of terminal `id`, if it runs. */
    kill(id: string): void;
}

/** Options for `TerminalBackend.open`. */
export interface TerminalOpenOptions {
    /** Names the terminal, e.g. after the conversation it belongs to, so that reopening it (say,
     *  after a page reload) attaches to the same shell. */
    id: string;
    /** Folder the shell starts in (default: the backend's). */
    cwd?: string;
    cols: number;
    rows: number;
}

/** One attachment to a terminal. */
export interface TerminalSession {
    /** Sends keystrokes or pasted text. */
    write(data: string): void;
    resize(cols: number, rows: number): void;
    /** Receives output; returns a function that stops receiving it. */
    onData(listener: (data: string) => void): () => void;
    /** Called once when the shell exits, or the connection to it is lost (`exitCode` undefined). */
    onExit(listener: (exitCode: number | undefined) => void): () => void;
    /** Detaches from the terminal, which keeps running. */
    detach(): void;
}

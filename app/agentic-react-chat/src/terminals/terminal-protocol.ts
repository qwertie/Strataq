// Messages between `makeRemoteTerminals` (browser) and `makeTerminalHost` (Node), as JSON over a
// `MessageSocket`. Each message names its terminal by `TerminalOpenOptions.id`, and the host's
// messages name the attachment (`open`) they are for, so that a quick detach and reattach (as React
// does in development) can't mix up the two.

/** Messages from `makeRemoteTerminals` to a terminal host. */
export type TerminalClientMessage =
    | { type: 'open'; id: string; attachment: number; cwd?: string; cols: number; rows: number }
    | { type: 'input'; id: string; data: string }
    | { type: 'resize'; id: string; cols: number; rows: number }
    | { type: 'detach'; id: string }
    | { type: 'kill'; id: string };

/** Messages from a terminal host to `makeRemoteTerminals`. */
export type TerminalServerMessage = TerminalUpdate & { attachment: number };

/** What a terminal host tells an attachment about its terminal. */
export type TerminalUpdate =
    /** Answers `open` with the terminal's recent output. */
    | { type: 'attached'; id: string; output: string }
    | { type: 'output'; id: string; data: string }
    /** The shell exited, or (with `error`) couldn't start. */
    | { type: 'exit'; id: string; exitCode?: number; error?: string };

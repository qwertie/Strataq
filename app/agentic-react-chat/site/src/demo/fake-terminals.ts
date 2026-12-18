import type { TerminalBackend } from 'agentic-react-chat';

const PROMPT = '$ ';
/** Escape sequences that keys such as the arrows send, which the fake terminal ignores. */
const ESCAPE_SEQUENCE = /\x1b(\[[0-9;]*[A-Za-z~]|O.)/g;

/** A `TerminalBackend` for the live demo, which has no server: `ls` lists `files`, and any other
 *  command gets "This is not a real terminal". */
export function makeFakeTerminals(files: readonly string[]): TerminalBackend {
    return {
        open() {
            const listeners = new Set<(data: string) => void>();
            let line = '';
            // After the caller has added its listeners
            queueMicrotask(() => emit(PROMPT));
            return {
                write(input) {
                    for (const char of input.replace(ESCAPE_SEQUENCE, '')) {
                        if (char === '\r') {
                            const output = runCommand(line.trim());
                            emit(output ? `\r\n${output}\r\n${PROMPT}` : `\r\n${PROMPT}`);
                            line = '';
                        } else if (char === '\x7f' || char === '\b') {
                            if (line) {
                                line = line.slice(0, -1);
                                emit('\b \b');
                            }
                        } else if (char >= ' ') {
                            line += char;
                            emit(char);
                        }
                    }
                },
                resize() {},
                onData(listener) {
                    listeners.add(listener);
                    return () => listeners.delete(listener);
                },
                onExit: () => () => {},
                detach() {
                    listeners.clear();
                },
            };

            function emit(data: string) {
                for (const listener of listeners) {
                    listener(data);
                }
            }
        },
        kill() {},
    };

    function runCommand(command: string): string {
        if (!command) {
            return '';
        }
        return command === 'ls' || command.startsWith('ls ') ? files.join('  ') : "This is a static web page. You don't get a real terminal here.";
    }
}

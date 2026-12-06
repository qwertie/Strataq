import { execFile } from 'node:child_process';
import { statSync } from 'node:fs';

/** Engine help already read, by program path and modification time. */
const cache = new Map<string, Promise<Record<string, string>>>();

/** Gets the description of each flag in an engine program's `--help` output, e.g.
 *  `{ '--max-context': 'N  KV/state capacity (default 4096)' }`, so that the UI can explain flags that
 *  Strataq's own settings catalog does not describe. */
export function getEngineHelp(exe: string, cwd: string, env: NodeJS.ProcessEnv): Promise<Record<string, string>> {
    const key = `${exe}|${statSync(exe).mtimeMs}`;
    let help = cache.get(key);
    if (!help) {
        help = new Promise(resolve => execFile(exe, ['--help'], { cwd, env, timeout: 15_000, windowsHide: true,
            maxBuffer: 4 << 20 }, (_, stdout, stderr) => resolve(parseHelp(`${stdout}\n${stderr}`))));
        cache.set(key, help);
    }
    return help;
}

/** Parses help text in the engine's layout: a line starting with two spaces and a flag, then its value names
 *  and description, followed by more deeply indented lines that continue the description. */
export function parseHelp(text: string): Record<string, string> {
    const out: Record<string, string> = {};
    let current: string | undefined;
    for (const line of text.split(/\r?\n/)) {
        const m = /^ {1,4}(--[\w-]+)(.*)$/.exec(line);
        if (m) {
            current = m[1];
            out[current] = m[2].trim().replace(/\s{2,}/g, '  ');
        } else if (current && /^ {5,}\S/.test(line)) {
            out[current] += ' ' + line.trim();
        } else {
            current = undefined;
        }
    }
    return out;
}

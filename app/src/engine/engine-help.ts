import { execFile } from 'node:child_process';
import { statSync } from 'node:fs';

import { ENGINE_SETTING_KINDS, ENGINE_SETTING_STATUSES, type EngineSetting } from '../base/engine-types.ts';
import { type EngineCommand } from './engine.ts';

/** What engine programs printed when run with one argument, by program path, modification time and argument. */
const cache = new Map<string, Promise<{ stdout: string; stderr: string }>>();

/** Gets the description of each flag in an engine program's `--help` output, e.g.
 *  `{ '--max-context': 'N  KV/state capacity (default 4096)' }`, so that the UI can explain flags that
 *  Strataq's own settings catalog does not describe. */
export async function getEngineHelp(command: EngineCommand): Promise<Record<string, string>> {
    const { stdout, stderr } = await runEngineOnce(command, '--help');
    return parseHelp(`${stdout}\n${stderr}`);
}

/** Gets the settings an engine program reads, from its `--list-settings` output (docs/contracts/settings.md). Throws
 *  the engine's own words when it lists none and says why (an engine older than that option names it unknown). */
export async function getEngineSettings(command: EngineCommand): Promise<EngineSetting[]> {
    const { stdout, stderr } = await runEngineOnce(command, '--list-settings');
    const settings = parseSettingsListing(stdout);
    if (!settings.length && stderr.trim())
        throw new Error(`The engine did not list its settings: ${stderr.trim().split(/\r?\n/).slice(-3).join(' ')}`);
    return settings;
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

/** Parses `--list-settings` output: per line, a setting's name, kind, status, live flag (1 or 0), doc and default
 *  (which older engines leave out), separated by tabs. Lines of another shape are skipped. */
export function parseSettingsListing(text: string): EngineSetting[] {
    return text.split(/\r?\n/).map(line => line.split('\t'))
        .filter((f): f is [string, EngineSetting['kind'], EngineSetting['status'], string, string, ...string[]] =>
            (f.length === 5 || f.length === 6)
            && /^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(f[0]) && (f[3] === '0' || f[3] === '1')
            && ENGINE_SETTING_KINDS.some(k => k === f[1]) && ENGINE_SETTING_STATUSES.some(s => s === f[2]))
        .map(([name, kind, status, live, doc, value]) =>
            ({ name, kind, status, live: live === '1', doc, ...(value ? { default: value } : {}) }));
}

/** Runs an engine program with the single argument `arg` once per build of the program, and gets what it printed. */
function runEngineOnce(command: EngineCommand, arg: string): Promise<{ stdout: string; stderr: string }> {
    const key = `${command.exe}|${statSync(command.exe).mtimeMs}|${arg}`;
    let output = cache.get(key);
    if (!output) {
        const options = { cwd: command.cwd, env: command.env, timeout: 15_000, windowsHide: true, maxBuffer: 4 << 20 };
        output = new Promise((resolve, reject) => execFile(command.exe, [arg], options, (error, stdout, stderr) => {
            // An exit status is an answer (an older engine refuses an unknown option); a failure to start or a
            // timeout is not, and is tried again next time
            if (error && typeof error.code !== 'number') {
                cache.delete(key);
                reject(error);
            } else {
                resolve({ stdout, stderr });
            }
        }));
        cache.set(key, output);
    }
    return output;
}

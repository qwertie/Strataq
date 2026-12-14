import { execFile, spawn } from 'node:child_process';
import path from 'node:path';

import { ENGINES, type EngineBuildStart } from '../base/engines.ts';

/** Terminal programs tried on Linux, in order, each with the option after which it takes the command to run. */
const LINUX_TERMINALS = [['x-terminal-emulator', '-e'], ['gnome-terminal', '--'], ['konsole', '-e'],
    ['xfce4-terminal', '-x'], ['xterm', '-e']];

/** Asks the Build-engine script of the source checkout `checkout` (`--check`) which of the tools that building an
 *  engine needs are missing on the server's computer. Returns undefined if none is. */
export async function findMissingBuildTools(checkout: string, program?: string)
    : Promise<Extract<EngineBuildStart, { missing: string[] }> | undefined> {
    const windows = process.platform === 'win32';
    const target = program === 'strata-onnx' ? ['strata-onnx'] : [];
    const [exe, args] = windows
        ? ['cmd.exe', ['/d', '/v:off', '/s', '/c', `""%STRATAQ_BUILD_SCRIPT%" --check ${target.join(' ')}"`]]
        : ['sh', [path.join(checkout, 'Build-engine.sh'), '--check', ...target]];
    const { error, stdout, stderr } = await new Promise<{
        error: Error | null; stdout: string; stderr: string;
    }>(resolve => execFile(exe, args, {
        windowsHide: true, windowsVerbatimArguments: windows, timeout: 60_000,
        env: { ...process.env, STRATAQ_BUILD_SCRIPT: path.join(checkout, 'Build-engine.cmd') },
    }, (error, stdout, stderr) => resolve({ error, stdout, stderr })));
    const missing = stdout.split(/\r?\n/).filter(line => line.startsWith('Missing ['))
        .map(line => line.replace(/^Missing \[[^\]]*\] /, '').trim());
    if (error && !missing.length)
        throw new Error(`The build tools could not be checked: ${stderr.trim() || stdout.trim() || error.message}`);
    return missing.length
        ? { missing, ...windows && { installer: path.join(checkout, 'Install-build-tools.cmd') } }
        : undefined;
}

/** Opens a terminal window on the server's computer that builds an engine program (`strata-qwen4`, …) with the
 *  Build-engine script of the source checkout `checkout`; the window stays open when the build ends, so that its
 *  messages can be read. Returns the command the window runs. Throws an Error that names the command if no window
 *  could be opened. */
export async function openBuildWindow(program: string, checkout: string): Promise<string> {
    if (!ENGINES.some(e => e.name === program))
        throw new Error(`There is no engine called "${program}".`);
    if (process.platform === 'win32') {
        const script = path.join(checkout, 'Build-engine.cmd');
        // Only the new cmd expands the environment reference, so percent signs in checkout names stay literal.
        const open = `Start-Process cmd.exe -WindowStyle Normal -ArgumentList `
            + `'/d /v:off /k ""%STRATAQ_BUILD_SCRIPT%" ${program}"'`;
        if (await trySpawn('powershell.exe', ['-NoProfile', '-EncodedCommand',
            Buffer.from(open, 'utf16le').toString('base64')], { STRATAQ_BUILD_SCRIPT: script }))
            return `"${script}" ${program}`;
        throw new Error(`Strataq could not open a window. To build ${program}, run "${script}" ${program}`);
    }
    const command = `'${path.join(checkout, 'Build-engine.sh').replaceAll("'", `'\\''`)}' ${program}`;
    const keepOpen = `${command}; echo; echo 'Press Enter to close this window.'; read _`;
    const hasDesktop = !!(process.env.DISPLAY || process.env.WAYLAND_DISPLAY);
    for (const [terminal, option] of hasDesktop ? LINUX_TERMINALS : []) {
        if (await trySpawn(terminal, [option, 'sh', '-c', keepOpen]))
            return command;
    }
    throw new Error(`Strataq could not open a terminal window. To build ${program}, run this in a terminal: `
        + command);
}

/** Starts a program that runs on its own, and tells whether it started. */
function trySpawn(exe: string, args: string[], env: NodeJS.ProcessEnv = {}): Promise<boolean> {
    return new Promise(resolve => {
        const child = spawn(exe, args, { stdio: 'ignore', detached: process.platform !== 'win32',
            windowsVerbatimArguments: true, windowsHide: true, env: { ...process.env, ...env } });
        child.once('spawn', () => {
            child.unref();
            resolve(true);
        });
        child.once('error', () => resolve(false));
    });
}

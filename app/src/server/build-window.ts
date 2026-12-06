import { spawn } from 'node:child_process';
import path from 'node:path';

import { CHECKOUT_FOLDER } from '../engine/builds.ts';

/** Terminal programs tried on Linux, in order, each with the option after which it takes the command to run. */
const LINUX_TERMINALS = [['x-terminal-emulator', '-e'], ['gnome-terminal', '--'], ['konsole', '-e'],
    ['xfce4-terminal', '-x'], ['xterm', '-e']];

/** Opens a terminal window on the server's computer that builds an engine program (`strata-q38`, …) with the
 *  checkout's Build-engine script; the window stays open when the build ends, so that its messages can be read.
 *  Returns the command the window runs. Throws an Error that names the command if no window could be opened. */
export async function openBuildWindow(program: string): Promise<string> {
    if (process.platform === 'win32') {
        const script = path.join(CHECKOUT_FOLDER, 'Build-engine.cmd');
        // `start` opens a console window, and `cmd /k` keeps it open. cmd takes the outer quotes off /k's command
        // line, which leaves the script's path quoted
        if (await trySpawn('cmd.exe', ['/c', `start "Building ${program}" cmd /k ""${script}" ${program}"`]))
            return `"${script}" ${program}`;
        throw new Error(`Strataq could not open a window. To build ${program}, run "${script}" ${program}`);
    }
    const command = `'${path.join(CHECKOUT_FOLDER, 'Build-engine.sh').replaceAll("'", `'\\''`)}' ${program}`;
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
function trySpawn(exe: string, args: string[]): Promise<boolean> {
    return new Promise(resolve => {
        // (a hidden cmd would hide the window that `start` opens)
        const child = spawn(exe, args, { stdio: 'ignore', detached: process.platform !== 'win32',
            windowsVerbatimArguments: true });
        child.once('spawn', () => {
            child.unref();
            resolve(true);
        });
        child.once('error', () => resolve(false));
    });
}

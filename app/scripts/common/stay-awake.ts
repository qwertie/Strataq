/**
 *  Keeps the computer awake while a tool measures speeds (../benchmark.ts). A battery leaves the machine looking
 *  idle for a long time: it waits for the GPU to cool between trials, and nobody touches the keyboard. A computer
 *  that falls asleep in the middle of one wastes the whole run.
 */
import { spawn } from 'node:child_process';
import { Socket } from 'node:net';

/** Lets the computer sleep again (startStayingAwake). */
export type LetSleep = () => void;

/**
 *  Asks the system to keep the computer awake until the returned function is called. A helper program holds the
 *  request and waits for the end of its input, so that the end of this program, a crash included, lets the computer
 *  sleep again; the helper says on the console if it cannot hold the request. Only the idle timer is held off:
 *  closing a laptop's lid or choosing Sleep still sends the computer to sleep. `why` is the reason the system
 *  shows the user, where it shows one.
 */
export function startStayingAwake(why: string): LetSleep {
    const run = getStayAwakeCommand(why);
    if (run === undefined) {
        console.log(`There is no way to keep a ${process.platform} computer awake here; turn its sleep off `
            + 'yourself.');
        return () => undefined;
    }
    let holding = true, complaints = '';
    const child = spawn(run.command, run.args, { stdio: ['pipe', 'ignore', 'pipe'] });
    child.stdin?.on('error', () => undefined);      // (a helper that ended already breaks the pipe)
    child.stderr?.on('data', (chunk: Buffer) => {   // (kept for the message below)
        complaints += String(chunk);
    });
    child.on('error', e => console.log(`Cannot keep the computer awake (${run.command}: ${e.message}).`));
    child.on('exit', code => {
        if (holding)
            console.log(`${run.command} stopped (${code}), so the computer may sleep during the run. `
                + complaints.trim());
    });
    // This program must be able to end even if the helper hangs. Its pipes hold the event loop open on their own,
    // so each is let go of as well; data still arrives on them while the program runs.
    child.unref();
    for (const pipe of [child.stdin, child.stderr]) {
        if (pipe instanceof Socket)
            pipe.unref();
    }
    return () => {
        holding = false;
        child.stdin?.end();
        child.kill();
    };
}

/** Gets the program that holds a sleep off on this computer while it reads its input, and its arguments;
 *  undefined if this platform has none. */
function getStayAwakeCommand(why: string): { command: string; args: string[] } | undefined {
    if (process.platform === 'win32')
        return { command: 'powershell', args: ['-NoProfile', '-NonInteractive', '-EncodedCommand',
            Buffer.from(getKeepAwakePowerShell(), 'utf16le').toString('base64')] };
    if (process.platform === 'linux')
        return { command: 'systemd-inhibit', args: ['--what=sleep:idle', '--mode=block', '--who=Strataq',
            `--why=${why}`, 'cat'] };
    return undefined;
}

/** Gets the PowerShell that tells Windows the system is in use until its input ends. Windows has no program for
 *  this, so it calls SetThreadExecutionState (kernel32) itself: ES_CONTINUOUS | ES_SYSTEM_REQUIRED, which the
 *  system drops when the thread that asked for it ends. The call gives back the state it replaced, or 0 if it
 *  turned the request down. */
function getKeepAwakePowerShell(): string {
    // The flags are 0x80000001, written in decimal because PowerShell reads that hexadecimal as a negative whole
    // number, which the call then refuses. The script stops at the first error and complains in plain words,
    // rather than in the XML that PowerShell's own error stream carries to a pipe.
    return '$ErrorActionPreference = \'Stop\'; $ProgressPreference = \'SilentlyContinue\'; try { '
        + 'Add-Type -Namespace Strataq -Name Power -MemberDefinition \'[DllImport("kernel32.dll")] public static '
        + 'extern uint SetThreadExecutionState(uint flags);\'; '
        + 'if ([Strataq.Power]::SetThreadExecutionState([uint32]2147483649) -eq 0) '
        + '{ throw \'Windows turned the request down\' } '
        + '} catch { [Console]::Error.WriteLine($_.Exception.Message); exit 1 }; '
        + '[Console]::In.ReadToEnd() | Out-Null';
}

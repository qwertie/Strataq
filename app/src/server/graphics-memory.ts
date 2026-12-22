/**
 *  Finds how much memory the computer's graphics cards have, without starting an engine, so that the Get models page
 *  can tell which packs fit: a card's own memory, or for an APU (an AMD Ryzen AI Max, say), the part of the RAM its
 *  settings set aside for it. The system's RAM total leaves that part out, so RAM and graphics memory added together
 *  count unified memory once.
 */
import { execFile } from 'node:child_process';
import { readdir, readFile } from 'node:fs/promises';
import { promisify } from 'node:util';

/** The answer of findGraphicsMemory, which does not change while the server runs. */
let found: Promise<number> | undefined;

/** Finds the bytes of memory of the computer's graphics cards, added together; 0 if none is found. */
export function findGraphicsMemory(): Promise<number> {
    found ??= (process.platform === 'win32' ? findOnWindows() : findOnLinux()).catch(() => 0);
    return found;
}

/** Adds the cards' memory sizes their drivers write in the registry (`HardwareInformation.qwMemorySize`, which
 *  unlike Win32_VideoController's AdapterRAM goes beyond 4 GB), for the cards Windows lists now: the registry also
 *  keeps the entries of cards that were taken out. */
async function findOnWindows(): Promise<number> {
    const script = '$names = (Get-CimInstance Win32_VideoController).Name; Get-ItemProperty '
        + "'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' "
        + '-ErrorAction SilentlyContinue | Where-Object { $names -contains $_.DriverDesc } '
        + "| ForEach-Object { $_.'HardwareInformation.qwMemorySize' }";
    const { stdout } = await promisify(execFile)('powershell.exe', ['-NoProfile', '-Command', script],
        { windowsHide: true });
    return getSum(stdout.split(/\s+/));
}

/** Adds the memory of AMD cards (amdgpu's `mem_info_vram_total`) and of NVIDIA cards (nvidia-smi, in MiB). */
async function findOnLinux(): Promise<number> {
    const cards = (await readdir('/sys/class/drm').catch(() => [])).filter(name => /^card\d+$/.test(name));
    const amd = await Promise.all(cards.map(card =>
        readFile(`/sys/class/drm/${card}/device/mem_info_vram_total`, 'utf8').catch(() => '')));
    const nvidia = await promisify(execFile)('nvidia-smi',
        ['--query-gpu=memory.total', '--format=csv,noheader,nounits'])
        .then(r => r.stdout.split(/\s+/).map(mib => mib && String(Number(mib) * 2 ** 20)), () => []);
    return getSum([...amd, ...nvidia]);
}

/** Adds the whole numbers among `values`, ignoring the rest. */
function getSum(values: string[]): number {
    return values.map(v => v.trim()).filter(v => /^\d+$/.test(v)).reduce((sum, v) => sum + Number(v), 0);
}

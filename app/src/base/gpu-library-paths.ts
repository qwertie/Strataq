import { spawnSync } from 'node:child_process';
import { existsSync, readdirSync } from 'node:fs';
import path from 'node:path';

/** The most characters that the path of a file of AMD's libraries may have: Windows' limit (MAX_PATH) less its end
 *  mark. ROCm 10.2.0's hipBLASLt and rocBLAS read their kernel files by plain paths and crash, rather than failing,
 *  when one is longer (a 260-character path crashed, 259 worked). The engine checks the same before it uses them
 *  (engine/include/strata/base/platform/library_paths.hpp). */
export const MAX_AMD_PATH = 259;

/** Gets the form of library folder `libDir` to put on the programs' library path: itself, or on Windows, if the
 *  path of a kernel file of AMD's libraries in it is too long (MAX_AMD_PATH), its short (8.3) form if that is short
 *  enough. The libraries find their kernel files beside their own DLLs, by the path they were loaded from. */
export function getUsableLibDir(libDir: string): string {
    if (process.platform !== 'win32')
        return libDir;
    libDir = path.resolve(libDir);
    const longest = Math.max(0, ...AMD_KERNEL_FOLDERS.flatMap(sub => listFiles(path.join(libDir, sub))
        .map(file => path.join(libDir, sub, file).length)));
    if (longest <= MAX_AMD_PATH)
        return libDir;
    const short = findShortPath(libDir);
    return short && short.length + longest - libDir.length <= MAX_AMD_PATH ? short : libDir;
}

/** Gets the short (8.3) form of path `p` on Windows: of the deepest folder of it that exists, with the rest as it
 *  is. Undefined if Windows cannot be asked; the long form if the drive keeps no short names. */
export function findShortPath(p: string): string | undefined {
    let existing = p;
    while (!existsSync(existing) && path.dirname(existing) !== existing)
        existing = path.dirname(existing);
    // The path goes in through the environment, so that cmd reads no character of it as syntax
    const result = spawnSync('cmd.exe', ['/d /u /v:off /s /c "for %I in ("%STRATAQ_PATH%") do @echo %~sI"'],
        { env: { ...process.env, STRATAQ_PATH: existing }, encoding: 'utf16le', windowsHide: true,
            windowsVerbatimArguments: true });
    const short = result.status === 0 ? result.stdout?.trim() : undefined;
    return short && path.isAbsolute(short) && existsSync(short) ? short + p.slice(existing.length) : undefined;
}

/** The folders below AMD's library folder (`bin`) whose kernel files hipBLASLt and rocBLAS read by path. */
const AMD_KERNEL_FOLDERS = ['hipblaslt/library', 'rocblas/library'];

/** Gets the files in `folder` and below it, by their paths relative to it; none if it cannot be read. */
function listFiles(folder: string): string[] {
    try {
        return readdirSync(folder, { recursive: true, withFileTypes: true }).filter(e => e.isFile())
            .map(e => path.relative(folder, path.join(e.parentPath, e.name)));
    } catch {
        return [];
    }
}


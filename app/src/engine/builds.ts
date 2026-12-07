import { readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';

import { type EngineBuild } from '../base/engines.ts';

/** The source checkout the app runs from, whose build folders hold the engine programs. */
export const CHECKOUT_FOLDER = path.resolve(import.meta.dirname, '../../..');

/** Finds the newest build of an engine program (`strata-qwen4`, …) or another program built with the engine (the
 *  picture reader `strata-vision`) in a checkout: of the copies in its build folders, the one changed last. Returns
 *  undefined if there is none. */
export function findEngineBuild(program: string, checkout = CHECKOUT_FOLDER): EngineBuild | undefined {
    const file = program + (process.platform === 'win32' ? '.exe' : '');
    const copies = getBuildFolders(checkout).flatMap(({ folder, root }) => {
        const exe = path.join(folder, file);
        const info = statSync(exe, { throwIfNoEntry: false });
        return info?.isFile() ? [{ exe, root, builtAt: info.mtimeMs }] : [];
    });
    const newest = copies.sort((a, b) => b.builtAt - a.builtAt)[0];
    if (!newest)
        return undefined;
    let cache = '';
    try {
        cache = readFileSync(path.join(newest.root, 'CMakeCache.txt'), 'utf8');
    } catch { /* not a CMake build folder: nothing is known about the program's libraries */ }
    return { exe: newest.exe, builtAt: newest.builtAt, ...getBuildRuntime(cache) };
}

/** Gets what the programs of a build need at run time from its CMakeCache.txt: whether they are for AMD cards, and
 *  the ROCm folder of their libraries, which is found from the HIP compiler's path. */
export function getBuildRuntime(cmakeCache: string): Pick<EngineBuild, 'backend' | 'libDirs'> {
    const read = (name: string) => cmakeCache.match(new RegExp(`^${name}:\\w+=(.*)$`, 'm'))?.[1].trim();
    // The engine's builds say STRATA_ENABLE_HIP; the picture reader's (engine/tools/vision) STRATA_VISION_HIP
    if (!/^(ON|TRUE|YES|1)$/i.test(read('STRATA_ENABLE_HIP') ?? read('STRATA_VISION_HIP') ?? ''))
        return { libDirs: [] };
    // The compiler is in <ROCm>/lib/llvm/bin (the pip SDK), <ROCm>/llvm/bin (Linux) or <ROCm>/bin (the HIP SDK)
    const rocm = read('CMAKE_HIP_COMPILER')?.match(/^(.*?)[\\/](?:lib[\\/])?(?:llvm[\\/])?bin[\\/][^\\/]+$/)?.[1];
    return { backend: 'hip', libDirs: rocm ? [path.join(rocm, process.platform === 'win32' ? 'bin' : 'lib')] : [] };
}

/** Lists the folders where builds put the engine programs, each with its build's top folder (`root`, which holds
 *  CMakeCache.txt): the `build*` folders of the checkout and of its `engine` folder, the folders in `engine/build`
 *  (Build-engine's and CMakePresets.json's), and the `Release` folder of each (a Visual Studio generator's) and its
 *  `bin` folder (where the picture reader's build puts it). */
function getBuildFolders(checkout: string): { folder: string; root: string }[] {
    const engine = path.join(checkout, 'engine');
    const roots = [...listFolders(checkout, /^build/), ...listFolders(engine, /^build/),
        ...listFolders(path.join(engine, 'build'), /^/)];
    return roots.flatMap(root => ['', 'Release', 'bin'].map(sub => ({ folder: path.join(root, sub), root })));

    function listFolders(parent: string, pattern: RegExp): string[] {
        try {
            return readdirSync(parent, { withFileTypes: true }).filter(e => e.isDirectory() && pattern.test(e.name))
                .map(e => path.join(parent, e.name));
        } catch {
            return [];
        }
    }
}

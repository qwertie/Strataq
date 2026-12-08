import { readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';

import { ENGINE_MANIFEST, type EngineBuild, type EngineManifest } from '../base/engines.ts';

/** Strataq's own folder, which holds `app`, `data` and `benchmarks`: the source checkout the app runs from, or the
 *  folder an installer put it in. */
export const STRATAQ_FOLDER = path.resolve(import.meta.dirname, '../../..');

/** Where engine programs are found: a source checkout's builds and the engine packages Strataq downloaded. */
export interface EngineFolders {
    /** A source checkout whose build folders hold engines built from it; absent where Strataq was installed. */
    checkout?: string;
    /** The folder of downloaded engine packages, one subfolder each. */
    downloads: string;
}

/** Finds the newest build of an engine program (`strata-qwen4`, …) or another program built with the engine (the
 *  picture reader `strata-vision`): of the copies in a checkout's build folders and in the downloaded packages, the
 *  one changed last. Returns undefined if there is none. */
export function findEngineBuild(program: string, folders: EngineFolders): EngineBuild | undefined {
    const file = program + (process.platform === 'win32' ? '.exe' : '');
    const builds = folders.checkout ? getBuildFolders(folders.checkout) : [];
    const roots = [...builds, ...listFolders(folders.downloads)];
    const copies = roots.flatMap(root => ['', 'Release', 'bin'].flatMap(sub => {
        const exe = path.join(root, sub, file);
        const info = statSync(exe, { throwIfNoEntry: false });
        return info?.isFile() ? [{ exe, root, builtAt: info.mtimeMs }] : [];
    }));
    const newest = copies.sort((a, b) => b.builtAt - a.builtAt)[0];
    if (!newest)
        return undefined;
    const isOlderThanSource = !!folders.checkout && builds.includes(newest.root)
        && getSourceChangedAt(folders.checkout) > newest.builtAt;
    return { exe: newest.exe, builtAt: newest.builtAt, ...getRuntime(newest.root),
        ...isOlderThanSource && { isOlderThanSource } };
}

/** Gets what the programs of a build or an engine package need at run time, from the build's CMakeCache.txt or the
 *  package's manifest (whose programs carry their libraries beside them). */
function getRuntime(root: string): Pick<EngineBuild, 'backend' | 'libDirs'> {
    try {
        return getBuildRuntime(readFileSync(path.join(root, 'CMakeCache.txt'), 'utf8'));
    } catch { /* not a CMake build folder */ }
    try {
        const manifest = JSON.parse(readFileSync(path.join(root, ENGINE_MANIFEST), 'utf8')) as EngineManifest;
        return { libDirs: [], ...manifest.backend === 'hip' && { backend: 'hip' } };
    } catch {
        return { libDirs: [] };
    }
}

/** The files and folders of a checkout's `engine` folder that its builds compile; a change to them after a build
 *  makes the build out of date. */
const ENGINE_SOURCES = ['src', 'include', 'cmake', 'tools/vision', 'third_party/strata-ggml', 'CMakeLists.txt',
    'third_party/llama.cpp.commit'];

/** How long getSourceChangedAt keeps its answer, in milliseconds: the Models tab asks every few seconds, and a walk
 *  of the engine's source takes tens of milliseconds. */
const SOURCE_TIME_LIFE = 30_000;

/** getSourceChangedAt's answers, by checkout, with when each was found. */
const sourceTimes = new Map<string, { changedAt: number; foundAt: number }>();

/** Gets when the engine source of a checkout last changed (the newest change time of its ENGINE_SOURCES, in
 *  milliseconds since 1970), or 0 if it has none. */
function getSourceChangedAt(checkout: string): number {
    const known = sourceTimes.get(checkout);
    if (known && Date.now() - known.foundAt < SOURCE_TIME_LIFE)
        return known.changedAt;
    let changedAt = 0;
    for (const source of ENGINE_SOURCES) {
        const top = path.join(checkout, 'engine', source);
        const files = statSync(top, { throwIfNoEntry: false })?.isDirectory()
            ? readdirSync(top, { recursive: true, withFileTypes: true }).filter(e => e.isFile())
                .map(e => path.join(e.parentPath, e.name))
            : [top];
        for (const file of files)
            changedAt = Math.max(changedAt, statSync(file, { throwIfNoEntry: false })?.mtimeMs ?? 0);
    }
    sourceTimes.set(checkout, { changedAt, foundAt: Date.now() });
    return changedAt;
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

/** Lists a checkout's build folders, whose top folder holds CMakeCache.txt and whose programs are there, in its
 *  `Release` folder (a Visual Studio generator's) or its `bin` folder (where the picture reader's build puts it):
 *  the `build*` folders of the checkout and of its `engine` folder, and the folders in `engine/build`
 *  (Build-engine's and CMakePresets.json's). */
function getBuildFolders(checkout: string): string[] {
    const engine = path.join(checkout, 'engine');
    return [...listFolders(checkout, /^build/), ...listFolders(engine, /^build/),
        ...listFolders(path.join(engine, 'build'))];
}

/** Lists the folders in `parent` whose names match `pattern`; none if it cannot be read. */
function listFolders(parent: string, pattern = /^/): string[] {
    try {
        return readdirSync(parent, { withFileTypes: true }).filter(e => e.isDirectory() && pattern.test(e.name))
            .map(e => path.join(parent, e.name));
    } catch {
        return [];
    }
}

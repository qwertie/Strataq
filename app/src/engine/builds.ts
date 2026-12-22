import { readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';

import { ENGINE_MANIFEST, isFittingPackage, type EngineBuild, type EngineManifest } from '../base/engines.ts';
import { listFolders } from '../base/file-system.ts';
import { describeLibraries, findLibraryFolder, placeBesidePrograms } from '../downloads/gpu-libraries.ts';

/** Strataq's own folder, which holds `app`, `data` and `benchmarks`: the source checkout the app runs from, or the
 *  folder an installer put it in. */
export const STRATAQ_FOLDER = path.resolve(import.meta.dirname, '../../..');

/** Where engine programs are found: a source checkout's builds and the engine packages Strataq downloaded. */
export interface EngineFolders {
    /** A source checkout whose build folders hold engines built from it; absent where Strataq was installed. */
    checkout?: string;
    /** The folder of downloaded engine packages, one subfolder each. */
    downloads: string;
    /** The folder of the GPU makers' libraries that Strataq downloaded for engine packages (getLibraryFolder). */
    gpuLibraries: string;
}

/** Finds the newest build of an engine program (`strata-qwen4`, …) or another program built with the engine (the
 *  picture reader `strata-vision`): of the copies in a checkout's build folders and in the downloaded packages, the
 *  one changed last. Skips packages that do not fit this app (isFittingPackage), and with `requireLibraries`
 *  packages whose GPU libraries are missing.
 *  Returns undefined if there is none. */
export function findEngineBuild(program: string, folders: EngineFolders, requireLibraries = false)
    : EngineBuild | undefined {
    const file = program + (process.platform === 'win32' ? '.exe' : '');
    const builds = folders.checkout ? getBuildFolders(folders.checkout) : [];
    // (not hidden folders, such as those of packages being unpacked: unpackArchive), nor packages that do not fit
    // this app, which it would start wrongly
    const roots = [...builds, ...listFolders(folders.downloads, /^[^.]/)
        .filter(root => isFittingPackage(readEngineManifest(root)))];
    const copies = roots.flatMap(root => ['', 'Release', 'bin'].flatMap(sub => {
        const exe = path.join(root, sub, file);
        const info = statSync(exe, { throwIfNoEntry: false });
        return info?.isFile() ? [{ exe, root, builtAt: info.mtimeMs }] : [];
    }));
    for (const copy of copies.sort((a, b) => b.builtAt - a.builtAt)) {
        const runtime = getRuntime(copy.root, folders.gpuLibraries);
        if (requireLibraries && runtime.missingLibraries)
            continue;
        const isOlderThanSource = !!folders.checkout && builds.includes(copy.root)
            && getSourceChangedAt(folders.checkout) > copy.builtAt;
        return { exe: copy.exe, builtAt: copy.builtAt, ...runtime,
            ...isOlderThanSource && { isOlderThanSource } };
    }
    return undefined;
}

/** Reads the manifest of the engine package in `folder`; undefined if it has none (a build folder, say). */
export function readEngineManifest(folder: string): EngineManifest | undefined {
    try {
        return JSON.parse(readFileSync(path.join(folder, ENGINE_MANIFEST), 'utf8')) as EngineManifest;
    } catch {
        return undefined;
    }
}

/** Gets what the programs of a build or an engine package need at run time, from the build's CMakeCache.txt or the
 *  package's manifest. A package's GPU libraries are looked for among installed SDKs and in `gpuLibraries` (see
 *  EngineFolders), and the files of theirs that must be beside the programs are put there. */
function getRuntime(root: string, gpuLibraries: string)
    : Pick<EngineBuild, 'backend' | 'libDirs' | 'missingLibraries'> {
    try {
        return getBuildRuntime(readFileSync(path.join(root, 'CMakeCache.txt'), 'utf8'));
    } catch { /* not a CMake build folder */ }
    const manifest = readEngineManifest(root);
    const found = (manifest?.gpuLibraries ?? []).map(libs => ({ libs, folder: findLibraryFolder(libs, gpuLibraries) }));
    for (const { libs, folder } of found) {
        if (folder)
            placeBesidePrograms(libs, folder, root);
    }
    const missing = found.filter(f => !f.folder).map(f => describeLibraries(f.libs));
    return { libDirs: found.flatMap(f => f.folder ? [f.folder] : []),
        ...manifest?.backend === 'hip' && { backend: 'hip' },
        ...missing.length && { missingLibraries: missing.join(' and ') } };
}

/** The files and folders of a checkout's `engine` folder that its builds compile; a change to them after a build
 *  makes the build out of date. */
const ENGINE_SOURCES = ['src', 'include', 'cmake', 'tools/vision', 'third_party/strata-ggml', 'CMakeLists.txt',
    'third_party/llama.cpp.commit'];

/** How long getSourceChangedAt keeps its answer, in milliseconds: the Models page asks every few seconds, and a walk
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
 *  the ROCm folder of their libraries (findBuildRocm). */
export function getBuildRuntime(cmakeCache: string): Pick<EngineBuild, 'backend' | 'libDirs'> {
    // The engine's builds say STRATA_ENABLE_HIP; the picture reader's (engine/tools/vision) STRATA_VISION_HIP
    if (!/^(ON|TRUE|YES|1)$/i.test(readCacheValue(cmakeCache, 'STRATA_ENABLE_HIP')
        ?? readCacheValue(cmakeCache, 'STRATA_VISION_HIP') ?? ''))
        return { libDirs: [] };
    const rocm = findBuildRocm(cmakeCache);
    // One folder is enough for a wheel SDK too: its `_rocm_sdk_devel` holds links to the files of the core and
    // libraries packages and of the device packages for its chips, as `rocm-sdk init` and get-rocm-sdk.ts make them
    return { backend: 'hip', libDirs: rocm ? [path.join(rocm, process.platform === 'win32' ? 'bin' : 'lib')] : [] };
}

/** Finds the ROCm SDK folder that a HIP build (its CMakeCache.txt) was built with, from the HIP compiler's path;
 *  undefined if the build names no HIP compiler. */
export function findBuildRocm(cmakeCache: string): string | undefined {
    // The compiler is in <ROCm>/lib/llvm/bin (the pip SDK), <ROCm>/llvm/bin (Linux) or <ROCm>/bin (the HIP SDK)
    return readCacheValue(cmakeCache, 'CMAKE_HIP_COMPILER')
        ?.match(/^(.*?)[\\/](?:lib[\\/])?(?:llvm[\\/])?bin[\\/][^\\/]+$/)?.[1];
}

/** Reads the value of the variable `name` of a CMakeCache.txt; undefined if it has none. */
export function readCacheValue(cmakeCache: string, name: string): string | undefined {
    return cmakeCache.match(new RegExp(`^${name}:\\w+=(.*)$`, 'm'))?.[1].trim();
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

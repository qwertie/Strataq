/**
 *  Packs an engine build folder into the engine package that Strataq downloads from a GitHub release
 *  (app/src/downloads/engine-releases.ts):
 *
 *      node --experimental-transform-types --disable-warning=ExperimentalWarning \
 *          ci/installer-packaging/package-engines.ts <build folder> <release>
 *
 *  for example with `engine/build/cuda-release v0.4.0` as the arguments, after
 *  `STRATAQ_PORTABLE=ON Build-engine.cmd` (ci/installer-packaging/README.md). It writes
 *  `ci/installer-packaging/out/strataq-engines-<release>-<windows|linux>-<cuda|hip>.<zip|tar.gz>`, which holds the
 *  build's programs and the libraries they open, its `tuning` folder (AMD) and a manifest
 *  (ENGINE_MANIFEST) that says which card the programs are for, which version of the app's contract they speak
 *  (APP_CONTRACT) and which of the GPU maker's libraries they load
 *  (gpu-library-manifests.ts), and a copy of the manifest beside it (`<package name>.json`), which the release offers
 *  too. The GPU maker's libraries are left out: the app downloads them from the maker's site. It fails if a picture
 *  reader is missing.
 */
import { execFileSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';

import { APP_CONTRACT, ENGINE_MANIFEST, type EngineManifest } from '../../app/src/base/engines.ts';
import { getBuildRuntime, readCacheValue } from '../../app/src/engine/builds.ts';
import { findCudaVersion, findRocmBuild, getImportedLibraries, makeCudaLibraries, makeRocmLibraries }
    from './gpu-library-manifests.ts';

/** The programs an engine package holds, without `.exe`. */
const PROGRAMS = ['strata-qwen4', 'strata-ds41', 'strata-nemochonk', 'strata-glimmer', 'strata-vision', 'strata-vision-hip',
    'strataq-util'];

/** Microsoft's C++ runtime libraries that AMD's ROCm libraries for Windows import, which Microsoft lets programs
 *  carry beside them (the "Distributable Code" of Visual Studio's license). The engines link the runtime statically
 *  (STRATA_PORTABLE), so only the GPU libraries need them, on a PC without the Visual C++ Redistributable. */
const MSVC_RUNTIME = /^(msvcp140|vcruntime140(_1)?)\.dll$/i;

const [buildFolder, release] = process.argv.slice(2);
if (!buildFolder || !release) {
    console.error('Usage: package-engines.ts <build folder> <release>');
    process.exit(1);
}
const windows = process.platform === 'win32';
const exe = (program: string) => program + (windows ? '.exe' : '');
const cmakeCache = readFileSync(path.join(buildFolder, 'CMakeCache.txt'), 'utf8');
const backend: EngineManifest['backend'] = getBuildRuntime(cmakeCache).backend ?? 'cuda';
// HIP links these kernels into strata_mmq; CUDA loads them from a separate library.
const libraries = backend === 'cuda' && /^(ON|TRUE|YES|1)$/i.test(
    readCacheValue(cmakeCache, 'STRATA_MMQ_KQUANTS') ?? 'ON')
    ? [windows ? 'strata_kq.dll' : 'libstrata_kq.so'] : [];
for (const file of libraries) {
    if (!existsSync(path.join(buildFolder, file)))
        throw new Error(`${buildFolder} holds no ${file}: build the K-quant prompt kernels before packaging.`);
}
const name = `strataq-engines-${release}-${windows ? 'windows' : 'linux'}-${backend}`;
const out = path.join(import.meta.dirname, 'out');
const contents = path.join(out, name);
rmSync(contents, { recursive: true, force: true });
mkdirSync(contents, { recursive: true });

const programs = PROGRAMS.filter(p => existsSync(path.join(buildFolder, exe(p))));
// Build-engine only warns when a picture reader fails to build
// The app runs strataq-util to read the GPUs for the Activity page, and to find the chip of an AMD card on Windows
const required = ['strata-qwen4', 'strata-vision', 'strataq-util', ...backend === 'hip' ? ['strata-vision-hip'] : []];
for (const program of required) {
    if (!programs.includes(program))
        throw new Error(`${buildFolder} holds no ${program}: build it first (Build-engine says why it was not `
            + 'built).');
}
const binaries = [...programs.map(exe), ...libraries];
for (const file of [...binaries, ...existsSync(path.join(buildFolder, 'tuning')) ? ['tuning'] : []])
    cpSync(path.join(buildFolder, file), path.join(contents, file), { recursive: true });

const imports = [...new Set(binaries.flatMap(f => getImportedLibraries(readFileSync(path.join(buildFolder, f)))))];
const rocm = backend === 'hip' ? findRocmBuild(cmakeCache) : undefined;
const gpuLibraries = [rocm ? await makeRocmLibraries(rocm.version, rocm.chips, imports, windows)
    : await makeCudaLibraries(await findCudaVersion(cmakeCache), windows)];
if (windows && rocm)
    copyMsvcRuntime(contents);
const manifest = JSON.stringify(
    { release, backend, appContract: APP_CONTRACT, gpuLibraries, commit: readBuildCommit() } satisfies EngineManifest);
writeFileSync(path.join(contents, ENGINE_MANIFEST), manifest);
writeFileSync(path.join(out, `${name}.json`), manifest);

// Windows' own tar writes zip files; GNU tar from Git for Windows would take "C:" for another computer's name.
// The entries are named, not packed as ".", because Explorer calls a zip whose names start with "./" invalid.
const archive = path.join(out, `${name}.${windows ? 'zip' : 'tar.gz'}`);
rmSync(archive, { force: true });
execFileSync(windows ? path.join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'tar.exe') : 'tar',
    [windows ? '-acf' : '-czf', archive, '-C', contents, ...readdirSync(contents)], { stdio: 'inherit' });
console.log(`${archive}: ${programs.join(', ')}; it needs ${gpuLibraries.map(l => `${l.vendor} ${l.version}`
    + (l.chips ? ` for ${l.chips.join(', ')}` : '')).join(', ')}`);

/** Copies the MSVC_RUNTIME libraries into `folder` from Visual Studio's folder of redistributable files: the one of
 *  `VCToolsRedistDir`, which a Visual Studio developer prompt sets, else the newest installed. */
function copyMsvcRuntime(folder: string) {
    const redists = process.env.VCToolsRedistDir ? [process.env.VCToolsRedistDir]
        : ['C:\\Program Files', 'C:\\Program Files (x86)'].flatMap(root => findFolders(
            path.join(root, 'Microsoft Visual Studio'), [/^\d+$/, /./, /^VC$/, /^Redist$/, /^MSVC$/, /^\d+\./]));
    const runtime = redists.sort().reverse()
        .flatMap(redist => findFolders(path.join(redist, 'x64'), [/^Microsoft\.VC\d+\.CRT$/]))[0];
    if (!runtime)
        throw new Error('Visual Studio\'s C++ runtime for redistribution (VC\\Redist\\MSVC\\<version>\\x64\\'
            + 'Microsoft.VC<n>.CRT) was not found; run this from a Visual Studio developer prompt.');
    for (const file of readdirSync(runtime).filter(f => MSVC_RUNTIME.test(f)))
        cpSync(path.join(runtime, file), path.join(folder, file));
}

/** Finds the folders below `parent` whose names match `levels`, one pattern for each level of folders. */
function findFolders(parent: string, levels: readonly RegExp[]): string[] {
    if (!levels.length)
        return [parent];
    const names = existsSync(parent) ? readdirSync(parent, { withFileTypes: true })
        .filter(e => e.isDirectory() && levels[0].test(e.name)).map(e => e.name) : [];
    return names.flatMap(n => findFolders(path.join(parent, n), levels.slice(1)));
}

/** The commit Build-engine recorded when it built the engines, if the engine sources were committed. */
function readBuildCommit(): string | undefined {
    const file = path.join(buildFolder, 'strataq-commit.txt');
    return existsSync(file) ? readFileSync(file, 'utf8').trim() || undefined : undefined;
}

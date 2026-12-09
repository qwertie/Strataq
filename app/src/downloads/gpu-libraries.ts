/**
 *  The GPU makers' libraries that Strataq's engine packages load but do not hold (EngineManifest.gpuLibraries):
 *  NVIDIA's CUDA runtime and cuBLAS, AMD's ROCm. An installed SDK that has them is used where it is found (CUDA_PATH,
 *  /usr/local/cuda, ROCM_PATH, /opt/rocm; for ROCm only the exact version, as its file names carry none). Otherwise
 *  they are downloaded from the maker's site into a folder of the app's data that engine packages of the same version
 *  share (getLibraryFolder): only the files the programs need, each checked against the SHA-256 the package's
 *  manifest gives (AMD's: fetched one by one from the maker's zip archives) or the maker's own (NVIDIA's archives).
 */
import { execFile, spawnSync } from 'node:child_process';
import { copyFileSync, existsSync, linkSync, readdirSync, readFileSync } from 'node:fs';
import { readdir, readFile } from 'node:fs/promises';
import path from 'node:path';
import { promisify } from 'node:util';

import { type GpuLibraries, type PathTooLong, type ZipFileRange } from '../base/engines.ts';
import { listFolders } from '../base/file-system.ts';
import { type DownloadItem, type NewDownload } from './queue.ts';

/** The most characters that the path of a file of AMD's libraries may have: Windows' limit (MAX_PATH) less its end
 *  mark. ROCm 10.2.0's hipBLASLt and rocBLAS read their kernel files by plain paths and crash, rather than failing,
 *  when one is longer (a 260-character path crashed, 259 worked). The engine checks the same before it uses them
 *  (engine/include/strata/base/platform/library_paths.hpp). */
export const MAX_AMD_PATH = 259;

/** Gets the folder that the downloaded copy of `libs` goes in, within `root` (the app data's `gpu`): one for each
 *  maker and version, which engine packages share. Keep it short: hipBLASLt's kernel files are up to 132 characters
 *  below it (MAX_AMD_PATH). */
export function getLibraryFolder(root: string, libs: GpuLibraries): string {
    return path.join(root, `${libs.vendor}-${libs.version}`);
}

/** Finds whether the downloaded copy of AMD's `libs` in `root` would have files whose paths are too long for AMD's
 *  libraries (MAX_AMD_PATH), even by the folder's short (8.3) name that getUsableLibDir gives the programs. Returns
 *  the folder and its longest path then; undefined if it fits, and for NVIDIA's libraries and on Linux. */
export function findPathTooLong(libs: GpuLibraries, root: string): PathTooLong | undefined {
    if (process.platform !== 'win32' || libs.vendor !== 'rocm')
        return undefined;
    const folder = getLibraryFolder(root, libs);
    const deepest = Math.max(0, ...libs.archives.flatMap(a => 'files' in a ? a.files.map(f => f.path.length) : []));
    const length = folder.length + 1 + deepest;
    const short = length > MAX_AMD_PATH ? findShortPath(folder) : undefined;
    return length <= MAX_AMD_PATH || short && short.length + 1 + deepest <= MAX_AMD_PATH ? undefined
        : { folder, length, limit: MAX_AMD_PATH };
}

/** Gets the form of library folder `libDir` to put on the programs' library path: itself, or on Windows, if the
 *  path of a kernel file of AMD's libraries in it is too long (MAX_AMD_PATH), its short (8.3) form if that is short
 *  enough. The libraries find their kernel files beside their own DLLs, by the path they were loaded from. */
export function getUsableLibDir(libDir: string): string {
    if (process.platform !== 'win32')
        return libDir;
    const longest = Math.max(0, ...AMD_KERNEL_FOLDERS.flatMap(sub => listFiles(path.join(libDir, sub))
        .map(file => path.join(libDir, sub, file).length)));
    if (longest <= MAX_AMD_PATH)
        return libDir;
    const short = findShortPath(libDir);
    return short && short.length + longest - libDir.length <= MAX_AMD_PATH ? short : libDir;
}

/** Gets the name of `libs` for readers: "NVIDIA's CUDA 13.0.2 libraries". */
export function describeLibraries(libs: GpuLibraries): string {
    return `${libs.vendor === 'cuda' ? "NVIDIA's CUDA" : "AMD's ROCm"} ${libs.version} libraries`;
}

/** Gets the site `libs` come from, for readers. */
export function getLibrarySource(libs: GpuLibraries): string {
    return libs.vendor === 'cuda' ? 'NVIDIA' : 'AMD';
}

/** Finds the folder that the programs can load `libs` from: an installed SDK's, else the downloaded copy in `root`
 *  if it is whole (for some card's chip, if the files differ by chip). Returns undefined if there is neither. */
export function findLibraryFolder(libs: GpuLibraries, root: string): string | undefined {
    return findInstalledLibraries(libs)
        ?? (findDownloadedChip(libs, root) !== undefined
            ? path.join(getLibraryFolder(root, libs), libs.libDir) : undefined);
}

/** Puts the files of `libs` that must be beside the programs (GpuLibraries.beside) from their folder `libDir` into the
 *  programs' folder `programs`, unless it has them: as hard links or, from another drive, copies. */
export function placeBesidePrograms(libs: GpuLibraries, libDir: string, programs: string) {
    for (const name of libs.beside ?? []) {
        const beside = path.join(programs, name);
        if (existsSync(beside))
            continue;
        try {
            linkSync(path.join(libDir, name), beside);
        } catch {
            copyFileSync(path.join(libDir, name), beside);
        }
    }
}

/** Finds the library folder of an installed SDK that has `libs`: one that holds all of their `names`, which for
 *  CUDA carry the version that matters (`cublas64_13.dll`), and for ROCm, whose names carry none, of an SDK of exactly
 *  their version. Returns undefined if there is none. */
export function findInstalledLibraries(libs: GpuLibraries, env: NodeJS.ProcessEnv = process.env): string | undefined {
    const windows = process.platform === 'win32';
    const sdks = libs.vendor === 'cuda'
        ? [env.CUDA_PATH, ...Object.keys(env).filter(k => /^CUDA_PATH_V\d+_\d+$/.test(k)).map(k => env[k]),
            ...windows ? [] : ['/usr/local/cuda', ...listFolders('/usr/local', /^cuda-\d/)]]
        : [env.ROCM_PATH, env.HIP_PATH, ...windows ? [] : ['/opt/rocm', ...listFolders('/opt', /^rocm-\d/)]];
    const folders = sdks.filter(sdk => !!sdk).flatMap(sdk => libs.vendor === 'rocm'
        ? findRocmVersion(sdk!) === libs.version ? [path.join(sdk!, windows ? 'bin' : 'lib')] : []
        : windows ? [path.join(sdk!, 'bin', 'x64'), path.join(sdk!, 'bin')]
        : [path.join(sdk!, 'lib64'), path.join(sdk!, 'targets', 'x86_64-linux', 'lib')]);
    // Linux distributions' CUDA packages put the libraries in the system's own folders
    if (libs.vendor === 'cuda' && !windows)
        folders.push('/usr/lib/x86_64-linux-gnu', '/usr/lib64');
    return folders.find(folder => libs.names.every(name => existsSync(path.join(folder, name))));
}

/** Finds the version of the ROCm SDK in `sdk`: from the `rocm_sdk_core-<version>.dist-info` folder beside it (AMD's
 *  Python wheels, unpacked or installed by pip, whose `_rocm_sdk_core` or `_rocm_sdk_devel` folder is the SDK), or
 *  from its `.info/version` file (AMD's Linux packages: `7.2.4-123`). Returns undefined if it has neither. */
export function findRocmVersion(sdk: string): string | undefined {
    const wheel = listFolders(path.dirname(sdk), /^rocm_sdk_core-.+\.dist-info$/)[0];
    if (wheel)
        return path.basename(wheel).match(/^rocm_sdk_core-(.+)\.dist-info$/)![1];
    // A wheel's .info/version says 10.2.0 for the nightly 10.2.0a20260930 too
    if (path.basename(sdk).startsWith('_rocm_sdk_'))
        return undefined;
    try {
        return readFileSync(path.join(sdk, '.info', 'version'), 'utf8').trim().split('-')[0] || undefined;
    } catch {
        return undefined;
    }
}

/** Finds the card's chip whose files of `libs` the downloaded copy in `root` has whole: null if `libs` are the same
 *  for every card (NVIDIA's) and the copy is whole, undefined if no copy is whole. */
export function findDownloadedChip(libs: GpuLibraries, root: string): string | null | undefined {
    const folder = getLibraryFolder(root, libs);
    const has = (chip: string | null) => libs.names.every(name => existsSync(path.join(folder, libs.libDir, name)))
        && getZipFiles(libs, chip).every(f => existsSync(path.join(folder, f.path)));
    return libs.chips ? libs.chips.find(has) : has(null) ? null : undefined;
}

/** Plans the download of the files of `libs` that their folder in `root` lacks, for a card of chip `chip` (null:
 *  only the files every card needs). Returns undefined if it lacks none. */
export function planLibraryDownload(libs: GpuLibraries, root: string, chip: string | null): NewDownload | undefined {
    const folder = getLibraryFolder(root, libs);
    const missing = (file: string) => !existsSync(path.join(folder, file));
    const items = libs.archives.flatMap((archive): DownloadItem[] => {
        if (!('files' in archive))
            return libs.names.some(name => missing(path.join(libs.libDir, name)))
                ? [{ file: path.join(folder, path.basename(new URL(archive.url).pathname)),
                    link: { url: archive.url, size: archive.size, sha256: archive.sha256 },
                    unpack: { folder, members: archive.members, strip: archive.strip } }]
                : [];
        return getZipFiles(libs, chip, archive.files).filter(f => missing(f.path)).map(f => {
            const file = path.join(folder, f.path);
            const link = { url: archive.url, start: f.start, size: f.length };
            return f.method === 0 ? { file, link: { ...link, sha256: f.sha256 } }
                : { file: `${file}.deflated`, link, unpack: { inflateTo: file, sha256: f.sha256 } };
        });
    });
    return items.length ? { title: describeLibraries(libs) + (chip ? ` for ${chip}` : ''), folder, items }
        : undefined;
}

/** Finds the chips of the computer's AMD cards (`gfx1151`), in the order the HIP runtime numbers them: on Linux from
 *  the kernel's list of compute devices, on Windows (where nothing tells it without the HIP runtime) from
 *  `strataq-util --list-devices`, run as `device` says. Returns an empty list if there are none or it fails. */
export async function findAmdChips(device?: { exe: string; env: NodeJS.ProcessEnv }): Promise<string[]> {
    if (process.platform !== 'win32') {
        const nodes = '/sys/class/kfd/kfd/topology/nodes';
        const properties = await Promise.all((await readdir(nodes).catch(() => []))
            .map(node => readFile(path.join(nodes, node, 'properties'), 'utf8').catch(() => '')));
        return properties.flatMap(text => {
            const version = Number(text.match(/^gfx_target_version (\d+)$/m)?.[1] ?? 0);
            return version ? [getChipName(version)] : [];
        });
    }
    if (!device)
        return [];
    try {
        const { stdout } = await promisify(execFile)(device.exe, ['--list-devices'],
            { env: device.env, windowsHide: true, timeout: 60_000 });
        return [...stdout.matchAll(/\barch (gfx[0-9a-f]+)/g)].map(m => m[1]);
    } catch {
        return [];
    }
}

/** Gets the chip name (`gfx1151`) of the Linux kernel's `gfx_target_version` (110501): the major version in decimal,
 *  then the minor version and the stepping in hex. */
export function getChipName(gfxTargetVersion: number): string {
    const major = Math.floor(gfxTargetVersion / 10000), minor = Math.floor(gfxTargetVersion / 100) % 100;
    return `gfx${major}${minor.toString(16)}${(gfxTargetVersion % 100).toString(16)}`;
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

/** Gets the short (8.3) form of path `p` on Windows: of the deepest folder of it that exists, with the rest as it
 *  is. Undefined if Windows cannot be asked; the long form if the drive keeps no short names. */
function findShortPath(p: string): string | undefined {
    let existing = p;
    while (!existsSync(existing) && path.dirname(existing) !== existing)
        existing = path.dirname(existing);
    // The path goes in through the environment, so that cmd reads no character of it as syntax
    const short = spawnSync('cmd.exe', ['/d /s /c "for %I in ("%STRATAQ_PATH%") do @echo %~sI"'],
        { env: { ...process.env, STRATAQ_PATH: existing }, encoding: 'utf8', windowsHide: true,
            windowsVerbatimArguments: true }).stdout?.trim();
    return short ? short + p.slice(existing.length) : undefined;
}

/** Gets the files of the zip archives of `libs` (or of `files`) that a card of chip `chip` needs (null: those every
 *  card needs). */
function getZipFiles(libs: GpuLibraries, chip: string | null,
    files = libs.archives.flatMap(a => 'files' in a ? a.files : [])): ZipFileRange[] {
    return files.filter(f => !f.chips || chip && f.chips.includes(chip));
}

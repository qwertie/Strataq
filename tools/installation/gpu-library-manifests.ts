/**
 *  Finds the GPU maker's libraries that the programs of an engine build need, for the manifest of its engine package
 *  (EngineManifest.gpuLibraries), from the version of the SDK the build used and the makers' download sites:
 *
 *  - NVIDIA's CUDA runtime and cuBLAS: the archives of NVIDIA's redistributable components, whose list for each CUDA
 *    version gives their sizes and SHA-256; the app downloads them whole and keeps their shared libraries.
 *  - AMD's ROCm: the files of AMD's Python wheels (zip archives) that the programs load, found by following the
 *    libraries' imports from the programs', with the HIP runtime's compiler (loaded by name) and the kernels and data
 *    of rocBLAS and hipBLASLt for the build's chips. The app fetches each file by its byte range; the wheels' RECORD
 *    files give their SHA-256.
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';

import { type GpuLibraries, type LibraryArchive, type ZipFileRange } from '../../app/src/base/engines.ts';
import { findBuildRocm, readCacheValue } from '../../app/src/engine/builds.ts';
import { findRocmVersion } from '../../app/src/downloads/gpu-libraries.ts';
import { fetchBytes, makeHttpError, retryRequest } from '../../app/src/downloads/transfer.ts';
import { getZipDataStart, readZipEntries, readZipFile, type ReadBytes, type ZipEntry }
    from '../../app/src/downloads/zip.ts';
import { getPinnedWheel, ROCM_WHEELS, type RocmWheels } from './rocm-wheels.ts';

/** NVIDIA's redistributable CUDA components, with a list `redistrib_<version>.json` for each CUDA version. */
export const NVIDIA_REDIST = 'https://developer.download.nvidia.com/compute/cuda/redist/';

/** The CUDA components whose shared libraries the engines load (engine/cmake/backends/cuda.cmake links CUDA::cudart
 *  and CUDA::cublas; cuBLAS loads cuBLASLt). */
const CUDA_COMPONENTS = ['cuda_cudart', 'libcublas'];

/** AMD's indexes of ROCm wheels (Python package indexes, with a page for each package that links its wheels), in the
 *  order they are tried: the one of data/rocm-wheels.json, whose version the release's engines are built against
 *  (get-rocm-sdk.ts), then other released versions, then nightly builds. Some have a folder of packages for each
 *  family of chips (`gfx110X-all/`), others a device package for each chip (`rocm-sdk-device-gfx1151`). */
export const ROCM_SOURCES: readonly RocmSource[] = [
    { index: ROCM_WHEELS.index, byFamily: false, pins: ROCM_WHEELS },
    { index: 'https://repo.amd.com/rocm/whl/', byFamily: true },
    { index: 'https://repo.amd.com/rocm/whl-multi-arch/', byFamily: false },
    { index: 'https://rocm.nightlies.amd.com/v2/', byFamily: true },
    { index: 'https://rocm.nightlies.amd.com/whl-multi-arch/', byFamily: false },
];

/** An index of AMD's ROCm wheels. */
export interface RocmSource {
    /** The index's address, which ends in `/`. */
    index: string;
    /** True if the index has a folder of wheels for each family of chips, false if a device wheel for each chip. */
    byFamily: boolean;
    /** The index's wheels of one version, whose addresses and sizes are taken from here rather than from the index's
     *  pages, so that a build of that version gets the wheels its SDK came from (a device-wheel index only). */
    pins?: RocmWheels;
}

/** Libraries that a ROCm library loads by name rather than by its import table: the HIP runtime's compiler
 *  (`amd_comgr.dll`, `amd_comgr0713.dll` in ROCm 7.13, `libamd_comgr.so.3`). */
const LOADED_BY_NAME = /^(amd_comgr[_\d]*\.dll|libamd_comgr\.so\.\d+)$/;

/** Files that rocBLAS and hipBLASLt read at run time: their kernels and tuning data, and rocBLAS's device code
 *  (`.kpack`, read from `../.kpack` beside its library folder). rocSOLVER's device code is left out, as the engines
 *  never launch its kernels. */
const DATA_FILES = /^((bin|lib)\/(rocblas|hipblaslt)\/library\/|\.kpack\/blas_lib_)/;

/** Number of range requests that run at once while reading wheels. */
const PARALLEL_READS = 16;

/** Finds the version of the CUDA Toolkit (`13.0.2`) that a CUDA build (its CMakeCache.txt) was built with: the one
 *  in the `version.json` of the toolkit of its compiler, else the release in NVIDIA's lists whose compiler has the
 *  version of the build's (`nvcc --version`: 13.0.88) and whose cuBLAS matches the toolkit's header:
 *  CUDA 13.0.2 and 13.0.3 differ only in cuBLAS. A toolkit installed from packages (NVIDIA's Linux container images)
 *  or from the redistributable archives has no version.json. */
export async function findCudaVersion(cmakeCache: string): Promise<string> {
    const nvcc = readCacheValue(cmakeCache, 'CMAKE_CUDA_COMPILER');
    if (!nvcc)
        throw new Error('The build names no CUDA compiler (CMAKE_CUDA_COMPILER).');
    const toolkit = path.dirname(path.dirname(nvcc)), file = path.join(toolkit, 'version.json');
    if (existsSync(file))
        return (JSON.parse(readFileSync(file, 'utf8')) as { cuda: { version: string } }).cuda.version;
    const compiler = execFileSync(nvcc, ['--version'], { encoding: 'utf8' }).match(/\bV(\d+\.\d+\.\d+)/)?.[1];
    if (!compiler)
        throw new Error(`${nvcc} --version did not say the compiler's version.`);
    const cublasHeader = ['include', 'targets/x86_64-linux/include']
        .map(folder => path.join(toolkit, folder, 'cublas_api.h')).find(file => existsSync(file));
    const header = cublasHeader ? readFileSync(cublasHeader, 'utf8') : '';
    const cublas = ['MAJOR', 'MINOR', 'PATCH', 'BUILD']
        .map(part => header.match(new RegExp(`^\\s*#\\s*define\\s+CUBLAS_VER_${part}\\s+(\\d+)\\b`, 'm'))?.[1]);
    if (!cublas.every(Boolean))
        throw new Error(`The CUDA Toolkit at ${toolkit} has no readable cuBLAS version in cublas_api.h. `
            + 'Install its development headers: the compiler version alone can name several CUDA releases.');
    return findCudaRelease({ cuda_nvcc: compiler, libcublas: cublas.join('.') });
}

/** Finds the newest CUDA release in NVIDIA's lists at `redist`, among those of the compiler's major and minor
 *  version, whose components have the versions `components` gives (`{ cuda_nvcc: '13.0.88' }`). */
export async function findCudaRelease(components: { cuda_nvcc: string } & Record<string, string>,
    redist = NVIDIA_REDIST): Promise<string> {
    const series = components.cuda_nvcc.split('.').slice(0, 2).join('.') + '.';
    const releases = [...new Set([...(await fetchText(redist)).matchAll(/redistrib_(\d+\.\d+\.\d+)\.json/g)]
        .map(m => m[1]).filter(r => r.startsWith(series)))]
        .sort((a, b) => Number(b.split('.')[2]) - Number(a.split('.')[2]));
    for (const release of releases) {
        const list = await fetchJson<Record<string, { version?: string }>>(`${redist}redistrib_${release}.json`);
        if (Object.entries(components).every(([component, version]) => list[component]?.version === version))
            return release;
    }
    throw new Error(`None of NVIDIA's lists at ${redist} has a CUDA release of ${Object.entries(components)
        .map(([c, v]) => `${c} ${v}`).join(' and ')}, so the version of the toolkit that the build used is unknown.`);
}

/** Finds the version of ROCm and the chips (`gfx1151`) that a HIP build (its CMakeCache.txt) was built for. */
export function findRocmBuild(cmakeCache: string): { version: string; chips: string[] } {
    const sdk = findBuildRocm(cmakeCache);
    const version = sdk && findRocmVersion(sdk);
    if (!version)
        throw new Error(`The version of the build's ROCm SDK (${sdk ?? 'none named'}) was not found: it has neither a `
            + 'rocm_sdk_core-<version>.dist-info folder beside it nor a .info/version file.');
    const chips = (readCacheValue(cmakeCache, 'CMAKE_HIP_ARCHITECTURES') ?? readCacheValue(cmakeCache, 'GPU_TARGETS')
        ?? '').split(/[;,]/).map(c => c.trim()).filter(Boolean);
    if (!chips.length)
        throw new Error('The build names no chips (CMAKE_HIP_ARCHITECTURES).');
    return { version, chips };
}

/** Gets NVIDIA's CUDA runtime and cuBLAS of CUDA `version` for Windows or Linux (`windows`), from NVIDIA's list of
 *  its redistributable components at `redist`. */
export async function makeCudaLibraries(version: string, windows: boolean, redist = NVIDIA_REDIST)
    : Promise<GpuLibraries> {
    const list = await fetchJson<Record<string, Record<string, RedistArchive>>>(`${redist}redistrib_${version}.json`);
    const major = version.split('.')[0];
    // CUDA 13 moved the Windows libraries to bin\x64
    const [members, strip] = !windows ? ['*/lib/*.so*', 2] : Number(major) >= 13 ? ['*/bin/x64/*.dll', 3]
        : ['*/bin/*.dll', 2];
    return { vendor: 'cuda', version, libDir: '',
        names: ['cudart', 'cublas', 'cublasLt'].map(n => windows ? `${n}64_${major}.dll` : `lib${n}.so.${major}`),
        archives: CUDA_COMPONENTS.map(component => {
            const archive = list[component]?.[windows ? 'windows-x86_64' : 'linux-x86_64'];
            if (!archive)
                throw new Error(`NVIDIA's list for CUDA ${version} has no ${component} for this system.`);
            return { url: redist + archive.relative_path, size: Number(archive.size), sha256: archive.sha256,
                members: [members], strip };
        }) };
}

/** Gets the files of AMD's ROCm `version` that `imports` (the libraries the programs import) need on Windows or Linux
 *  (`windows`), for cards of `chips`, from the first of `sources` that has the version. */
export async function makeRocmLibraries(version: string, chips: readonly string[], imports: readonly string[],
    windows: boolean, sources = ROCM_SOURCES): Promise<GpuLibraries> {
    let wheels: Wheel[] | undefined;
    for (const source of sources) {
        wheels = await findRocmWheels(source, version, chips, windows ? 'win_amd64' : 'linux_x86_64');
        if (wheels)
            break;
    }
    if (!wheels)
        throw new Error(`None of AMD's indexes (${sources.map(s => s.index).join(', ')}) has ROCm ${version} for `
            + `${chips.join(', ')}.`);
    const libDir = windows ? 'bin' : 'lib';
    const files = new Map<string, WheelFile[]>();
    for (const wheel of wheels) {
        for (const file of wheel.files)
            files.set(file.path, [...files.get(file.path) ?? [], file]);
    }
    const byName = (name: string) => [...files.values()].flat()
        .filter(f => path.posix.basename(f.path).toLowerCase() === name.toLowerCase());
    // The libraries the programs load, and theirs in turn
    const roots = imports.filter(name => byName(name).length);
    const needed = new Set<WheelFile>();
    const queue = [...roots, ...new Set([...files.keys()].map(f => path.posix.basename(f))
        .filter(n => LOADED_BY_NAME.test(n)))];
    for (const name of queue) {
        const found = byName(name).filter(f => !needed.has(f));
        if (!found.length)
            continue;
        found.forEach(f => needed.add(f));
        for (const dependency of getImportedLibraries(await found[0].read()))
            queue.push(dependency);
    }
    for (const file of [...files.values()].flat()) {
        if (DATA_FILES.test(file.path))
            needed.add(file);
    }
    const archives = await Promise.all(wheels.map(async wheel => ({ url: wheel.url,
        files: await mapInParallel(wheel.files.filter(f => needed.has(f)), f => f.getRange()) })));
    const runtime = [...needed].filter(f => f.isCore && path.posix.dirname(f.path) === libDir)
        .map(f => path.posix.basename(f.path));
    return { vendor: 'rocm', version, libDir, names: roots, chips: [...chips],
        ...windows && { beside: [...new Set(runtime)] },
        archives: archives.filter(a => a.files.length) satisfies LibraryArchive[] };
}

/** Finds the family of AMD chips (`gfx110X-all`) among `families` (an index's folders) whose wheels hold the files
 *  of `chip` (`gfx1103`): a family named after the chip itself, else one whose `X` stands for the chip's last digit,
 *  preferring one for all its chips (`-all`) to one for some (`-dgpu`). Returns undefined if none has it. */
export function findChipFamily(chip: string, families: readonly string[]): string | undefined {
    const matching = families.filter(f => new RegExp(`^${f.split('-')[0].replace(/X/g, '[0-9a-z]')}$`).test(chip));
    return matching.find(f => f.split('-')[0] === chip) ?? matching.find(f => f.endsWith('-all')) ?? matching[0];
}

/** Gets the names of the shared libraries that a program or library (a Windows PE file or a Linux ELF file) imports,
 *  delay-loaded ones included. */
export function getImportedLibraries(bytes: Buffer): string[] {
    const readName = (at: number) => bytes.toString('latin1', at, bytes.indexOf(0, at));
    if (bytes.readUInt32BE(0) === 0x7f454c46)
        return getElfImports(bytes, readName);
    const pe = bytes.readUInt32LE(0x3c);
    if (bytes.readUInt32LE(pe) !== 0x4550)
        throw new Error('The file is neither a PE nor an ELF file.');
    const sectionCount = bytes.readUInt16LE(pe + 6), optional = pe + 24;
    const sections = optional + bytes.readUInt16LE(pe + 20);
    const directories = optional + (bytes.readUInt16LE(optional) === 0x20b ? 112 : 96);
    const toOffset = (rva: number) => {
        for (let s = sections; s < sections + 40 * sectionCount; s += 40) {
            const start = bytes.readUInt32LE(s + 12);
            if (rva >= start && rva < start + Math.max(bytes.readUInt32LE(s + 8), bytes.readUInt32LE(s + 16)))
                return rva - start + bytes.readUInt32LE(s + 20);
        }
        throw new Error(`The PE file has no section at ${rva}.`);
    };
    const names: string[] = [];
    // The import table (directory 1; 20-byte entries, name at 12) and the delay-load table (13; 32 bytes, name at 4)
    for (const [directory, size, nameAt] of [[1, 20, 12], [13, 32, 4]]) {
        const rva = bytes.readUInt32LE(directories + 8 * directory);
        for (let at = rva && toOffset(rva); rva && bytes.readUInt32LE(at + nameAt); at += size)
            names.push(readName(toOffset(bytes.readUInt32LE(at + nameAt))));
    }
    return names;
}

/** Gets the libraries an ELF file needs (its DT_NEEDED entries); `readName` reads a string at a file offset. */
function getElfImports(bytes: Buffer, readName: (at: number) => string): string[] {
    const headers = Number(bytes.readBigUInt64LE(32)), size = bytes.readUInt16LE(54), count = bytes.readUInt16LE(56);
    const segments = Array.from({ length: count }, (_, i) => headers + i * size).map(at => ({
        type: bytes.readUInt32LE(at), offset: Number(bytes.readBigUInt64LE(at + 8)),
        address: Number(bytes.readBigUInt64LE(at + 16)), size: Number(bytes.readBigUInt64LE(at + 32)) }));
    const dynamic = segments.find(s => s.type === 2);
    if (!dynamic)
        return [];
    const needed: number[] = [];
    let strings = 0;
    for (let at = dynamic.offset; ; at += 16) {
        const tag = Number(bytes.readBigInt64LE(at)), value = Number(bytes.readBigUInt64LE(at + 8));
        if (tag === 0)
            break;
        if (tag === 1)
            needed.push(value);
        else if (tag === 5)
            strings = value;
    }
    const load = segments.find(s => s.type === 1 && strings >= s.address && strings < s.address + s.size);
    return load ? needed.map(n => readName(strings - load.address + load.offset + n)) : [];
}

/** An archive of a CUDA component for one platform, as NVIDIA's list of them gives it. */
interface RedistArchive {
    relative_path: string;
    sha256: string;
    /** Its size in bytes, in decimal. */
    size: string;
}

/** A wheel of ROCm and the files of it that may go in the library folder. */
interface Wheel {
    url: string;
    files: WheelFile[];
}

/** A file of a wheel, with where it goes. */
interface WheelFile {
    /** Where it goes in the library folder: its path in the wheel without the wheel's top folder. */
    path: string;
    /** The chips whose cards need it; absent if every card does. */
    chips?: string[];
    /** True if it is from the wheel every card needs (`rocm_sdk_core`): the HIP runtime. */
    isCore: boolean;
    /** Reads the file. */
    read(): Promise<Buffer>;
    /** Gets where it is in its wheel, and its SHA-256. */
    getRange(): Promise<ZipFileRange>;
}

/** Finds the wheels of ROCm `version` for the platform `platform` (a wheel's platform tag) and `chips` in `source`,
 *  with their files. Returns undefined if the source lacks the version. */
async function findRocmWheels(source: RocmSource, version: string, chips: readonly string[], platform: string)
    : Promise<Wheel[] | undefined> {
    const packages: { index: string; project: string; chips: string[] }[] = [];
    if (source.byFamily) {
        const families = [...(await fetchText(source.index)).matchAll(/href="([^"/]+)\/"/g)].map(m => m[1]);
        const byFamily = new Map<string, string[]>();
        for (const chip of chips) {
            const family = findChipFamily(chip, families);
            if (!family)
                return undefined;
            byFamily.set(family, [...byFamily.get(family) ?? [], chip]);
        }
        // The core package is the same in every family's folder
        packages.push({ index: `${source.index}${[...byFamily.keys()][0]}/`, project: 'rocm-sdk-core', chips: [] },
            ...[...byFamily].map(([family, familyChips]) => ({ index: `${source.index}${family}/`,
                project: `rocm-sdk-libraries-${family.toLowerCase()}`, chips: familyChips })));
    } else {
        packages.push(...['rocm-sdk-core', 'rocm-sdk-libraries'].map(project => ({ index: source.index, project,
            chips: [] })), ...chips.map(chip => ({ index: source.index, project: `rocm-sdk-device-${chip}`,
            chips: [chip] })));
    }
    const pins = source.pins?.version === version ? source.pins : undefined;
    const found: { url: string; size?: number }[] = [];
    for (const p of packages) {
        const wheel = pins ? getPinnedWheel(pins, p.project.replace(/^rocm-sdk-/, ''), platform)
            : await findWheelUrl(p.index, p.project, version, platform).then(url => url && { url });
        if (!wheel && !found.length)
            return undefined;
        if (!wheel)
            throw new Error(`${p.index}${p.project}/ has no wheel of ROCm ${version} for ${platform}.`);
        found.push(wheel);
    }
    return Promise.all(packages.map((p, i) => readWheel(found[i].url, found[i].size, p.chips, chips,
        p.project === 'rocm-sdk-core')));
}

/** Finds the address of the wheel of `project` (`rocm-sdk-core`) of `version` for the platform `platform` (a wheel's
 *  platform tag) on its page of the package index `index`. Returns undefined if the page lacks it. */
async function findWheelUrl(index: string, project: string, version: string, platform: string)
    : Promise<string | undefined> {
    const page = new URL(`${project}/`, index).href;
    const text = await retryRequest(async () => {
        const response = await fetch(page);
        if (response.status === 404)
            return undefined;
        if (!response.ok)
            throw makeHttpError(response.status, `${page} could not be read (${response.status}).`);
        return response.text();
    });
    if (text === undefined)
        return undefined;
    const file = `${project.replace(/-/g, '_')}-${version}-py3-none-${platform}.whl`;
    const href = [...text.matchAll(/href="([^"#]+)/g)].map(m => m[1])
        .find(h => decodeURIComponent(h.split('/').at(-1)!) === file);
    return href && new URL(href, page).href;
}

/** Reads the list of files of the wheel at `url` (of `size` bytes, if known), whose files are for cards of
 *  `wheelChips` (empty: every card), and keeps those that may go in the library folder: the files in its top folders
 *  named `_rocm_sdk_*` (not the development SDK's, `_rocm_sdk_devel`, of which device wheels hold a second copy), for
 *  no chip or one of `chips`. */
async function readWheel(url: string, size: number | undefined, wheelChips: readonly string[],
    chips: readonly string[], isCore: boolean): Promise<Wheel> {
    const read: ReadBytes = (start, length) => retryRequest(() => fetchBytes(url, start, length));
    const entries = await readZipEntries(read, size ?? await retryRequest(async () => {
        const head = await fetch(url, { method: 'HEAD' });
        if (!head.ok)
            throw makeHttpError(head.status, `${url} could not be read (${head.status}).`);
        return Number(head.headers.get('content-length'));
    }));
    const record = entries.find(e => /^[^/]+\.dist-info\/RECORD$/.test(e.name));
    const hashes = new Map(record ? String(await readZipFile(read, record)).split(/\r?\n/).map(line => {
        const [file, hash] = line.split(',');
        return [file, hash?.startsWith('sha256=') ? Buffer.from(hash.slice(7), 'base64url').toString('hex') : ''];
    }) : []);
    const files = entries.filter(e => /^_rocm_sdk_(?!devel\/)[^/]*\/.+[^/]$/.test(e.name)).flatMap((e): WheelFile[] => {
        const file = e.name.slice(e.name.indexOf('/') + 1), chip = file.match(/gfx[0-9a-f]+/)?.[0];
        if (chip && !chips.includes(chip))
            return [];
        const fileChips = chip ? [chip] : wheelChips.length ? [...wheelChips] : undefined;
        return [{ path: file, ...fileChips && { chips: fileChips }, isCore, read: () => readZipFile(read, e),
            getRange: async () => ({ path: file, ...await getRange(read, e, hashes.get(e.name)),
                ...fileChips && { chips: fileChips } }) }];
    });
    return { url, files };
}

/** Gets where the bytes of the wheel file `entry` are, with its SHA-256: `sha256` (from the wheel's RECORD) or, if
 *  the RECORD lacks it, that of the file read. */
async function getRange(read: ReadBytes, entry: ZipEntry, sha256: string | undefined)
    : Promise<Omit<ZipFileRange, 'path' | 'chips'>> {
    if (entry.method !== 0 && entry.method !== 8)
        throw new Error(`${entry.name} is stored in a way Strataq cannot unpack (zip method ${entry.method}).`);
    return { start: await getZipDataStart(read, entry), length: entry.compressedSize, method: entry.method,
        sha256: sha256 || createHash('sha256').update(await readZipFile(read, entry)).digest('hex') };
}

/** Gets `work` of each of `items`, running PARALLEL_READS at a time, in the order of `items`. */
async function mapInParallel<T, R>(items: readonly T[], work: (item: T) => Promise<R>): Promise<R[]> {
    const results: R[] = [];
    let next = 0;
    await Promise.all(Array.from({ length: PARALLEL_READS }, async () => {
        while (next < items.length) {
            const i = next++;
            results[i] = await work(items[i]);
        }
    }));
    return results;
}

/** Reads the JSON file at `url`. */
async function fetchJson<T>(url: string): Promise<T> {
    return JSON.parse(await fetchText(url)) as T;
}

/** Reads the text file at `url`; throws if it cannot be read. */
async function fetchText(url: string): Promise<string> {
    return retryRequest(async () => {
        const response = await fetch(url);
        if (!response.ok)
            throw makeHttpError(response.status, `${url} could not be read (${response.status}).`);
        return response.text();
    });
}

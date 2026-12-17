import { execFile, execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer, type Server } from 'node:http';
import { type AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import { deflateRawSync } from 'node:zlib';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';

import { type GpuLibraries } from '../src/base/engines.ts';
import { TYPESCRIPT_NODE_FLAGS } from '../src/base/node-flags.ts';
import { findDownloadedChip, findInstalledLibraries, findLibraryFolder, findPathTooLong, findRocmVersion,
    getChipName, getLibraryFolder, planLibraryDownload }
    from '../src/downloads/gpu-libraries.ts';
import { findShortPath, getUsableLibDir, MAX_AMD_PATH } from '../src/base/gpu-library-paths.ts';
import { DownloadQueue } from '../src/downloads/queue.ts';
import { getZipDataStart, inflateZipData, readZipEntries, readZipFile, type ReadBytes } from '../src/downloads/zip.ts';
import { findChipFamily, findCudaRelease, findCudaVersion, getImportedLibraries, makeCudaLibraries,
    makeRocmLibraries }
    from '../../ci/installer-packaging/gpu-library-manifests.ts';
import { type RocmWheels } from '../../ci/installer-packaging/rocm-wheels.ts';

vi.mock('node:child_process', async importOriginal => ({
    ...await importOriginal<typeof import('node:child_process')>(),
    execFileSync: vi.fn(),
}));

/** The files the test server serves, by path. */
const FILES = new Map<string, Buffer>();
let server: Server;
let base: string;
let scratch: string;

beforeAll(async () => {
    scratch = await mkdtemp(path.join(tmpdir(), 'strataq-gpu-libraries-'));
    server = createServer((req, res) => {
        const file = FILES.get(req.url!);
        if (!file) {
            res.writeHead(404).end();
            return;
        }
        const range = req.headers.range?.match(/^bytes=(\d+)-(\d*)$/);
        const start = range ? Number(range[1]) : 0, end = range?.[2] ? Number(range[2]) : file.length - 1;
        res.writeHead(range ? 206 : 200, { 'Content-Length': end - start + 1,
            ...range && { 'Content-Range': `bytes ${start}-${end}/${file.length}` } });
        res.end(req.method === 'HEAD' ? undefined : file.subarray(start, end + 1));
    });
    await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
    base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

afterAll(async () => {
    server.close();
    await rm(scratch, { recursive: true, force: true });
});

describe('zip archives', () => {
    const files = [{ name: 'top/a.txt', data: Buffer.from('stored file') },
        { name: 'top/bin/b.dll', data: Buffer.alloc(5000, 'b'), deflate: true }];

    it('does not publish a partial library when decompression fails', async () => {
        const data = path.join(scratch, 'truncated.deflated'), to = path.join(scratch, 'truncated.dll');
        const compressed = deflateRawSync(Buffer.alloc(100_000, 'a'));
        await writeFile(data, compressed.subarray(0, compressed.length - 2));
        await expect(inflateZipData(data, to, 'unused')).rejects.toThrow();
        await expect(readFile(to)).rejects.toThrow();
        await expect(readFile(`${to}.part`)).rejects.toThrow();
    });

    it.each([false, true])('lists files, finds their bytes and unpacks them (zip64: %s)', async zip64 => {
        const zip = makeZip(files, zip64);
        const read: ReadBytes = async (start, length) => zip.subarray(start, start + length);
        const entries = await readZipEntries(read, zip.length);
        expect(entries.map(e => [e.name, e.method, e.size]))
            .toEqual([['top/a.txt', 0, 11], ['top/bin/b.dll', 8, 5000]]);
        expect(String(await readZipFile(read, entries[0]))).toBe('stored file');
        expect(await readZipFile(read, entries[1])).toEqual(files[1].data);
        const start = await getZipDataStart(read, entries[1]);
        const data = path.join(scratch, `b-${zip64}.deflated`), to = path.join(scratch, `b-${zip64}.dll`);
        await writeFile(data, zip.subarray(start, start + entries[1].compressedSize));
        await inflateZipData(data, to, sha256(files[1].data));
        expect(await readFile(to)).toEqual(files[1].data);
        await expect(inflateZipData(data, to, sha256(Buffer.from('other')))).rejects.toThrow(/damaged/);
    });
});

describe('getImportedLibraries', () => {
    it('reads the import and delay-load tables of a PE file', () => {
        expect(getImportedLibraries(makePe(['amdhip64_7.dll', 'rocm_kpack.dll'], ['hipblas.dll'])))
            .toEqual(['amdhip64_7.dll', 'rocm_kpack.dll', 'hipblas.dll']);
    });

    it('reads the libraries that this Node.js program needs', async () => {
        expect(getImportedLibraries(await readFile(process.execPath)))
            .toContainEqual(process.platform === 'win32' ? expect.stringMatching(/^kernel32\.dll$/i) : 'libc.so.6');
    });
});

describe('chips', () => {
    it('names the Linux kernel\'s gfx_target_version', () => {
        expect([110501, 100300, 90010, 120001].map(getChipName)).toEqual(['gfx1151', 'gfx1030', 'gfx90a', 'gfx1201']);
    });

    it('finds the family of a chip among an index\'s folders', () => {
        const families = ['gfx110X-dgpu', 'gfx110X-all', 'gfx103X-all', 'gfx1151', 'gfx120X-all', 'gfx94X-dcgpu'];
        expect(['gfx1100', 'gfx1103', 'gfx1151', 'gfx1201', 'gfx1031', 'gfx942', 'gfx1150'].map(c =>
            findChipFamily(c, families))).toEqual(['gfx110X-all', 'gfx110X-all', 'gfx1151', 'gfx120X-all',
            'gfx103X-all', 'gfx94X-dcgpu', undefined]);
    });
});

describe('making the manifest', () => {
    it('finds the CUDA release of a toolkit\'s components in NVIDIA\'s lists', async () => {
        // NVIDIA's index of its lists, and the compiler and cuBLAS of each release (as NVIDIA's: 13.0.2 and 13.0.3
        // share their compiler)
        const releases: Record<string, [string, string]> = { '12.9.1': ['12.9.86', '12.9.1.4'],
            '13.0.1': ['13.0.48', '13.0.2.14'], '13.0.2': ['13.0.88', '13.1.0.3'], '13.0.3': ['13.0.88', '13.1.1.3'],
            '13.1.0': ['13.1.80', '13.2.0.9'] };
        FILES.set('/index/', Buffer.from(Object.keys(releases)
            .map(r => `<a href="redistrib_${r}.json">redistrib_${r}.json</a>`).join('\n')));
        for (const [release, [nvcc, cublas]] of Object.entries(releases))
            FILES.set(`/index/redistrib_${release}.json`, Buffer.from(JSON.stringify(
                { cuda_nvcc: { version: nvcc }, libcublas: { version: cublas } })));
        const redist = `${base}/index/`;
        expect(await findCudaRelease({ cuda_nvcc: '13.0.88', libcublas: '13.1.0.3' }, redist)).toBe('13.0.2');
        // Without cuBLAS's version, the newest of the compiler's releases
        expect(await findCudaRelease({ cuda_nvcc: '13.0.88' }, redist)).toBe('13.0.3');
        await expect(findCudaRelease({ cuda_nvcc: '13.0.99' }, redist)).rejects.toThrow(/cuda_nvcc 13\.0\.99/);
    });

    it('takes the CUDA version from the toolkit\'s version.json first', async () => {
        const toolkit = path.join(scratch, 'cuda');
        await mkdir(toolkit, { recursive: true });
        await writeFile(path.join(toolkit, 'version.json'), JSON.stringify({ cuda: { version: '13.0.1' } }));
        expect(await findCudaVersion(`CMAKE_CUDA_COMPILER:FILEPATH=${toolkit}/bin/nvcc.exe\n`)).toBe('13.0.1');
    });

    it('refuses to guess a CUDA release without the cuBLAS header version', async () => {
        const toolkit = path.join(scratch, 'cuda-no-header');
        vi.mocked(execFileSync).mockReturnValue('Cuda compilation tools, release 13.0, V13.0.88');
        await expect(findCudaVersion(`CMAKE_CUDA_COMPILER:FILEPATH=${toolkit}/bin/nvcc\n`))
            .rejects.toThrow(/compiler version alone can name several CUDA releases/);
    });

    it('reads cuBLAS headers in the Linux target folder with preprocessor whitespace', async () => {
        const toolkit = path.join(scratch, 'cuda-target-header');
        const include = path.join(toolkit, 'targets/x86_64-linux/include');
        await mkdir(include, { recursive: true });
        await writeFile(path.join(include, 'cublas_api.h'), ['MAJOR 13', 'MINOR 1', 'PATCH 0', 'BUILD 3']
            .map(part => `  # define CUBLAS_VER_${part.replace(' ', '\t')}\n`).join(''));
        vi.mocked(execFileSync).mockReturnValue('Cuda compilation tools, release 13.0, V13.0.88');
        const request = vi.spyOn(globalThis, 'fetch')
            .mockResolvedValueOnce(new Response('redistrib_13.0.2.json'))
            .mockResolvedValueOnce(Response.json({ cuda_nvcc: { version: '13.0.88' },
                libcublas: { version: '13.1.0.3' } }));
        try {
            expect(await findCudaVersion(`CMAKE_CUDA_COMPILER:FILEPATH=${toolkit}/bin/nvcc\n`)).toBe('13.0.2');
        } finally {
            request.mockRestore();
        }
    });

    it('retries a temporary failure while reading a CUDA component list', async () => {
        const request = vi.spyOn(globalThis, 'fetch')
            .mockResolvedValueOnce(new Response('redistrib_13.0.2.json'))
            .mockResolvedValueOnce(new Response('temporarily unavailable', { status: 503 }))
            .mockResolvedValueOnce(Response.json({ cuda_nvcc: { version: '13.0.88' } }));
        try {
            expect(await findCudaRelease({ cuda_nvcc: '13.0.88' }, `${base}/retry/`)).toBe('13.0.2');
            expect(request).toHaveBeenCalledTimes(3);
        } finally {
            request.mockRestore();
        }
    });

    it('reports a missing CUDA component list without choosing another release', async () => {
        const request = vi.spyOn(globalThis, 'fetch')
            .mockResolvedValueOnce(new Response('redistrib_13.0.2.json redistrib_13.0.1.json'))
            .mockResolvedValueOnce(new Response('missing', { status: 404 }));
        try {
            await expect(findCudaRelease({ cuda_nvcc: '13.0.88' }, `${base}/missing/`))
                .rejects.toThrow(/404/);
            expect(request).toHaveBeenCalledTimes(2);
        } finally {
            request.mockRestore();
        }
    });

    it('refuses to package a CUDA build missing its enabled K-quant library', async () => {
        const build = path.join(scratch, 'missing-kq');
        await mkdir(build, { recursive: true });
        await writeFile(path.join(build, 'CMakeCache.txt'), 'STRATA_MMQ_KQUANTS:BOOL=ON\n');
        const packageEngines = path.resolve('../ci/installer-packaging/package-engines.ts');
        await expect(promisify(execFile)(process.execPath,
            [...TYPESCRIPT_NODE_FLAGS, packageEngines, build, 'test-missing-kq']))
            .rejects.toThrow(/build the K-quant prompt kernels before packaging/);
    });

    it('takes NVIDIA\'s archives from its list for the CUDA version', async () => {
        FILES.set('/redist/redistrib_13.0.2.json', Buffer.from(JSON.stringify(Object.fromEntries(
            ['cuda_cudart', 'libcublas'].map(c => [c, { 'windows-x86_64':
                { relative_path: `${c}/windows-x86_64/${c}.zip`, sha256: 'ab', size: '123' } }])))));
        expect(await makeCudaLibraries('13.0.2', true, `${base}/redist/`)).toEqual({ vendor: 'cuda',
            version: '13.0.2', libDir: '', names: ['cudart64_13.dll', 'cublas64_13.dll', 'cublasLt64_13.dll'],
            archives: ['cuda_cudart', 'libcublas'].map(c => ({ url: `${base}/redist/${c}/windows-x86_64/${c}.zip`,
                size: 123, sha256: 'ab', members: ['*/bin/x64/*.dll'], strip: 3 })) });
        await expect(makeCudaLibraries('13.0.2', false, `${base}/redist/`)).rejects.toThrow(/no cuda_cudart/);
    });

    it('takes the ROCm files the programs need, by following their imports through AMD\'s wheels', async () => {
        const libs = await serveRocm();
        expect(libs).toMatchObject({ vendor: 'rocm', version: '7.13.0', libDir: 'bin', chips: ['gfx1151'],
            names: ['amdhip64_7.dll', 'rocblas.dll'], beside: ['amdhip64_7.dll', 'amd_comgr.dll', 'rocm_kpack.dll'] });
        const kept = libs.archives.flatMap(a => 'files' in a ? a.files.map(f => [f.path, f.chips]) : []);
        expect(kept).toEqual([['bin/amdhip64_7.dll', undefined], ['bin/amd_comgr.dll', undefined],
            ['bin/rocm_kpack.dll', undefined], ['bin/rocblas.dll', ['gfx1151']],
            ['bin/rocblas/library/Kernels_gfx1151.hsaco', ['gfx1151']], ['bin/rocblas/library/TensileManifest.txt',
                ['gfx1151']]]);
    });

    it('takes the wheels of a version that rocm-wheels.json pins from it, not from the index\'s pages',
        async () => {
            const index = `${base}/pinned/`;
            const pins: RocmWheels = { version: '7.13.0', index, wheels: {
                core: servePinnedWheel('core', [{ name: '_rocm_sdk_core/bin/amdhip64_7.dll', data: makePe([]) }]),
                libraries: servePinnedWheel('libraries', [{ name: '_rocm_sdk_libraries/bin/rocblas.dll',
                    data: makePe(['amdhip64_7.dll'], [], 'rocblas') }]),
                'device-gfx1151': servePinnedWheel('device-gfx1151', [
                    { name: '_rocm_sdk_libraries/bin/rocblas/library/k.hsaco', data: Buffer.from('k') }]) } };
            const make = (version: string) => makeRocmLibraries(version, ['gfx1151'], ['rocblas.dll'], true,
                [{ index, byFamily: false, pins }]);
            const libs = await make('7.13.0');
            expect(libs.archives.map(a => 'files' in a && [a.url, a.files.map(f => f.path)])).toEqual([
                [`${index}rocm-sdk-core/rocm_sdk_core-7.13.0-py3-none-win_amd64.whl`, ['bin/amdhip64_7.dll']],
                [`${index}rocm-sdk-libraries/rocm_sdk_libraries-7.13.0-py3-none-win_amd64.whl`, ['bin/rocblas.dll']],
                [`${index}rocm-sdk-device-gfx1151/rocm_sdk_device_gfx1151-7.13.0-py3-none-win_amd64.whl`,
                    ['bin/rocblas/library/k.hsaco']]]);
            // Another version is looked for on the index's pages, which it lacks
            await expect(make('7.12.0')).rejects.toThrow(/None of AMD's indexes/);

            /** Serves the Windows wheel of the package `name` (core, libraries, device-<chip>) where the pins say. */
            function servePinnedWheel(name: string, files: { name: string; data: Buffer }[]) {
                const file = `rocm_sdk_${name.replaceAll('-', '_')}-7.13.0-py3-none-win_amd64.whl`;
                return { win_amd64: { size: serveWheel(`/pinned/rocm-sdk-${name}/${file}`, files), sha256: '' } };
            }
        });
});

describe('getting the libraries', () => {
    it('downloads the files a chip needs from the zip archives, and finds them whole afterwards', async () => {
        const libs = await serveRocm();
        const root = await mkdtemp(path.join(scratch, 'libraries-'));
        expect(findDownloadedChip(libs, root)).toBeUndefined();
        const planned = planLibraryDownload(libs, root, null)!.items.map(i => i.file.replace(/\.deflated$/, ''));
        expect(planned).toEqual(['amdhip64_7.dll', 'amd_comgr.dll', 'rocm_kpack.dll']
            .map(f => path.join(root, 'rocm-7.13.0', 'bin', f)));
        await runDownload(planLibraryDownload(libs, root, 'gfx1151')!);
        expect(findDownloadedChip(libs, root)).toBe('gfx1151');
        expect(findLibraryFolder(libs, root)).toBe(path.join(getLibraryFolder(root, libs), 'bin'));
        expect(await readFile(path.join(getLibraryFolder(root, libs), 'bin', 'rocblas.dll')))
            .toEqual(makePe(['amdhip64_7.dll'], [], 'rocblas'));
        expect(planLibraryDownload(libs, root, 'gfx1151')).toBeUndefined();
    });

    it('downloads a whole archive and unpacks the files that match its members', async () => {
        const contents = path.join(scratch, 'cuda-archive');
        await mkdir(path.join(contents, 'top', 'lib'), { recursive: true });
        await writeFile(path.join(contents, 'top', 'lib', 'libcudart.so.13'), 'runtime');
        await writeFile(path.join(contents, 'top', 'lib', 'libcudart_static.a'), 'static');
        const archive = path.join(scratch, 'cuda.tar.gz');
        const tar = process.platform === 'win32' ? path.join(process.env.SystemRoot!, 'System32', 'tar.exe') : 'tar';
        await promisify(execFile)(tar, ['-czf', archive, '-C', contents, 'top']);
        const bytes = await readFile(archive);
        FILES.set('/cuda.tar.gz', bytes);
        const libs: GpuLibraries = { vendor: 'cuda', version: '13.0.2', libDir: '', names: ['libcudart.so.13'],
            archives: [{ url: `${base}/cuda.tar.gz`, size: bytes.length, sha256: sha256(bytes),
                members: ['*/lib/*.so*'], strip: 2 }] };
        const root = await mkdtemp(path.join(scratch, 'libraries-'));
        await runDownload(planLibraryDownload(libs, root, null)!);
        expect(findDownloadedChip(libs, root)).toBeNull();
        expect(await readFile(path.join(root, 'cuda-13.0.2', 'libcudart.so.13'), 'utf8')).toBe('runtime');
        expect(await readFile(path.join(root, 'cuda-13.0.2', 'libcudart_static.a')).catch(() => 'none')).toBe('none');
        expect(planLibraryDownload(libs, root, null)).toBeUndefined();
    });
});

describe.runIf(process.platform === 'win32')('paths too long for AMD\'s libraries', () => {
    const deepFile = 'bin/hipblaslt/library/gfx1151/' + 'k'.repeat(100) + '.dat.zlib';
    const rocm: GpuLibraries = { vendor: 'rocm', version: '10.2.0', libDir: 'bin', names: [],
        archives: [{ url: 'x', files: [{ path: deepFile, start: 0, length: 1, method: 0, sha256: '' }] }] };

    it('finds a download folder too deep for them before the download', () => {
        expect(findPathTooLong(rocm, scratch)).toBeUndefined();
        const deep = path.join(scratch, 'x'.repeat(200));
        expect(findPathTooLong({ ...rocm, vendor: 'cuda' }, deep)).toBeUndefined();
        // A folder that does not exist yet has no short name, so its long name counts
        expect(findPathTooLong(rocm, deep)).toEqual({ folder: path.join(deep, 'rocm-10.2.0'),
            length: path.join(deep, 'rocm-10.2.0').length + 1 + deepFile.length, limit: MAX_AMD_PATH });
    });

    it('preserves non-ASCII characters in short names', async () => {
        const folder = path.join(scratch, '\u00e9');
        await mkdir(folder, { recursive: true });
        const short = findShortPath(folder);
        expect(short).toBeDefined();
        expect(existsSync(short!)).toBe(true);
    });

    it('gives the programs a too-deep library folder by its short name', async () => {
        const libDir = path.join(scratch, '\u00e9', 'a long folder name for the libraries '.repeat(3).trim(), 'bin');
        const kernels = path.join(libDir, 'rocblas', 'library', 'gfx1151');
        const name = 'k'.repeat(100) + '.hsaco';
        await mkdir(kernels, { recursive: true });
        await writeFile(path.join(kernels, name), '');
        const usable = getUsableLibDir(libDir);
        // The drive may keep no short names; then the folder stays as it is, and the engine says why it fails
        expect(usable === libDir || path.join(usable, 'rocblas', 'library', 'gfx1151', name).length <= MAX_AMD_PATH)
            .toBe(true);
        expect(existsSync(path.join(usable, 'rocblas', 'library', 'gfx1151', name))).toBe(true);
        expect(getUsableLibDir(scratch)).toBe(scratch);
    });
});

describe('installed SDKs', () => {
    it('finds CUDA by its library names and ROCm by its exact version', async () => {
        const sdks = await mkdtemp(path.join(scratch, 'sdks-'));
        const windows = process.platform === 'win32';
        const cudaLibs = path.join(sdks, 'cuda', ...windows ? ['bin', 'x64'] : ['lib64']);
        await mkdir(cudaLibs, { recursive: true });
        await writeFile(path.join(cudaLibs, 'cublas64_13.dll'), '');
        const cuda: GpuLibraries = { vendor: 'cuda', version: '13.0.2', libDir: '', names: ['cublas64_13.dll'],
            archives: [] };
        expect(findInstalledLibraries(cuda, { CUDA_PATH: path.join(sdks, 'cuda') })).toBe(cudaLibs);
        expect(findInstalledLibraries({ ...cuda, names: ['cublas64_14.dll'] }, { CUDA_PATH: path.join(sdks, 'cuda') }))
            .toBeUndefined();

        const sdk = path.join(sdks, 'site-packages', '_rocm_sdk_devel');
        const rocmLibs = path.join(sdk, windows ? 'bin' : 'lib');
        await mkdir(rocmLibs, { recursive: true });
        await mkdir(path.join(sdks, 'site-packages', 'rocm_sdk_core-7.13.0.dist-info'));
        await writeFile(path.join(rocmLibs, 'rocblas.dll'), '');
        expect(findRocmVersion(sdk)).toBe('7.13.0');
        const rocm: GpuLibraries = { vendor: 'rocm', version: '7.13.0', libDir: 'bin', names: ['rocblas.dll'],
            archives: [] };
        expect(findInstalledLibraries(rocm, { ROCM_PATH: sdk })).toBe(rocmLibs);
        expect(findInstalledLibraries({ ...rocm, version: '7.12.0' }, { ROCM_PATH: sdk })).toBeUndefined();

        const linuxSdk = path.join(sdks, 'opt-rocm');
        await mkdir(path.join(linuxSdk, '.info'), { recursive: true });
        await writeFile(path.join(linuxSdk, '.info', 'version'), '7.2.4-123\n');
        expect(findRocmVersion(linuxSdk)).toBe('7.2.4');
        // A wheel SDK's .info/version omits a nightly's date, so only its dist-info folder counts
        const wheelSdk = path.join(sdks, 'unnamed', '_rocm_sdk_devel');
        await mkdir(path.join(wheelSdk, '.info'), { recursive: true });
        await writeFile(path.join(wheelSdk, '.info', 'version'), '10.2.0\n');
        expect(findRocmVersion(wheelSdk)).toBeUndefined();
    });
});

/** Serves a fake package index of ROCm 7.13.0 wheels by chip family, whose core wheel holds the HIP runtime
 *  (amdhip64_7, which imports rocm_kpack; amd_comgr, which it loads by name; and a program nothing needs) and whose
 *  gfx1151 wheel holds rocBLAS and its kernels for gfx1151 and another chip. Returns the libraries that programs
 *  which import amdhip64_7.dll and rocblas.dll need for gfx1151. */
async function serveRocm(): Promise<GpuLibraries> {
    // Each wheel, and the page of its package, which links it
    const whl = (name: string, files: { name: string; data: Buffer }[]) => {
        const file = path.posix.basename(name), project = file.split('-')[0].replace(/_/g, '-');
        FILES.set(`${path.posix.dirname(name)}/${project}/`, Buffer.from(`<a href="../${file}#sha256=0">${file}</a>`));
        serveWheel(name, files);
    };
    FILES.set('/whl/', Buffer.from('<a href="gfx110X-all/">gfx110X-all</a><a href="gfx1151/">gfx1151</a>'));
    whl('/whl/gfx1151/rocm_sdk_core-7.13.0-py3-none-win_amd64.whl', [
        { name: '_rocm_sdk_core/bin/amdhip64_7.dll', data: makePe(['rocm_kpack.dll', 'KERNEL32.dll']) },
        { name: '_rocm_sdk_core/bin/amd_comgr.dll', data: makePe([]) },
        { name: '_rocm_sdk_core/bin/rocm_kpack.dll', data: makePe([]) },
        { name: '_rocm_sdk_core/bin/hipcc.exe', data: makePe([]) },
        { name: 'rocm_sdk_core/__init__.py', data: Buffer.from('') }]);
    whl('/whl/gfx1151/rocm_sdk_libraries_gfx1151-7.13.0-py3-none-win_amd64.whl', [
        { name: '_rocm_sdk_libraries_gfx1151/bin/rocblas.dll', data: makePe(['amdhip64_7.dll'], [], 'rocblas') },
        { name: '_rocm_sdk_libraries_gfx1151/bin/MIOpen.dll', data: makePe([]) },
        { name: '_rocm_sdk_libraries_gfx1151/bin/rocblas/library/Kernels_gfx1151.hsaco', data: Buffer.from('k') },
        { name: '_rocm_sdk_libraries_gfx1151/bin/rocblas/library/Kernels_gfx1100.hsaco', data: Buffer.from('k') },
        { name: '_rocm_sdk_libraries_gfx1151/bin/rocblas/library/TensileManifest.txt', data: Buffer.from('m') }]);
    return makeRocmLibraries('7.13.0', ['gfx1151'], ['amdhip64_7.dll', 'rocblas.dll', 'KERNEL32.dll'], true,
        [{ index: `${base}/whl/`, byFamily: true }]);
}

/** Serves a wheel at the path `name` that holds `files`, with a RECORD of their SHA-256. Returns its size. */
function serveWheel(name: string, files: { name: string; data: Buffer }[]): number {
    const record = files.map(f => `${f.name},sha256=${createHash('sha256').update(f.data).digest('base64url')},`
        + f.data.length).join('\n');
    const wheel = makeZip([...files.map(f => ({ ...f, deflate: true })),
        { name: `${path.posix.basename(name).split('-')[0]}.dist-info/RECORD`, data: Buffer.from(record) }]);
    FILES.set(name, wheel);
    return wheel.length;
}

/** Runs `download` in a download queue of its own and waits until it is done. */
async function runDownload(download: Parameters<DownloadQueue['add']>[0]) {
    const queue = new DownloadQueue(path.join(download.folder, '..', 'downloads.json'));
    try {
        expect(await queue.whenFinished(queue.add(download))).toBe(true);
    } finally {
        await queue.close();
    }
}

/** Makes a zip archive of `files`, each stored as it is or compressed with deflate, with zip64 records if `zip64`. */
function makeZip(files: { name: string; data: Buffer; deflate?: boolean }[], zip64 = false): Buffer {
    const locals: Buffer[] = [], centrals: Buffer[] = [];
    let offset = 0;
    for (const f of files) {
        const name = Buffer.from(f.name), stored = f.deflate ? deflateRawSync(f.data) : f.data;
        const local = Buffer.alloc(30);
        local.writeUInt32LE(0x04034b50, 0);
        local.writeUInt16LE(f.deflate ? 8 : 0, 8);
        local.writeUInt32LE(stored.length, 18);
        local.writeUInt32LE(f.data.length, 22);
        local.writeUInt16LE(name.length, 26);
        const extra = Buffer.alloc(zip64 ? 28 : 0);
        if (zip64) {
            extra.writeUInt16LE(1, 0);
            extra.writeUInt16LE(24, 2);
            extra.writeBigUInt64LE(BigInt(f.data.length), 4);
            extra.writeBigUInt64LE(BigInt(stored.length), 12);
            extra.writeBigUInt64LE(BigInt(offset), 20);
        }
        const central = Buffer.alloc(46);
        central.writeUInt32LE(0x02014b50, 0);
        central.writeUInt16LE(f.deflate ? 8 : 0, 10);
        central.writeUInt32LE(zip64 ? 0xffffffff : stored.length, 20);
        central.writeUInt32LE(zip64 ? 0xffffffff : f.data.length, 24);
        central.writeUInt16LE(name.length, 28);
        central.writeUInt16LE(extra.length, 30);
        central.writeUInt32LE(zip64 ? 0xffffffff : offset, 42);
        locals.push(local, name, stored);
        centrals.push(central, name, extra);
        offset += local.length + name.length + stored.length;
    }
    const directory = Buffer.concat(centrals);
    const end = Buffer.alloc(22);
    end.writeUInt32LE(0x06054b50, 0);
    end.writeUInt16LE(zip64 ? 0xffff : files.length, 10);
    end.writeUInt32LE(directory.length, 12);
    end.writeUInt32LE(zip64 ? 0xffffffff : offset, 16);
    if (!zip64)
        return Buffer.concat([...locals, directory, end]);
    const end64 = Buffer.alloc(56), locator = Buffer.alloc(20);
    end64.writeUInt32LE(0x06064b50, 0);
    end64.writeBigUInt64LE(BigInt(files.length), 32);
    end64.writeBigUInt64LE(BigInt(directory.length), 40);
    end64.writeBigUInt64LE(BigInt(offset), 48);
    locator.writeUInt32LE(0x07064b50, 0);
    locator.writeBigUInt64LE(BigInt(offset + directory.length), 8);
    return Buffer.concat([...locals, directory, end64, locator, end]);
}

/** Makes a small PE file (PE32+) whose import table names `imports` and whose delay-load table names `delayed`;
 *  `tag` makes its bytes differ from another's of the same imports. */
function makePe(imports: string[], delayed: string[] = [], tag = ''): Buffer {
    const pe = 0x40, optional = pe + 24, section = optional + 240, start = 0x200, rva = 0x1000;
    const bytes = Buffer.alloc(0x400);
    bytes.writeUInt32LE(pe, 0x3c);
    bytes.writeUInt32LE(0x4550, pe);
    bytes.writeUInt16LE(1, pe + 6);
    bytes.writeUInt16LE(240, pe + 20);
    bytes.writeUInt16LE(0x20b, optional);
    bytes.writeUInt32LE(0x200, section + 8);
    bytes.writeUInt32LE(rva, section + 12);
    bytes.writeUInt32LE(0x200, section + 16);
    bytes.writeUInt32LE(start, section + 20);
    let at = start, names = start + 0x100;
    // Each table: its entries (20 or 32 bytes, the name's address at 12 or 4), then an empty entry
    for (const [directory, list, size, nameAt] of [[1, imports, 20, 12], [13, delayed, 32, 4]] as const) {
        bytes.writeUInt32LE(rva + at - start, optional + 112 + 8 * directory);
        for (const name of list) {
            bytes.writeUInt32LE(rva + names - start, at + nameAt);
            names += bytes.write(`${name}\0`, names, 'latin1');
            at += size;
        }
        at += size;
    }
    bytes.write(tag, 0x3f0, 'latin1');
    return bytes;
}

/** Gets the SHA-256 of `data` in hex. */
function sha256(data: Buffer): string {
    return createHash('sha256').update(data).digest('hex');
}

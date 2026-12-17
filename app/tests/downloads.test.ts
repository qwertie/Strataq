import { execFile } from 'node:child_process';
import { createHash, randomBytes } from 'node:crypto';
import { copyFile, link, mkdir, mkdtemp, readdir, readFile, rm, stat, statfs, writeFile } from 'node:fs/promises';
import { createServer, type Server } from 'node:http';
import { type AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';

import { findRecommendedPack, getPackFit, type DownloadableModels } from '../src/base/downloads.ts';
import { APP_CONTRACT, ENGINE_MANIFEST } from '../src/base/engines.ts';
import { findModelFamily, planDownloads, readCatalog } from '../src/downloads/catalog.ts';
import { DownloadQueue, unpackArchive } from '../src/downloads/queue.ts';
import { findEnginePackage } from '../src/downloads/engine-releases.ts';
import { planTensorFile } from '../src/downloads/tensor-file.ts';
import { downloadRanges, fetchBytes, TransferError } from '../src/downloads/transfer.ts';
import { findEngineBuild } from '../src/engine/builds.ts';
import { findUnconfiguredModels } from '../src/server/unconfigured-models.ts';

vi.mock('node:fs/promises', async importOriginal => {
    const fs = await importOriginal<typeof import('node:fs/promises')>();
    return { ...fs, link: vi.fn(fs.link), copyFile: vi.fn(fs.copyFile), statfs: vi.fn(fs.statfs) };
});

/** The files the test server serves, by path. */
const FILES = new Map<string, Buffer>();
/** The ranges the test server was asked for, as "path start-end". */
const asked: string[] = [];
/** Number of answers left that the test server cuts off after half their bytes. */
let dropsLeft = 0;
/** Files whose response stays open so the tests can stop an active transfer. */
const heldFiles = new Set<string>();
let server: Server;
let base: string;
let scratch: string;

beforeAll(async () => {
    scratch = await mkdtemp(path.join(tmpdir(), 'strataq-downloads-'));
    server = createServer((req, res) => {
        // (the first page of the list of releases is the file `releases`; later ones keep their query)
        const file = FILES.get(req.url!.replace(/^\/m\/resolve\/abc\//, '').replace(/\?per_page=100&page=1$/, ''));
        const range = req.headers.range?.match(/^bytes=(\d+)-(\d*)$/);
        if (!file) {
            res.writeHead(404).end();
            return;
        }
        if (req.url === '/whole-index') {
            res.end(file);
            return;
        }
        if (!range) {
            res.end(file);
            return;
        }
        const start = Number(range[1]), end = range[2] ? Number(range[2]) : file.length - 1;
        asked.push(`${req.url} ${start}-${end}`);
        res.writeHead(206, { 'Content-Range': `bytes ${start}-${end}/${file.length}`,
            'Content-Length': end - start + 1 });
        const bytes = file.subarray(start, end + 1);
        if (heldFiles.has(req.url!)) {
            res.write(bytes.subarray(0, bytes.length >> 1));
            return;
        }
        if (dropsLeft-- > 0) {
            res.write(bytes.subarray(0, bytes.length >> 1), () => res.destroy());
            return;
        }
        res.end(bytes);
    });
    await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
    base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
    process.env.HF_ENDPOINT = base;
});

afterAll(async () => {
    delete process.env.HF_ENDPOINT;
    server.close();
    await rm(scratch, { recursive: true, force: true });
});

beforeEach(() => {
    vi.mocked(link).mockReset();
    vi.mocked(copyFile).mockReset();
    vi.mocked(statfs).mockReset();
    asked.length = 0;
    dropsLeft = 0;
    heldFiles.clear();
});

describe('downloadRanges', () => {
    const data = Buffer.from(Array.from({ length: 100_000 }, (_, i) => i * 7 % 256));
    const sha256 = createHash('sha256').update(data).digest('hex');
    const events = { onProgress() {}, onWaiting() {} };

    it('accepts a whole metadata response but refuses it for a bounded range', async () => {
        FILES.set('/whole-index', Buffer.from('{}'));
        expect(await fetchBytes(`${base}/whole-index`)).toEqual(Buffer.from('{}'));
        await expect(fetchBytes(`${base}/whole-index`, 0, 1)).rejects.toThrow(TransferError);
    });

    it('continues after a dropped connection and checks the result', async () => {
        FILES.set('a.bin', data);
        dropsLeft = 1;
        const file = path.join(scratch, 'a.bin');
        await downloadRanges(file, [{ url: `${base}/m/resolve/abc/a.bin`, start: 0, length: data.length }], events,
            new AbortController().signal, { sha256 });
        expect(await readFile(file)).toEqual(data);
        expect(asked[1]).toMatch(/ [1-9]\d*-99999$/);
    });

    it('continues a part file that an earlier start left', async () => {
        FILES.set('b.bin', data);
        const file = path.join(scratch, 'b.bin');
        await writeFile(`${file}.part`, data.subarray(0, 40_000));
        await downloadRanges(file, [{ url: `${base}/m/resolve/abc/b.bin`, start: 0, length: data.length }], events,
            new AbortController().signal, { sha256 });
        expect(asked).toEqual(['/m/resolve/abc/b.bin 40000-99999']);
        expect(await readFile(file)).toEqual(data);
    });

    it('deletes a damaged download, and fails at once for a missing file', async () => {
        FILES.set('c.bin', data);
        const file = path.join(scratch, 'c.bin');
        const ranges = [{ url: `${base}/m/resolve/abc/c.bin`, start: 0, length: data.length }];
        await expect(downloadRanges(file, ranges, events, new AbortController().signal, { sha256: '00' }))
            .rejects.toThrow(TransferError);
        await expect(readFile(`${file}.part`)).rejects.toThrow();
        await expect(downloadRanges(file, [{ ...ranges[0], url: `${base}/m/resolve/abc/none` }], events,
            new AbortController().signal)).rejects.toThrow(TransferError);
    });
});

describe('DownloadQueue', () => {
    it('stops at shutdown and resumes the saved queue on restart', async () => {
        const folder = await mkdtemp(path.join(scratch, 'queue-'));
        const state = path.join(folder, 'downloads.json');
        const data = Buffer.alloc(1000, 42);
        FILES.set('/held.bin', data);
        FILES.set('/next.bin', data);
        heldFiles.add('/held.bin');
        const queue = new DownloadQueue(state);
        const job = (name: string) => ({ title: name, folder,
            items: [{ file: path.join(folder, name), link: { url: `${base}/${name}`, size: data.length } }] });
        try {
            queue.add(job('held.bin'));
            queue.add(job('next.bin'));
            await expect.poll(() => asked.some(a => a.startsWith('/held.bin '))).toBe(true);
        } finally {
            await queue.close();
        }
        expect(asked.some(a => a.startsWith('/next.bin '))).toBe(false);
        expect(JSON.parse(await readFile(state, 'utf8'))).toMatchObject([
            { status: 'downloading' }, { status: 'queued' }]);
        heldFiles.clear();
        const restarted = new DownloadQueue(state);
        try {
            await expect.poll(() => restarted.getStates().every(d => d.status === 'done')).toBe(true);
            expect(await readFile(path.join(folder, 'held.bin'))).toEqual(data);
            expect(await readFile(path.join(folder, 'next.bin'))).toEqual(data);
        } finally {
            await restarted.close();
        }
    });

    it.each(['link', 'copy', 'failed copy', 'no space'] as const)(
        'reuses an earlier download with a stale partial file: %s', async mode => {
            const folder = await mkdtemp(path.join(scratch, 'copy-'));
            FILES.set('/shared.bin', Buffer.alloc(1000, 7));
            const webFile = { url: `${base}/shared.bin`, size: 1000, sha256: createHash('sha256')
                .update(Buffer.alloc(1000, 7)).digest('hex') };
            const queue = new DownloadQueue(path.join(folder, 'downloads.json'));
            const target = path.join(folder, 'b.bin');
            try {
                queue.add({ title: 'a.bin', folder, items: [{ file: path.join(folder, 'a.bin'), link: webFile }] });
                await expect.poll(() => queue.getStates()[0].status).toBe('done');
                await writeFile(`${target}.part`, Buffer.alloc(500));
                if (mode !== 'link')
                    vi.mocked(link).mockRejectedValue(new Error('Cross-device link'));
                if (mode === 'failed copy') {
                    vi.mocked(copyFile).mockImplementationOnce(async (_source, destination) => {
                        await writeFile(destination, Buffer.alloc(1000));
                        throw new Error('Copy interrupted');
                    });
                }
                if (mode === 'link' || mode === 'no space') {
                    const disk = await statfs(folder);
                    vi.mocked(statfs).mockResolvedValue({ ...disk, bavail: 0 });
                }
                queue.add({ title: 'b.bin', folder, items: [{ file: target, link: webFile }] });
                if (mode === 'no space' || mode === 'failed copy') {
                    await expect.poll(() => queue.getStates()[1].status).toBe('failed');
                    await expect(readFile(target)).rejects.toThrow();
                    if (mode === 'no space') {
                        expect(copyFile).not.toHaveBeenCalled();
                        expect(queue.getStates()[1].message).toContain('free on the drive');
                        return;
                    }
                    expect(queue.getStates()[1].message).toBe('Copy interrupted');
                    queue.resume(queue.getStates()[1].id);
                }
                await expect.poll(() => queue.getStates().every(d => d.status === 'done')).toBe(true);
            } finally {
                await queue.close();
            }
            expect(asked.filter(a => a.startsWith('/shared.bin '))).toHaveLength(1);
            expect(await readFile(target)).toEqual(Buffer.alloc(1000, 7));
            await expect(readFile(`${target}.part`)).rejects.toThrow();
            if (mode === 'link') {
                expect(copyFile).not.toHaveBeenCalled();
                expect((await stat(target)).ino).toBe((await stat(path.join(folder, 'a.bin'))).ino);
            }
        });

    it('links a file to an earlier one with the same tensors and size, though their checksums differ', async () => {
        const folder = await mkdtemp(path.join(scratch, 'twin-'));
        const [a, b, c] = ['a', 'b', 'c'].map(name => {
            const size = name === 'c' ? 900 : 1000;
            const data = Buffer.alloc(size, name);
            FILES.set(`/${name}.bin`, data);
            return { file: path.join(folder, `${name}.bin`),
                link: { url: `${base}/${name}.bin`, size, sameTensors: 'table',
                    sha256: createHash('sha256').update(data).digest('hex') } };
        });
        const queue = new DownloadQueue(path.join(folder, 'downloads.json'));
        try {
            queue.add({ title: 'a', folder, items: [a] });
            await expect.poll(() => queue.getStates()[0].status).toBe('done');
            queue.add({ title: 'b and c', folder, items: [b, c] });
            await expect.poll(() => queue.getStates()[1].status).toBe('done');
        } finally {
            await queue.close();
        }
        expect((await stat(b.file)).ino).toBe((await stat(a.file)).ino);
        expect(asked.some(r => r.startsWith('/b.bin '))).toBe(false);
        // (another size: not the same tensors)
        expect(await readFile(c.file)).toEqual(Buffer.alloc(900, 'c'));
    });

    it('closes an active partial file before removing it and starts the next job', async () => {
        const folder = await mkdtemp(path.join(scratch, 'remove-'));
        FILES.set('/remove.bin', Buffer.alloc(1000));
        FILES.set('/after.bin', Buffer.alloc(1000));
        heldFiles.add('/remove.bin');
        const queue = new DownloadQueue(path.join(folder, 'downloads.json'));
        try {
            for (const name of ['remove.bin', 'after.bin']) {
                queue.add({ title: name, folder, items: [{ file: path.join(folder, name),
                    link: { url: `${base}/${name}`, size: 1000 } }] });
            }
            await expect.poll(() => queue.getStates()[0].doneBytes).toBeGreaterThan(0);
            await queue.remove(queue.getStates()[0].id);
            await expect(readFile(path.join(folder, 'remove.bin.part'))).rejects.toThrow();
            await expect.poll(() => queue.getStates()[0].status, { timeout: 3000 }).toBe('done');
        } finally {
            await queue.close();
        }
    });

    it('keeps a paused download\'s progress', async () => {
        const folder = await mkdtemp(path.join(scratch, 'pause-'));
        FILES.set('/pause.bin', Buffer.alloc(1000));
        heldFiles.add('/pause.bin');
        const queue = new DownloadQueue(path.join(folder, 'downloads.json'));
        try {
            queue.add({ title: 'pause.bin', folder, items: [{ file: path.join(folder, 'pause.bin'),
                link: { url: `${base}/pause.bin`, size: 1000 } }] });
            await expect.poll(() => queue.getStates()[0].doneBytes).toBeGreaterThan(0);
            queue.pause(queue.getStates()[0].id);
            await queue.close();
            expect(queue.getStates()[0]).toMatchObject({ status: 'paused', doneBytes: 500 });
        } finally {
            await queue.close();
        }
    });
});

describe('planTensorFile', () => {
    it('takes the tensors with a prefix from a release\'s files into one safetensors file', async () => {
        FILES.set('model.safetensors.index.json', Buffer.from(JSON.stringify({ weight_map: {
            'mtp.b': 'part-2.safetensors', 'mtp.a': 'part-1.safetensors', 'layers.0': 'part-1.safetensors' } })));
        FILES.set('part-1.safetensors', makeSafetensors({ 'layers.0': [1, 2, 3, 4], 'mtp.a': [5, 6] }));
        FILES.set('part-2.safetensors', makeSafetensors({ 'mtp.b': [7, 8, 9] }));
        const tensors = { repo: 'm', revision: 'abc', prefix: 'mtp.', file: 'drafter.safetensors', size: 5 };
        const { head, ranges } = await planTensorFile(tensors);
        const file = path.join(scratch, tensors.file);
        await downloadRanges(file, ranges, { onProgress() {}, onWaiting() {} }, new AbortController().signal,
            { head });
        expect(await readFile(file)).toEqual(makeSafetensors({ 'mtp.a': [5, 6], 'mtp.b': [7, 8, 9] }));
        await expect(planTensorFile({ ...tensors, size: 6 })).rejects.toThrow(TransferError);
        const folder = await mkdtemp(path.join(scratch, 'tensor-retry-'));
        const queue = new DownloadQueue(path.join(folder, 'downloads.json'));
        dropsLeft = 1;
        try {
            queue.add({ title: 'drafter', folder, items: [{ file: path.join(folder, tensors.file), tensors }] });
            await expect.poll(() => queue.getStates()[0].status, { timeout: 3000 }).toBe('done');
            expect(await readFile(path.join(folder, tensors.file))).toEqual(await readFile(file));
        } finally {
            await queue.close();
        }
    });

    /** Makes a safetensors file of U8 tensors, padded as tensor-file.ts pads them. */
    function makeSafetensors(tensors: Record<string, number[]>): Buffer {
        let offset = 0;
        const header = Object.fromEntries(Object.entries(tensors).map(([name, values]) =>
            [name, { dtype: 'U8', shape: [values.length], data_offsets: [offset, offset += values.length] }]));
        const json = Buffer.from(JSON.stringify(header));
        const padded = Buffer.concat([json, Buffer.alloc((8 - json.length % 8) % 8, ' ')]);
        const size = Buffer.alloc(8);
        size.writeBigUInt64LE(BigInt(padded.length));
        return Buffer.concat([size, padded, Buffer.from(Object.values(tensors).flat())]);
    }
});

describe('engine packages', () => {
    it('finds the newest release\'s package for this system and card that fits the app, unpacks it and runs its '
        + 'programs', async () => {
        const system = process.platform === 'win32' ? 'windows' : 'linux';
        const exe = `strata-qwen4${process.platform === 'win32' ? '.exe' : ''}`;
        const contents = path.join(scratch, 'package');
        const manifest = { release: 'v2', backend: 'hip', appContract: APP_CONTRACT } as const;
        await mkdir(contents);
        await writeFile(path.join(contents, exe), 'program');
        await writeFile(path.join(contents, ENGINE_MANIFEST), JSON.stringify(manifest));
        const archive = await makeArchive(contents);
        FILES.set('package.tar.gz', await readFile(archive));
        FILES.set('manifest.json', Buffer.from(JSON.stringify(manifest)));
        FILES.set('older-manifest.json', Buffer.from(JSON.stringify({ release: 'v2.8', backend: 'hip' })));
        FILES.set('newer-manifest.json', Buffer.from(JSON.stringify({ ...manifest, appContract: APP_CONTRACT + 1 })));
        const asset = (name: string, file = 'package.tar.gz') => ({ name, size: 1,
            browser_download_url: `${base}/m/resolve/abc/${file}`, digest: `sha256:${'0'.repeat(64)}` });
        const fitting = { tag_name: 'v2', draft: false, prerelease: false,
            assets: [asset(`strataq-engines-v2-${system}-cuda.zip`), asset(`strataq-engines-v2-${system}-hip.tar.gz`),
                asset(`strataq-engines-v2-${system}-hip.json`, 'manifest.json')] };
        // Packages that do not fit: of another contract, of none, without the copy of the manifest, and whose copy
        // is gone (404)
        const unfit = [['v2.9', 'newer-manifest.json'], ['v2.8', 'older-manifest.json'], ['v2.7'],
            ['v2.6', 'deleted-manifest.json']]
            .map(([tag, manifestFile]) => ({ tag_name: tag, draft: false, prerelease: false,
                assets: [asset(`strataq-engines-${tag}-${system}-hip.zip`),
                    ...manifestFile ? [asset(`strataq-engines-${tag}-${system}-hip.json`, manifestFile)] : []] }));
        FILES.set('releases', Buffer.from(JSON.stringify([
            { tag_name: 'v3', draft: true, prerelease: false,
                assets: [asset(`strataq-engines-v3-${system}-hip.zip`)] },
            ...unfit,
            // A release of Strata's, whose packages are named otherwise
            { tag_name: 'v2.5', draft: false, prerelease: false,
                assets: [asset('strata-engine-0.1.59.1-windows-x86_64-hip-rdna3.tar.gz'),
                    asset('strata-engine-0.1.59.1-linux-x86_64-cuda-cuda13.tar.gz')] },
            fitting,
        ])));
        process.env.STRATAQ_RELEASES_URL = `${base}/m/resolve/abc/releases`;
        try {
            expect(await findEnginePackage('hip')).toEqual({ release: 'v2',
                name: `strataq-engines-v2-${system}-hip.tar.gz`, url: `${base}/m/resolve/abc/package.tar.gz`, size: 1,
                sha256: '0'.repeat(64), manifest });
            // The fitting release on the second page of the list, after a full first page
            const other = (n: number) => ({ tag_name: `v1.${n}`, draft: false, prerelease: false, assets: [] });
            FILES.set('releases', Buffer.from(JSON.stringify([...unfit,
                ...Array.from({ length: 100 - unfit.length }, (_, n) => other(n))])));
            FILES.set('releases?per_page=100&page=2', Buffer.from(JSON.stringify([fitting])));
            expect(await findEnginePackage('hip')).toMatchObject({ release: 'v2', manifest });
            FILES.set('releases', Buffer.from(JSON.stringify(unfit)));
            expect(await findEnginePackage('hip')).toBe('unfit');
        } finally {
            delete process.env.STRATAQ_RELEASES_URL;
        }
        const engines = path.join(scratch, 'engines');
        await mkdir(path.join(engines, 'v2'), { recursive: true });
        await unpackArchive(archive, path.join(engines, 'v2'));
        expect(findEngineBuild('strata-qwen4', { downloads: engines,
            gpuLibraries: path.join(scratch, 'gpu-libraries') }))
            .toMatchObject({ exe: path.join(engines, 'v2', exe), backend: 'hip', libDirs: [] });
    });
});

describe('unpackArchive', () => {
    it('moves files into the folder only once all are unpacked, after removing what an interruption left', async () => {
        const contents = path.join(scratch, 'unpack-contents'), folder = path.join(scratch, 'unpacked');
        const big = randomBytes(2 ** 21);
        await mkdir(path.join(contents, 'sub'), { recursive: true });
        await writeFile(path.join(contents, 'a.dll'), 'a');
        await writeFile(path.join(contents, 'sub', 'big.dll'), big);
        const archive = await makeArchive(contents);
        const cut = `${archive}.cut.tar.gz`;
        await writeFile(cut, (await readFile(archive)).subarray(0, 2 ** 20));
        await mkdir(folder);
        await writeFile(path.join(folder, 'kept.dll'), 'kept');
        await expect(unpackArchive(cut, folder)).rejects.toThrow();
        expect(await readdir(folder)).toEqual(['kept.dll']);
        await writeFile(path.join(folder, 'a.dll'), 'old');
        await mkdir(path.join(folder, 'sub'));
        await writeFile(path.join(folder, 'sub', 'big.dll'), 'old');
        await writeFile(path.join(scratch, '.unpacked.unpacking', 'stale.dll'), 'stale');
        await unpackArchive(archive, folder);
        expect((await readdir(folder)).sort()).toEqual(['a.dll', 'kept.dll', 'sub']);
        expect(await readFile(path.join(folder, 'a.dll'), 'utf8')).toBe('a');
        expect(await readFile(path.join(folder, 'sub', 'big.dll'))).toEqual(big);
        expect(await readdir(scratch)).not.toContain('.unpacked.unpacking');
    }, 30_000);   // two runs of the system's tar, which took over 5 s on a busy Windows PC
});

describe('planDownloads', () => {
    const file = (name: string, shared?: boolean) =>
        ({ repo: 'r', revision: 'abc', path: `sub/${name}`, size: 1, sha256: '00', ...shared && { shared } });
    const catalog: DownloadableModels = { families: [{ id: 'Q', title: 'Q', arch: 'qwen4exp', about: '',
        packs: [{ id: 'P', maker: 'M', memoryGB: 1,
            files: [file('Q-P-00002-of-00002.gguf'), file('Q-P-00001-of-00002.gguf'), file('engram.gguf', true)] }],
        addons: [{ kind: 'pictures', title: 'Picture reader', about: '', files: [file('mmproj-Q.gguf')] }] }] };

    it('puts a pack in its family\'s folder and the shared files and add-ons beside it', () => {
        const models = path.resolve('models');
        const [pack, pictures] = planDownloads(catalog, { family: 'Q', pack: 'P', addons: ['pictures'] }, models);
        const shared = path.join(models, 'Q', 'Q-shared');
        expect(pack.items.map(i => i.file)).toEqual([path.join(models, 'Q', 'P', 'Q-P-00002-of-00002.gguf'),
            path.join(models, 'Q', 'P', 'Q-P-00001-of-00002.gguf'), path.join(shared, 'engram.gguf')]);
        expect(pack.modelFile).toBe(path.join(models, 'Q', 'P', 'Q-P-00001-of-00002.gguf'));
        expect(pictures.items.map(i => i.file)).toEqual([path.join(shared, 'mmproj-Q.gguf')]);
        const [later] = planDownloads(catalog, { family: 'Q', addons: ['pictures'], modelFile: pack.modelFile },
            path.resolve('different-models-folder'));
        expect(later.items.map(i => i.file)).toEqual(pictures.items.map(i => i.file));
    });

    it('puts the add-ons of a model on the computer in its folder', () => {
        const model = path.resolve('mine', 'Q.gguf');
        const [pictures] = planDownloads(catalog, { family: 'Q', addons: ['pictures'], modelFile: model }, 'x');
        expect(pictures.items.map(i => i.file)).toEqual([path.resolve('mine', 'mmproj-Q.gguf')]);
        expect(() => planDownloads(catalog, { family: 'Q', addons: ['drafter'] }, 'x')).toThrow(RangeError);
    });
});

describe('findModelFamily', () => {
    /** Finds the id of the catalog's family of the model file `file`, of `arch`, named `name` in its header. */
    async function findFamilyId(file: string, arch: string, name?: string) {
        const catalog = await readCatalog(path.resolve(import.meta.dirname, '../../data/downloadable-models.json'));
        return findModelFamily(catalog, path.resolve('models', file), arch, name)?.id;
    }

    it('tells families with a shared architecture apart by the catalog file or else by the model\'s name',
        async () => {
            expect(await findFamilyId('Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf', 'qwen4exp')).toBe('Qwen4-35B-A3B');
            expect(await findFamilyId('Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf', 'qwen4exp'))
                .toBe('Qwen3.8-Flash-Next');
            // A renamed file: the name in its header
            expect(await findFamilyId('mine.gguf', 'qwen4exp', 'Qwen4-35B-A3B')).toBe('Qwen4-35B-A3B');
            expect(await findFamilyId('mine.gguf', 'qwen4exp', 'Qwen3.8-Flash-Next GSQ-RCO'))
                .toBe('Qwen3.8-Flash-Next');
            // A file of a pack the catalog lacks: its own name
            expect(await findFamilyId('Qwen4-35B-A3B-Q8_0.gguf', 'qwen4exp')).toBe('Qwen4-35B-A3B');
            expect(await findFamilyId('mine.gguf', 'qwen4exp', 'Other')).toBeUndefined();
            // The header's name over the file's
            expect(await findFamilyId('Qwen3.8-Flash-Next-custom.gguf', 'qwen4exp', 'Qwen4-35B-A3B'))
                .toBe('Qwen4-35B-A3B');
            // DeepSeek's 1017 and 1214 models share an architecture; the longer id identifies 1214
            expect(await findFamilyId('DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf', 'deepseek41'))
                .toBe('DeepSeek-V4.1-Flash-1214');
            expect(await findFamilyId('DeepSeek-V4.1-Flash-1214-custom.gguf', 'deepseek41'))
                .toBe('DeepSeek-V4.1-Flash-1214');
            expect(await findFamilyId('mine.gguf', 'deepseek41', 'DeepSeek V4.1 Flash 1214'))
                .toBe('DeepSeek-V4.1-Flash-1214');
            expect(await findFamilyId('DeepSeek-V4.1-Flash-1017-custom.gguf', 'deepseek41'))
                .toBe('DeepSeek-V4.1-Flash');
            expect(await findFamilyId('mine.gguf', 'deepseek41')).toBeUndefined();
            // Another checkpoint, or none named, gets no family, so that no other checkpoint's add-on is offered
            expect(await findFamilyId('DeepSeek-V4.1-Flash-0215-UD-IQ1_M-00001-of-00005.gguf', 'deepseek41'))
                .toBeUndefined();
            expect(await findFamilyId('mine.gguf', 'deepseek41', 'DeepSeek V4.1 Flash')).toBeUndefined();
            // The one family of an architecture, whatever the model's name
            expect(await findFamilyId('mine.gguf', 'qwen35moe')).toBe('Qwen3.6-35B-A3B');
            expect(await findFamilyId('mine.gguf', 'llama')).toBeUndefined();
        });

    it('prefers the longest family id that a name holds, wherever the catalog lists it', async () => {
        const catalog = await readCatalog(path.resolve(import.meta.dirname, '../../data/downloadable-models.json'));
        const qwen4 = catalog.families.find(f => f.id === 'Qwen4-35B-A3B')!;
        catalog.families.unshift({ ...qwen4, id: 'Qwen4', packs: [] });
        expect(findModelFamily(catalog, 'mine.gguf', 'qwen4exp', 'Qwen4-35B-A3B')?.id).toBe('Qwen4-35B-A3B');
        expect(findModelFamily(catalog, 'mine.gguf', 'qwen4exp', 'Qwen4-7B')?.id).toBe('Qwen4');
    });
});

describe('findRecommendedPack', () => {
    /** Finds the recommended pack of the catalog's family `family` for a computer with `memoryGB` of memory. */
    async function recommend(family: string, memoryGB: number) {
        const catalog = await readCatalog(path.resolve(import.meta.dirname, '../../data/downloadable-models.json'));
        return findRecommendedPack(catalog.families.find(f => f.id === family)!, memoryGB)?.id;
    }

    it("picks the preferred maker's best pack that fits with room to spare, and no pack for coding or untested",
        async () => {
            // A Strix Halo PC with 128 GiB: 68.3 GB of RAM for Windows and 68.7 GB set aside for its graphics
            expect(await recommend('Qwen3.8-Flash-Next', 68.3 + 68.7)).toBe('IQ3_S');
            // 64 GB of RAM and a 24 GB card
            expect(await recommend('Qwen3.8-Flash-Next', 64 + 24)).toBe('IQ3_S');
            expect(await recommend('Qwen3.8-Flash-Next', 56)).toBe('IQ2_XS');
            // ISTA-DASLab's smallest general pack does not fit: Gyro's smaller one does, but not the coding pack
            expect(await recommend('Qwen3.8-Flash-Next', 48)).toBe('Gyro-S');
            expect(await recommend('Qwen3.8-Flash-Next', 32)).toBeUndefined();
            expect(await recommend('Qwen3.6-35B-A3B', 64)).toBe('Q8_0');
            // Only Qwen4's tested pack, though larger ones fit
            expect(await recommend('Qwen4-35B-A3B', 137)).toBe('UD-Q4_K_S');
            expect(await recommend('DeepSeek-V4.1-Flash', 137)).toBeUndefined();
            expect(await recommend('DeepSeek-V4.1-Flash', 256)).toBe('IST-DAS-2.25bpw');
        });

    it('tells whether a pack fits with room to spare, with little room or not at all', () => {
        const pack = (memoryGB: number) => ({ id: 'P', maker: 'M', memoryGB, files: [] });
        expect([100, 129, 137, 138].map(gb => getPackFit(pack(gb), 137)))
            .toEqual(['fits', 'tight', 'tight', 'too-big']);
    });
});

describe('findUnconfiguredModels', () => {
    it('lists the complete models of the models folder and of finished downloads that no configuration names',
        async () => {
            const root = path.join(scratch, 'unconfigured'), models = path.join(root, 'models');
            const files = ['Q/P/Q-P-00001-of-00002.gguf', 'Q/P/Q-P-00002-of-00002.gguf', 'Q/R/Q-R-00001-of-00002.gguf',
                'Q/Q-shared/mmproj-Q.gguf', 'Q/P/strataq-packs/Q-P/inner.gguf', 'Q/S/S.gguf', 'deep/a/b/c/far.gguf']
                .map(f => path.join(models, f));
            const elsewhere = path.join(root, 'elsewhere', 'D.gguf');
            for (const file of [...files, elsewhere]) {
                await mkdir(path.dirname(file), { recursive: true });
                await writeFile(file, '');
            }
            const download = (modelFile: string, status: 'done' | 'paused' = 'done') => ({ id: modelFile,
                title: 'x', folder: path.dirname(modelFile), status, totalBytes: 0, doneBytes: 0, modelFile });
            const entries = [{ name: 's', file: path.join(root, 'user-data', 's.json'),
                config: { model: '../models/Q/S/S.gguf' } }];
            expect(await findUnconfiguredModels(models, [download(elsewhere), download(path.join(root, 'gone.gguf')),
                download(path.join(root, 'elsewhere', 'paused.gguf'), 'paused')], entries))
                .toEqual([files[0], elsewhere]);
        });
});

/** Packs the files in folder `contents` into a .tar.gz archive beside it, with the system's tar; returns its path. */
async function makeArchive(contents: string): Promise<string> {
    const archive = `${contents}.tar.gz`;
    // (Windows' own tar: Git's, which may come first on the PATH, takes "C:" for another computer's name)
    const tar = process.platform === 'win32' ? path.join(process.env.SystemRoot!, 'System32', 'tar.exe') : 'tar';
    await promisify(execFile)(tar, ['-czf', archive, '-C', contents, '.']);
    return archive;
}

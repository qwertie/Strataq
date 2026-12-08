import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer, type Server } from 'node:http';
import { type AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';

import { type DownloadableModels } from '../src/base/downloads.ts';
import { ENGINE_MANIFEST } from '../src/base/engines.ts';
import { planDownloads } from '../src/downloads/catalog.ts';
import { findEnginePackage, unpackEnginePackage } from '../src/downloads/engine-releases.ts';
import { planTensorFile } from '../src/downloads/tensor-file.ts';
import { downloadRanges, TransferError } from '../src/downloads/transfer.ts';
import { findEngineBuild } from '../src/engine/builds.ts';

/** The files the test server serves, by path. */
const FILES = new Map<string, Buffer>();
/** The ranges the test server was asked for, as "path start-end". */
const asked: string[] = [];
/** Number of answers left that the test server cuts off after half their bytes. */
let dropsLeft = 0;
let server: Server;
let base: string;
let scratch: string;

beforeAll(async () => {
    scratch = await mkdtemp(path.join(tmpdir(), 'strataq-downloads-'));
    server = createServer((req, res) => {
        const file = FILES.get(req.url!.replace(/^\/m\/resolve\/abc\//, ''));
        const range = req.headers.range?.match(/^bytes=(\d+)-(\d*)$/);
        if (!file) {
            res.writeHead(404).end();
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
    asked.length = 0;
    dropsLeft = 0;
});

describe('downloadRanges', () => {
    const data = Buffer.from(Array.from({ length: 100_000 }, (_, i) => i * 7 % 256));
    const sha256 = createHash('sha256').update(data).digest('hex');
    const events = { onProgress() {}, onWaiting() {} };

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
    it('finds the newest release\'s package for this system and card, unpacks it and runs its programs', async () => {
        const system = process.platform === 'win32' ? 'windows' : 'linux';
        const exe = `strata-qwen4${process.platform === 'win32' ? '.exe' : ''}`;
        const contents = path.join(scratch, 'package');
        await mkdir(contents);
        await writeFile(path.join(contents, exe), 'program');
        await writeFile(path.join(contents, ENGINE_MANIFEST), JSON.stringify({ release: 'v2', backend: 'hip' }));
        const archive = path.join(scratch, 'package.tar.gz');
        // (Windows' own tar: Git's, which may come first on the PATH, takes "C:" for another computer's name)
        const tar = process.platform === 'win32' ? path.join(process.env.SystemRoot!, 'System32', 'tar.exe') : 'tar';
        await promisify(execFile)(tar, ['-czf', archive, '-C', contents, '.']);
        FILES.set('package.tar.gz', await readFile(archive));
        const asset = (name: string) => ({ name, browser_download_url: `${base}/m/resolve/abc/package.tar.gz`,
            size: 1, digest: `sha256:${'0'.repeat(64)}` });
        FILES.set('releases', Buffer.from(JSON.stringify([
            { tag_name: 'v3', draft: true, prerelease: false,
                assets: [asset(`strataq-engines-v3-${system}-hip.zip`)] },
            { tag_name: 'v2', draft: false, prerelease: false,
                assets: [asset(`strataq-engines-v2-${system}-cuda.zip`),
                    asset(`strataq-engines-v2-${system}-hip.tar.gz`)] },
        ])));
        process.env.STRATAQ_RELEASES_URL = `${base}/m/resolve/abc/releases`;
        try {
            expect(await findEnginePackage('hip')).toEqual({ release: 'v2',
                name: `strataq-engines-v2-${system}-hip.tar.gz`, url: `${base}/m/resolve/abc/package.tar.gz`, size: 1,
                sha256: '0'.repeat(64) });
        } finally {
            delete process.env.STRATAQ_RELEASES_URL;
        }
        const engines = path.join(scratch, 'engines');
        await mkdir(path.join(engines, 'v2'), { recursive: true });
        await unpackEnginePackage(archive, path.join(engines, 'v2'));
        expect(findEngineBuild('strata-qwen4', { downloads: engines }))
            .toMatchObject({ exe: path.join(engines, 'v2', exe), backend: 'hip', libDirs: [] });
    });
});

describe('planDownloads', () => {
    const file = (name: string, shared?: boolean) =>
        ({ repo: 'r', revision: 'abc', path: `sub/${name}`, size: 1, sha256: '00', ...shared && { shared } });
    const catalog: DownloadableModels = { families: [{ id: 'Q', title: 'Q', arch: 'qwen4exp', about: '',
        packs: [{ id: 'P', maker: 'M', files: [file('Q-P-00002-of-00002.gguf'), file('Q-P-00001-of-00002.gguf'),
            file('engram.gguf', true)] }],
        addons: [{ kind: 'pictures', title: 'Picture reader', about: '', files: [file('mmproj-Q.gguf')] }] }] };

    it('puts a pack in its family\'s folder and the shared files and add-ons beside it', () => {
        const models = path.resolve('models');
        const [pack, pictures] = planDownloads(catalog, { family: 'Q', pack: 'P', addons: ['pictures'] }, models);
        const shared = path.join(models, 'Q', 'Q-shared');
        expect(pack.items.map(i => i.file)).toEqual([path.join(models, 'Q', 'P', 'Q-P-00002-of-00002.gguf'),
            path.join(models, 'Q', 'P', 'Q-P-00001-of-00002.gguf'), path.join(shared, 'engram.gguf')]);
        expect(pack.modelFile).toBe(path.join(models, 'Q', 'P', 'Q-P-00001-of-00002.gguf'));
        expect(pictures.items.map(i => i.file)).toEqual([path.join(shared, 'mmproj-Q.gguf')]);
    });

    it('puts the add-ons of a model on the computer in its folder', () => {
        const model = path.resolve('mine', 'Q.gguf');
        const [pictures] = planDownloads(catalog, { family: 'Q', addons: ['pictures'], modelFile: model }, 'x');
        expect(pictures.items.map(i => i.file)).toEqual([path.resolve('mine', 'mmproj-Q.gguf')]);
        expect(() => planDownloads(catalog, { family: 'Q', addons: ['drafter'] }, 'x')).toThrow(RangeError);
    });
});

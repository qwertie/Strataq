import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { checkSparseFiles, makeHollowGguf, makeSparseFile } from '../scripts/hollow/files.ts';
import { readGguf, writeGguf } from '../src/packs/gguf.ts';

let folder: string;
beforeEach(async () => {
    folder = await mkdtemp(path.join(tmpdir(), 'hollow-'));
});
afterEach(() => rm(folder, { recursive: true, force: true }));

describe('sparse files', () => {
    it('start with the head, hold zeros after it and take little disk space', async () => {
        const file = path.join(folder, 'a.bin'), size = 256 << 20;
        await makeSparseFile(file, size, Buffer.from('head'));
        const stats = await stat(file);
        expect(stats.size).toBe(size);
        expect(stats.blocks * 512).toBeLessThan(2 << 20);
        const bytes = await readFile(file);
        expect(bytes.subarray(0, 4).toString()).toBe('head');
        expect(bytes.subarray(4).some(b => b !== 0)).toBe(false);
    });

    it('do not replace a file that is there already, however small', async () => {
        const file = path.join(folder, 'real.bin');
        await writeFile(file, Buffer.alloc(64 << 10, 1));
        await expect(makeSparseFile(file, 8 << 20, Buffer.alloc(0))).rejects.toThrow(/there already/);
        expect(await readFile(file)).toEqual(Buffer.alloc(64 << 10, 1));
    });

    it('can be made in the test folder', async () => {
        await checkSparseFiles(folder);
    });
});

describe('a hollow GGUF file', () => {
    it('has the real file\'s size and header, read through the range reader, and zeros for its data', async () => {
        const real = path.join(folder, 'real.gguf'), hollow = path.join(folder, 'hollow.gguf');
        const tensor = (name: string, rows: number) => ({ name, typeName: 'F32', shape: [256, rows],
            getData: async () => Buffer.alloc(256 * rows * 4, 7) });
        await writeGguf(real, { 'general.architecture': 'test', 'general.name': 'x'.repeat(5000) },
            [tensor('a', 4), tensor('b', 2000)]);
        const bytes = await readFile(real), lengths: number[] = [];
        const dataStart = await makeHollowGguf(hollow, bytes.length, async length => {
            lengths.push(length);
            return bytes.subarray(0, length);
        });

        const [want, got] = await Promise.all([readGguf(real), readGguf(hollow)]);
        expect(dataStart).toBe(want.dataStart);
        expect(got.size).toBe(want.size);
        expect(got.metadata).toStrictEqual(want.metadata);
        expect(got.tensors).toStrictEqual(want.tensors);
        const copy = await readFile(hollow);
        expect(copy.subarray(0, dataStart).equals(bytes.subarray(0, dataStart))).toBe(true);
        expect(copy.subarray(dataStart).some(b => b !== 0)).toBe(false);
        expect(lengths).toStrictEqual([1 << 20]);   // (the first read held the whole header)
    });
});

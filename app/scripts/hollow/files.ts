/**
 *  Making "hollow" copies of GGUF files (../hollow-download.ts): each has the real file's size and header (its
 *  metadata and tensor list) and zeros where the tensors' data would be, in a sparse file, which takes disk space only
 *  for the header.
 */
import { execFileSync } from 'node:child_process';
import { open, rm, stat, truncate } from 'node:fs/promises';
import path from 'node:path';

import { readGgufHeader } from '../../src/packs/gguf.ts';

/** The most disk space a hollow file may take beyond its header: room for the file system's allocation unit (NTFS
 *  gives a sparse file's data 64 KiB at a time). */
const SLACK = 1 << 20;
/** The size of the file with which checkSparseFiles tries a folder. */
const PROBE_SIZE = 1 << 30;

/** Throws if the file system of `folder` cannot make sparse files (FAT and exFAT cannot), after trying it on a
 *  small file, so that no hollow file fills the disk with zeros. */
export async function checkSparseFiles(folder: string): Promise<void> {
    const probe = path.join(folder, `.hollow-probe-${process.pid}-${Date.now()}`);
    await makeSparseFile(probe, PROBE_SIZE, Buffer.alloc(0));
    await rm(probe);
}

/** Makes `file` the hollow copy of a GGUF file of `size` bytes whose first bytes `readStart(length)` reads. Gets
 *  the length of its header. */
export async function makeHollowGguf(file: string, size: number, readStart: (length: number) => Promise<Buffer>)
    : Promise<number> {
    let start: Buffer = Buffer.alloc(0);
    const { dataStart } = await readGgufHeader(size, async length => start = await readStart(length), 1 << 20);
    // (`start` may end in the padding before dataStart, which GGUF files fill with zeros)
    await makeSparseFile(file, size, start.subarray(0, dataStart));
    return dataStart;
}

/** Makes `file` a sparse file of `size` bytes that starts with `head`, with zeros after it, which take no disk space.
 *  Throws, deleting the new file, if the file system cannot make it sparse. Throws too if `file` exists: it may be a
 *  real download, which this must not replace, and how much disk space a file takes cannot tell. */
export async function makeSparseFile(file: string, size: number, head: Buffer): Promise<void> {
    const handle = await open(file, 'wx').catch((e: NodeJS.ErrnoException) => {
        throw e.code === 'EEXIST'
            ? new Error(`${file} is there already (a real download?). Delete it or choose another folder.`) : e;
    });
    try {
        await handle.write(head, 0, head.length, 0);
    } finally {
        await handle.close();
    }
    try {
        if (process.platform === 'win32')   // (Linux's and macOS's file systems make every file sparse)
            execFileSync('fsutil', ['sparse', 'setflag', file], { stdio: 'pipe' });
        await truncate(file, size);
        const allocated = getAllocated(await stat(file));
        if (allocated > head.length + SLACK)
            throw new Error(`it took ${allocated} bytes of disk space for ${head.length} bytes of data`);
    } catch (e) {
        await rm(file, { force: true });
        throw new Error(`Cannot make sparse files in ${path.dirname(file)} (${(e as Error).message.trim()}). `
            + 'Choose a folder on NTFS (Windows) or on ext4, XFS, Btrfs or APFS.');
    }
}

/** Gets the disk space a file takes. */
function getAllocated(stats: { blocks: number }): number {
    return stats.blocks * 512;
}

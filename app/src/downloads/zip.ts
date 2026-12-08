/**
 *  Reading zip archives (AMD's Python wheels) a piece at a time, so that only the files Strataq needs from a large
 *  archive on a web server are downloaded: the central directory says where each file's bytes are, and a range
 *  request fetches them. Large archives (zip64) are read too.
 */
import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { rename, rm } from 'node:fs/promises';
import { Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { promisify } from 'node:util';
import { createInflateRaw, inflateRaw } from 'node:zlib';

/** A file in a zip archive, as its central directory describes it. */
export interface ZipEntry {
    /** Path in the archive, with `/` between folders; a folder's ends with `/`. */
    name: string;
    /** How its bytes are stored: 0 as they are, 8 compressed with deflate. */
    method: number;
    /** Size of the file. */
    size: number;
    /** Size of its bytes in the archive. */
    compressedSize: number;
    /** Where its local header starts in the archive; its bytes follow the header. */
    headerOffset: number;
}

/** Reads `length` bytes from `start` of an archive. */
export type ReadBytes = (start: number, length: number) => Promise<Buffer>;

/** Signatures of the zip records this module reads. */
const END = 0x06054b50, END64 = 0x06064b50, END64_LOCATOR = 0x07064b50, CENTRAL = 0x02014b50, LOCAL = 0x04034b50;

/** Bytes at the end of an archive that hold its end record: the record (22) and the longest comment it may have. */
const END_SEARCH = 22 + 0xffff;

/** Lists the files of a zip archive of `size` bytes. Throws if it does not look like a zip archive. */
export async function readZipEntries(read: ReadBytes, size: number): Promise<ZipEntry[]> {
    const tailStart = Math.max(0, size - END_SEARCH);
    const tail = await read(tailStart, size - tailStart);
    let at = tail.length - 22;
    while (at >= 0 && tail.readUInt32LE(at) !== END)
        at--;
    if (at < 0)
        throw new Error('The file is not a zip archive (it has no end record).');
    let count = tail.readUInt16LE(at + 10), directorySize = tail.readUInt32LE(at + 12);
    let directoryStart = tail.readUInt32LE(at + 16);
    if (count === 0xffff || directorySize === 0xffffffff || directoryStart === 0xffffffff) {
        if (at < 20 || tail.readUInt32LE(at - 20) !== END64_LOCATOR)
            throw new Error('The zip archive is too large for its end record and has no zip64 record.');
        const end64 = await read(Number(tail.readBigUInt64LE(at - 12)), 56);
        if (end64.readUInt32LE(0) !== END64)
            throw new Error('The zip archive\'s zip64 end record is damaged.');
        count = Number(end64.readBigUInt64LE(32));
        directorySize = Number(end64.readBigUInt64LE(40));
        directoryStart = Number(end64.readBigUInt64LE(48));
    }
    const directory = directoryStart >= tailStart ? tail.subarray(directoryStart - tailStart)
        : await read(directoryStart, directorySize);
    const entries: ZipEntry[] = [];
    for (let p = 0; entries.length < count; ) {
        if (directory.readUInt32LE(p) !== CENTRAL)
            throw new Error('The zip archive\'s central directory is damaged.');
        const nameLength = directory.readUInt16LE(p + 28), extraLength = directory.readUInt16LE(p + 30);
        const entry: ZipEntry = { name: directory.toString('utf8', p + 46, p + 46 + nameLength),
            method: directory.readUInt16LE(p + 10), size: directory.readUInt32LE(p + 24),
            compressedSize: directory.readUInt32LE(p + 20), headerOffset: directory.readUInt32LE(p + 42) };
        readZip64Sizes(entry, directory.subarray(p + 46 + nameLength, p + 46 + nameLength + extraLength));
        entries.push(entry);
        p += 46 + nameLength + extraLength + directory.readUInt16LE(p + 32);
    }
    return entries;
}

/** Finds where the bytes of `entry` start in its archive, after its local header. */
export async function getZipDataStart(read: ReadBytes, entry: ZipEntry): Promise<number> {
    const header = await read(entry.headerOffset, 30);
    if (header.readUInt32LE(0) !== LOCAL)
        throw new Error(`The zip archive's header of ${entry.name} is damaged.`);
    return entry.headerOffset + 30 + header.readUInt16LE(26) + header.readUInt16LE(28);
}

/** Reads the whole of a small file of a zip archive. */
export async function readZipFile(read: ReadBytes, entry: ZipEntry): Promise<Buffer> {
    const data = await read(await getZipDataStart(read, entry), entry.compressedSize);
    return entry.method === 8 ? await promisify(inflateRaw)(data) : data;
}

/** Writes the file whose bytes, as a zip archive stores them compressed with deflate (method 8), are in the file
 *  `data`, into `to`, and checks that its SHA-256 is `sha256`. Publishes the file only after it passes. */
export async function inflateZipData(data: string, to: string, sha256: string): Promise<void> {
    const hash = createHash('sha256');
    const hashing = new Transform({ transform(chunk: Buffer, _, done) {
        hash.update(chunk);
        done(null, chunk);
    } });
    const part = `${to}.part`;
    try {
        await pipeline(createReadStream(data), createInflateRaw(), hashing, createWriteStream(part));
        if (hash.digest('hex') !== sha256)
            throw new Error(`${to} arrived damaged (its SHA-256 does not match); download it again.`);
        await rename(part, to);
    } finally {
        await rm(part, { force: true });
    }
}

/** Replaces the sizes and offset of `entry` that do not fit 32 bits with the ones of its zip64 extra field (`extra`),
 *  which holds those that do not fit, in this order. */
function readZip64Sizes(entry: ZipEntry, extra: Buffer) {
    for (let p = 0; p + 4 <= extra.length; p += 4 + extra.readUInt16LE(p + 2)) {
        if (extra.readUInt16LE(p) !== 1)
            continue;
        let at = p + 4;
        for (const key of ['size', 'compressedSize', 'headerOffset'] as const) {
            if (entry[key] !== 0xffffffff)
                continue;
            entry[key] = Number(extra.readBigUInt64LE(at));
            at += 8;
        }
    }
}

import { open, rename, rm, stat } from 'node:fs/promises';
import path from 'node:path';

/** A metadata value of a GGUF file. 64-bit integers become numbers (the values GGUF files carry fit in 53 bits). */
export type GgufValue = number | boolean | string | GgufValue[];

/** One tensor of a GGUF file, as its header describes it. */
export interface GgufTensor {
    name: string;
    /** Dimensions, innermost first (ggml's order: a matrix is [columns, rows]). */
    shape: number[];
    typeId: number;
    /** ggml's name of the type (`BF16`, `IQ3_S`, ...), or `type<id>` for one this reader does not know. */
    typeName: string;
    /** Where the tensor's data starts, from the start of the file. */
    offset: number;
    /** Size of the tensor's data; undefined for a type whose block size this reader does not know. */
    bytes?: number;
}

/** The header of one GGUF file: its metadata and its tensors. Tensor data is not read. */
export interface GgufFile {
    path: string;
    /** Size of the whole file. */
    size: number;
    metadata: Record<string, GgufValue>;
    /** Keys of the metadata values that are floating-point numbers, or arrays of them: a value such as 16 may have
     *  been stored as a float, which a GgufValue cannot tell. */
    floatKeys: Set<string>;
    tensors: GgufTensor[];
    /** Where the data section starts; tensor offsets in the header are relative to it. */
    dataStart: number;
}

/** All files of one model: a single GGUF, or every shard of a split one (`<name>-0000N-of-0000M.gguf`). */
export interface GgufModel {
    /** The files in order; the first holds the model's metadata. */
    files: GgufFile[];
    /** Each tensor by name, with the file that holds it. A merged tensor (MERGED_TENSORS) is not listed itself but
     *  as its two parts. */
    tensors: Map<string, GgufTensor & { file: GgufFile }>;
}

/** ggml's type ids and names, including the types of the forks Strataq's model files come from. */
export const GGML_TYPES: Readonly<Record<number, string>> = {
    0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K', 11: 'Q3_K',
    12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S',
    20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64', 28: 'F64',
    29: 'IQ1_M', 30: 'BF16', 34: 'TQ1_0', 35: 'TQ2_0', 39: 'MXFP4', 40: 'NVFP4', 42: 'Q2_0',
    // llama.cpp's MXFP8 (43), and 67 for it in unsloth's fork
    43: 'MXFP8', 67: 'MXFP8',
    // the trellis types of agentionai's llama.cpp fork (143-149) and Strataq's own (224-227)
    143: 'PTQ1_0', 144: 'TQ2_T', 145: 'TQK6', 146: 'TQK7', 147: 'TQP5', 148: 'TQP6', 149: 'TQP7',
    224: 'TQK5X', 225: 'TQK4X', 226: 'TQK5T', 227: 'TQK4T',
};

/** Each type's block: [values in a block, bytes in a block]. */
export const BLOCK_GEOMETRY: Readonly<Record<string, readonly [number, number]>> = {
    F32: [1, 4], F16: [1, 2], BF16: [1, 2], F64: [1, 8], I8: [1, 1], I16: [1, 2], I32: [1, 4], I64: [1, 8],
    Q4_0: [32, 18], Q4_1: [32, 20], Q5_0: [32, 22], Q5_1: [32, 24], Q8_0: [32, 34], Q8_1: [32, 36],
    Q2_K: [256, 84], Q3_K: [256, 110], Q4_K: [256, 144], Q5_K: [256, 176], Q6_K: [256, 210], Q8_K: [256, 292],
    IQ2_XXS: [256, 66], IQ2_XS: [256, 74], IQ3_XXS: [256, 98], IQ1_S: [256, 50], IQ4_NL: [32, 18], IQ3_S: [256, 110],
    IQ2_S: [256, 82], IQ4_XS: [256, 136], IQ1_M: [256, 56], Q2_0: [64, 18], MXFP4: [32, 17], MXFP8: [32, 33],
    NVFP4: [64, 36], TQ2_T: [128, 34], TQK6: [128, 26], TQK7: [128, 30], PTQ1_0: [128, 28], TQP5: [128, 42],
    TQP6: [128, 50], TQP7: [128, 58], TQK5X: [128, 22], TQK4X: [128, 18], TQK5T: [128, 22], TQK4T: [128, 18],
};

/** Reads the header of a GGUF file (version 3). Throws if the file is not one or its header is damaged. */
export async function readGguf(file: string): Promise<GgufFile> {
    const { size } = await stat(file);
    const handle = await open(file, 'r');
    try {
        // The header is read whole: a DeepSeek file's vocabulary and hash tables make it a few MB at most
        return { path: file, size, ...await readGgufHeader(size, async length => {
            const buffer = Buffer.alloc(length);
            await handle.read(buffer, 0, length, 0);
            return buffer;
        }, 16 << 20) };
    } catch (e) {
        throw new Error(`${path.basename(file)}: ${(e as Error).message}`);
    } finally {
        await handle.close();
    }
}

/** Reads the header of a GGUF file of `size` bytes (version 3) through `readStart`, which gets the file's first
 *  `length` bytes: first `firstLength` of them, then four times more until the header fits. Throws if the file is
 *  not a GGUF file or its header is damaged. */
export async function readGgufHeader(size: number, readStart: (length: number) => Promise<Buffer>,
    firstLength: number): Promise<Omit<GgufFile, 'path' | 'size'>> {
    for (let length = Math.min(size, firstLength); ; length = Math.min(size, length * 4)) {
        try {
            return parseHeader(await readStart(length));
        } catch (e) {
            if (!(e instanceof HeaderEnd) || length === size)
                throw e;
        }
    }
}

/** Reads every file of the model whose single or first file is `first`, and checks that the shards belong
 *  together (as the engine checks them). Throws naming the missing shards of an incomplete download. */
export async function readGgufModel(first: string): Promise<GgufModel> {
    const paths = getShardPaths(first);
    const missing = (await Promise.all(paths.map(p => stat(p).then(() => '', () => p)))).filter(Boolean);
    if (missing.length)
        throw new Error(`Some of the model's files are missing (is the download finished?): ${missing.join(', ')}`);
    return getGgufModel(await Promise.all(paths.map(readGguf)));
}

/** Gets the model whose files' headers are `files`, in order, and checks that they belong together (as the engine
 *  checks them). */
export function getGgufModel(files: GgufFile[]): GgufModel {
    checkSplit(files);
    const tensors: GgufModel['tensors'] = new Map();
    for (const file of files) {
        for (const t of file.tensors) {
            if (t.bytes === undefined || t.offset + t.bytes > file.size)
                throw new Error(`${path.basename(file.path)}: unsupported or truncated tensor ${t.name}`);
            for (const part of getMergedParts(t, files[0].metadata)) {
                if (tensors.has(part.name))
                    throw new Error(`${path.basename(file.path)}: duplicate tensor ${part.name}`);
                tensors.set(part.name, { ...part, file });
            }
        }
    }
    return { files, tensors };
}

/** Reads `length` bytes of `file`, starting `offset` bytes from its start, into a Buffer whose ArrayBuffer holds
 *  just those bytes (so that a typed array can view `buffer`). */
export async function readFileRange(file: string, offset: number, length: number): Promise<Buffer> {
    const handle = await open(file, 'r');
    try {
        const buffer = Buffer.alloc(length);
        for (let done = 0; done < length;) {
            const { bytesRead } = await handle.read(buffer, done, length - done, offset + done);
            if (!bytesRead)
                throw new Error(`${path.basename(file)} ends before byte ${offset + length}`);
            done += bytesRead;
        }
        return buffer;
    } finally {
        await handle.close();
    }
}

/** Decodes a tensor's values (DECODABLE_TYPES) to F32 using ggml's dequantize_row_* layouts and float32
 *  operation order. Finite values match the reference without fused multiply-add; NaN payloads are not preserved.
 *  Reads little-endian GGUF data on the supported x86-64 hosts. Throws for another type. */
export function decodeValues(raw: Buffer, type: string): Float32Array {
    const decode = DECODERS[type];
    if (!decode)
        throw new Error(`Cannot decode ${type} values.`);
    return decode(raw);
}

/** The decoder of each type decodeValues decodes. */
const DECODERS: Readonly<Record<string, (raw: Buffer) => Float32Array>> = {
    F32: raw => new Float32Array(getBytes(raw)),
    F16: raw => Float32Array.from(new Float16Array(getBytes(raw))),
    BF16: raw => widenBf16(new Uint16Array(getBytes(raw))),
    Q8_0: decodeQ8,
    Q4_K: raw => decodeQ4KOrQ5K(raw, false),
    Q5_K: raw => decodeQ4KOrQ5K(raw, true),
    Q6_K: decodeQ6K,
    IQ4_NL: decodeIq4Nl,
};

/** The tensor types decodeValues decodes. */
export const DECODABLE_TYPES: ReadonlySet<string> = new Set(Object.keys(DECODERS));

// Direct loops avoid the per-value callback overhead of typed-array from() during bulk pack conversion.

/** Rounds F32 values to BF16 to nearest-even, halfway cases included, as ggml does for finite values. */
export function roundToBf16(values: Float32Array): Uint16Array {
    const bits = new Uint32Array(values.buffer, values.byteOffset, values.length);
    const halves = new Uint16Array(bits.length);
    for (let i = 0; i < bits.length; i++)
        halves[i] = (bits[i] + 0x7FFF + ((bits[i] >>> 16) & 1)) >>> 16;
    return halves;
}

/** Gets the F32 values of BF16 `halves`, exactly. */
export function widenBf16(halves: Uint16Array): Float32Array {
    const bits = new Uint32Array(halves.length);
    for (let i = 0; i < halves.length; i++)
        bits[i] = halves[i] << 16;
    return new Float32Array(bits.buffer);
}

/** A tensor for writeGguf: its header and a function that makes its data, which is called once, in order. */
export interface GgufTensorSource {
    name: string;
    /** ggml's name of the type (a key of BLOCK_GEOMETRY). */
    typeName: string;
    /** Dimensions, innermost first. */
    shape: number[];
    getData(): Promise<Buffer>;
}

/** Writes a GGUF file (version 3, tensor data 32-byte aligned, as llama.cpp's gguf-py writes it) with string
 *  metadata. Each tensor's data is made only when it is written, so one tensor at a time is in memory. The file
 *  appears under its name only when it is complete. Throws if a tensor's data is not the size its shape gives. */
export async function writeGguf(file: string, metadata: Record<string, string>, tensors: GgufTensorSource[])
    : Promise<void> {
    const parts: Buffer[] = [Buffer.from('GGUF'), u32(3), u64(tensors.length), u64(Object.keys(metadata).length)];
    for (const [key, value] of Object.entries(metadata))
        parts.push(str(key), u32(8), str(value));
    const sizes = tensors.map(t => getTensorBytes(t.typeName, t.shape));
    let offset = 0;
    for (const [i, t] of tensors.entries()) {
        const typeId = Number(Object.keys(GGML_TYPES).find(id => GGML_TYPES[Number(id)] === t.typeName));
        if (sizes[i] === undefined || Number.isNaN(typeId))
            throw new RangeError(`writeGguf: ${t.name} has the unknown type ${t.typeName} or an odd shape`);
        parts.push(str(t.name), u32(t.shape.length), ...t.shape.map(u64), u32(typeId), u64(offset));
        offset += Math.ceil(sizes[i] / 32) * 32;
    }
    const header = Buffer.concat(parts);
    const handle = await open(file + '.part', 'w');
    try {
        try {
            await handle.writeFile(Buffer.concat([header, Buffer.alloc(-header.length & 31)]));
            for (const [i, t] of tensors.entries()) {
                const data = await t.getData();
                if (data.length !== sizes[i])
                    throw new RangeError(`writeGguf: ${t.name} has ${data.length} bytes, not ${sizes[i]}`);
                await handle.writeFile(data);
                await handle.writeFile(Buffer.alloc(-data.length & 31));
            }
        } finally {
            await handle.close();
        }
        await rename(file + '.part', file);
    } catch (error) {
        await rm(file + '.part', { force: true });
        throw error;
    }

    function u32(n: number) {
        const b = Buffer.alloc(4);
        b.writeUInt32LE(n);
        return b;
    }
    function u64(n: number) {
        const b = Buffer.alloc(8);
        b.writeBigUInt64LE(BigInt(n));
        return b;
    }
    function str(s: string) {
        return Buffer.concat([u64(Buffer.byteLength(s)), Buffer.from(s)]);
    }
}

/** Gets the paths of every shard of the model whose single or first file is `first`. */
export function getShardPaths(first: string): string[] {
    const m = /-(\d{5})-of-(\d{5})\.gguf$/i.exec(first);
    if (!m)
        return [first];
    const total = Number(m[2]);
    return Array.from({ length: total }, (_, i) =>
        `${first.slice(0, m.index)}-${String(i + 1).padStart(5, '0')}-of-${m[2]}.gguf`);
}

/** The types of metadata carried as tensors, such as the ISTA-DAS sets' engram_token_map, which are not weights. */
export const INTEGER_TYPES: ReadonlySet<string> = new Set(['I8', 'I16', 'I32', 'I64', 'F64']);

/** The names of the tensors of lookup tables, of which a token reads only a row: Qwen's per-layer embedding table
 *  (20 billion of Qwen4-35B-A3B's 56 billion weights) and DeepSeek's Engram (`per_layer_token_embd.*` in llama.cpp's
 *  files, `blk.N.engram_*` in ISTA-DASLab's). */
const LOOKUP_TABLE_TENSORS = /^per_layer_token_embd\.|^blk\.\d+\.engram_/;

/** Bits per weight of ggml's Q8_0: 32 weights of 8 bits and their 16-bit scale. */
const Q8_0_BITS = 8.5;

/** Gets the average bits per weight of a model's tensors, leaving out metadata carried as tensors (INTEGER_TYPES)
 *  and lookup tables (LOOKUP_TABLE_TENSORS); undefined if no tensor is left. Tensor sizes include their alignment
 *  padding (getTensorBytesWithout), and tensors of types this reader has no block size for count. With
 *  `bf16As8Bit`, BF16 matrices but the embedding table count as the Q8_0 ones that strata-nemochonk makes of them. */
export function getBitsPerWeight(files: readonly GgufFile[], bf16As8Bit = false): number | undefined {
    let bytes = 0, weights = 0;
    for (const file of files) {
        const skipped = new Set<string>();
        for (const t of file.tensors) {
            if (INTEGER_TYPES.has(t.typeName) || LOOKUP_TABLE_TENSORS.test(t.name))
                skipped.add(t.name);
            else {
                const count = t.shape.reduce((a, b) => a * b, 1);
                weights += count;
                if (bf16As8Bit && t.typeName === 'BF16' && t.name !== 'token_embd.weight')
                    bytes -= count * (16 - Q8_0_BITS) / 8;
            }
        }
        bytes += getTensorBytesWithout(file, skipped);
    }
    return weights ? 8 * bytes / weights : undefined;
}

/** Gets the bytes of the tensors of a GGUF file (its header and size) but those named in `except`. A tensor's bytes
 *  run to the next tensor's start or the file's end: they include its alignment padding, and a tensor of a type this
 *  reader has no block size for (Gyro's TQ1_0) counts too. */
export function getTensorBytesWithout(file: Pick<GgufFile, 'size' | 'tensors' | 'dataStart'>,
    except: ReadonlySet<string>): number {
    const starts = file.tensors.map(t => t.offset).sort((a, b) => a - b);
    const left = file.tensors.filter(t => except.has(t.name))
        .reduce((sum, t) => sum + (starts.find(s => s > t.offset) ?? file.size) - t.offset, 0);
    return file.size - file.dataStart - left;
}

/** Thrown by the header parser when the buffer ends before the header does. */
class HeaderEnd extends Error {}

/** Parses a GGUF header from the start of a file. Throws HeaderEnd if `buffer` ends first. */
function parseHeader(buffer: Buffer): Omit<GgufFile, 'path' | 'size'> {
    let at = 0;
    if (buffer.length < 24 || buffer.readUInt32LE(0) !== 0x46554747)
        throw new Error('not a GGUF file');
    const version = buffer.readUInt32LE(4);
    if (version !== 3)
        throw new Error(`GGUF version ${version}; Strataq reads version 3`);
    const nTensors = readU64(8), nValues = readU64(16);
    at = 24;
    const metadata: Record<string, GgufValue> = {};
    const floatKeys = new Set<string>();
    for (let i = 0; i < nValues; i++) {
        const key = readString();
        const type = readU32(), start = at;
        metadata[key] = readValue(type);
        // (an array starts with its items' type)
        if ([6, 12].includes(type === 9 ? buffer.readUInt32LE(start) : type))
            floatKeys.add(key);
    }
    const tensors: GgufTensor[] = [];
    for (let i = 0; i < nTensors; i++) {
        const name = readString();
        const shape = Array.from({ length: readU32() }, () => readU64());
        const typeId = readU32();
        const typeName = GGML_TYPES[typeId] ?? `type${typeId}`;
        tensors.push({ name, shape, typeId, typeName, offset: readU64(), bytes: getTensorBytes(typeName, shape) });
    }
    const alignment = metadata['general.alignment'] ?? 32;
    if (typeof alignment !== 'number' || alignment <= 0 || alignment % 8)
        throw new Error('general.alignment must be a positive multiple of 8');
    const dataStart = Math.ceil(at / alignment) * alignment;
    for (const t of tensors)
        t.offset += dataStart;
    return { metadata, floatKeys, tensors, dataStart };

    function need(n: number) {
        if (at + n > buffer.length)
            throw new HeaderEnd('the header ends early');
    }
    function readU32() {
        need(4);
        return buffer.readUInt32LE((at += 4) - 4);
    }
    function readU64(offset?: number) {
        if (offset !== undefined)
            return Number(buffer.readBigUInt64LE(offset));
        need(8);
        return Number(buffer.readBigUInt64LE((at += 8) - 8));
    }
    function readString() {
        const n = readU64();
        need(n);
        return buffer.toString('utf8', at, (at += n));
    }
    function readValue(type: number): GgufValue {
        const scalar = SCALARS[type];
        if (scalar) {
            need(scalar.size);
            const value = scalar.read(buffer, at);
            at += scalar.size;
            return value;
        }
        if (type === 8)
            return readString();
        if (type !== 9)
            throw new Error(`unknown metadata value type ${type}`);
        const itemType = readU32(), count = readU64();
        if (itemType === 9)
            throw new Error('nested metadata arrays are not supported');
        return Array.from({ length: count }, () => readValue(itemType));
    }
}

/** The fixed-size metadata value types: their sizes and readers. */
const SCALARS: Readonly<Record<number, { size: number; read(b: Buffer, at: number): number | boolean }>> = {
    0: { size: 1, read: (b, at) => b.readUInt8(at) }, 1: { size: 1, read: (b, at) => b.readInt8(at) },
    2: { size: 2, read: (b, at) => b.readUInt16LE(at) }, 3: { size: 2, read: (b, at) => b.readInt16LE(at) },
    4: { size: 4, read: (b, at) => b.readUInt32LE(at) }, 5: { size: 4, read: (b, at) => b.readInt32LE(at) },
    6: { size: 4, read: (b, at) => b.readFloatLE(at) }, 7: { size: 1, read: (b, at) => b.readUInt8(at) !== 0 },
    10: { size: 8, read: (b, at) => Number(b.readBigUInt64LE(at)) },
    11: { size: 8, read: (b, at) => Number(b.readBigInt64LE(at)) },
    12: { size: 8, read: (b, at) => b.readDoubleLE(at) },
};

/** Decodes Q8_0 blocks as ggml's dequantize_row_q8_0 does. A block of 32 values holds an F16 scale d and 32 signed
 *  bytes; a value is d * byte. */
function decodeQ8(raw: Buffer): Float32Array {
    const values = new Float32Array(raw.length / 34 * 32);
    const codes = new Int8Array(raw.buffer, raw.byteOffset, raw.length);
    for (let at = 0, y = 0; at < raw.length; at += 34) {
        const d = readF16(raw, at);
        for (let i = 0; i < 32; i++)
            values[y++] = d * codes[at + 2 + i];
    }
    return values;
}

/** Decodes Q4_K blocks (`hasFifthBit` false) or Q5_K blocks as ggml's dequantize_row_q4_K and dequantize_row_q5_K
 *  do. A block of 256 values holds an F16 scale d and minimum m, then the six-bit scale and minimum of each of its
 *  eight runs of 32 values (12 bytes), then for Q5_K each value's fifth bit (32 bytes: value l of run j is bit j of
 *  byte l), then its four low bits (128 bytes: runs 2k and 2k + 1 in the low and high halves of bytes 32k to
 *  32k + 31). A value is d * scale * code - m * minimum. */
function decodeQ4KOrQ5K(raw: Buffer, hasFifthBit: boolean): Float32Array {
    const blockBytes = hasFifthBit ? 176 : 144;
    const values = new Float32Array(raw.length / blockBytes * 256);
    for (let at = 0, y = 0; at < raw.length; at += blockBytes) {
        const d = readF16(raw, at), m = readF16(raw, at + 2);
        const sm = at + 4, high = at + 16, low = at + (hasFifthBit ? 48 : 16);
        for (let j = 0; j < 8; j++) {
            // ggml's get_scale_min_k4
            const scale = j < 4 ? raw[sm + j] & 63 : (raw[sm + j + 4] & 15) | (raw[sm + j - 4] >> 6) << 4;
            const min = j < 4 ? raw[sm + j + 4] & 63 : (raw[sm + j + 4] >> 4) | (raw[sm + j] >> 6) << 4;
            const factor = Math.fround(d * scale), offset = Math.fround(m * min);
            for (let l = 0; l < 32; l++) {
                const code = (raw[low + (j >> 1) * 32 + l] >> (j & 1) * 4 & 15)
                    + (hasFifthBit ? (raw[high + l] >> j & 1) * 16 : 0);
                values[y++] = Math.fround(factor * code) - offset;
            }
        }
    }
    return values;
}

/** Decodes Q6_K blocks as ggml's dequantize_row_q6_K does. A block of 256 values, in two halves of 128, holds each
 *  value's four low bits (128 bytes: per half 64, value 32k + l of a half in byte l + 32 * (k & 1), low nibble for
 *  k < 2), its two high bits (64 bytes: per half 32, value 32k + l in bits 2k and 2k + 1 of byte l), the signed
 *  eight-bit scale of each run of 16 values (16 bytes), then an F16 scale d. A value is d * scale * (code - 32). */
function decodeQ6K(raw: Buffer): Float32Array {
    const values = new Float32Array(raw.length / 210 * 256);
    const scales = new Int8Array(raw.buffer, raw.byteOffset, raw.length);
    for (let at = 0, y = 0; at < raw.length; at += 210, y += 256) {
        const d = readF16(raw, at + 208);
        for (let half = 0; half < 2; half++) {
            const ql = at + half * 64, qh = at + 128 + half * 32, sc = at + 192 + half * 8;
            for (let k = 0; k < 4; k++) {
                for (let l = 0; l < 32; l++) {
                    const code = (raw[ql + l + (k & 1) * 32] >> (k >> 1) * 4 & 15) | (raw[qh + l] >> 2 * k & 3) << 4;
                    values[y + half * 128 + k * 32 + l] = Math.fround(d * scales[sc + (l >> 4) + 2 * k]) * (code - 32);
                }
            }
        }
    }
    return values;
}

/** Decodes IQ4_NL blocks as ggml's dequantize_row_iq4_nl does. A block of 32 values holds an F16 scale d and 16
 *  bytes. The low nibble of byte j indexes IQ4_NL_VALUES for output j; the high nibble indexes the same table
 *  for output j + 16. A value is d * IQ4_NL_VALUES[index]. */
function decodeIq4Nl(raw: Buffer): Float32Array {
    const values = new Float32Array(raw.length / 18 * 32);
    for (let at = 0, y = 0; at < raw.length; at += 18, y += 32) {
        const d = readF16(raw, at);
        for (let j = 0; j < 16; j++) {
            values[y + j] = d * IQ4_NL_VALUES[raw[at + 2 + j] & 15];
            values[y + j + 16] = d * IQ4_NL_VALUES[raw[at + 2 + j] >> 4];
        }
    }
    return values;
}

/** ggml's kvalues_iq4nl: the values IQ4_NL's four-bit indices stand for, before the block's scale. */
const IQ4_NL_VALUES = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/** Reads the F16 number at `at` in `raw`. */
function readF16(raw: Buffer, at: number): number {
    F16_BITS[0] = raw[at] | raw[at + 1] << 8;
    return F16_VALUE[0];
}

/** A scratch F16 for readF16, and its bits. */
const F16_VALUE = new Float16Array(1), F16_BITS = new Uint16Array(F16_VALUE.buffer);

/** Gets the bytes of `raw` as an ArrayBuffer of their own, for a typed array of elements wider than a byte, which
 *  must start at a multiple of their size. */
function getBytes(raw: Buffer) {
    return raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length);
}

/** Gets the data size of a tensor; undefined if its type's block is unknown or its values do not fill whole
 *  blocks. */
function getTensorBytes(typeName: string, shape: number[]): number | undefined {
    const geometry = BLOCK_GEOMETRY[typeName];
    const values = shape.reduce((a, b) => a * b, 1);
    return geometry && values % geometry[0] === 0 ? values / geometry[0] * geometry[1] : undefined;
}

/** Checks the split keys as the engine does: the first shard holds the metadata, and every shard says which of how
 *  many it is, so that a shard of another model, or one renamed into the set, is refused instead of mixed in. */
function checkSplit(files: GgufFile[]) {
    const name = (f: GgufFile) => path.basename(f.path);
    const first = files[0].metadata;
    if (files.length === 1) {
        if (Number(first['split.count'] ?? 1) > 1)
            throw new Error(`${name(files[0])} is the first of ${first['split.count']} files, but its name has no `
                + '-00001-of-0000N.gguf to find the others by');
        return;
    }
    if (!('general.architecture' in first))
        throw new Error(`${name(files[0])} has no general.architecture; the first file of a split model holds the `
            + 'metadata');
    const total = first['split.tensors.count'];
    for (const [i, f] of files.entries()) {
        const m = f.metadata;
        if (m['split.count'] !== files.length || m['split.no'] !== i
            || (total !== undefined && m['split.tensors.count'] !== total))
            throw new Error(`${name(f)} does not say it is file ${i + 1} of ${files.length} of this model`);
    }
    const count = files.reduce((n, f) => n + f.tensors.length, 0);
    if (total !== undefined && count !== total)
        throw new Error(`the ${files.length} files hold ${count} tensors, but split.tensors.count is ${total}`);
}

/** Gets the tensors that a model's tensor `t` holds: for a merged one (MERGED_TENSORS), its two parts, each a view
 *  of a run of its rows; otherwise `t` itself. `metadata` is the model's (its first file's). Throws for a merged
 *  tensor whose rows do not split as the metadata says. */
function getMergedParts(t: GgufTensor, metadata: Record<string, GgufValue>): GgufTensor[] {
    const m = /^(blk\.\d+\.)(\w+)\.weight$/.exec(t.name);
    const merged = m && MERGED_TENSORS.find(x => x.merged === m[2]);
    if (!merged)
        return [t];
    const key = `${metadata['general.architecture']}.${merged.secondRows}`, second = metadata[key];
    const [ne0, rows] = t.shape;
    if (t.shape.length !== 2 || typeof second !== 'number' || !Number.isInteger(second)
        || !(second > 0 && second < rows) || ne0 % BLOCK_GEOMETRY[t.typeName][0])
        throw new Error(`${t.name} [${t.shape}] cannot be split into ${merged.parts.join(' and ')} by ${key} `
            + `(${second}).`);
    const rowBytes = t.bytes! / rows, first = rows - second;
    return [first, second].map((n, i) => ({ ...t, name: `${m[1]}${merged.parts[i]}.weight`, shape: [ne0, n],
        offset: t.offset + i * first * rowBytes, bytes: n * rowBytes }));
}

/** Tensors that llama.cpp's qwen4exp files (Qwen4-35B-A3B's) store merged: each holds the rows of two of the
 *  engine's tensors, the first part's then the second's (llama.cpp's src/models/qwen4exp.cpp, `create_merged`).
 *  `secondRows` is the metadata key, after `<architecture>.`, of the second part's row count. The engine's GGUF
 *  reader splits them by the same rule. */
const MERGED_TENSORS = [
    { merged: 'attn_qkv_gate', parts: ['attn_qkv', 'attn_gate'], secondRows: 'ssm.inner_size' },
    { merged: 'ssm_beta_alpha', parts: ['ssm_beta', 'ssm_alpha'], secondRows: 'ssm.time_step_rank' },
    { merged: 'hc_attn_down_inject', parts: ['hc_attn_down', 'hc_attn_inject'],
        secondRows: 'hyper_connection.count' },
    { merged: 'hc_ffn_down_inject', parts: ['hc_ffn_down', 'hc_ffn_inject'], secondRows: 'hyper_connection.count' },
] as const;

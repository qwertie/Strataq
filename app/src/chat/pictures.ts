/**
 *  Pictures in chat requests: reading one that a client sends, checking its format by its first bytes, decoding it
 *  (with sharp, i.e. libvips) where the model's picture path needs pixels, and its place in the prompt.
 *  The server uses these; the page does not (sharp is a native module).
 */
import { readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';

import { type ModelFamily } from '../base/model-configs.ts';
import { type Conversation } from './messages.ts';

/** A picture format Strataq reads. Others (SVG, HEIC, JPEG 2000, ...) are refused before any decoder sees them, so
 *  that the flaws of a rarely used decoder cannot be reached from a request. */
export type PictureFormat = 'jpeg' | 'png' | 'gif' | 'bmp' | 'webp' | 'tiff' | 'avif';

/** A picture's pixels: `height` rows of `width` pixels, 3 bytes (red, green, blue) each. */
export interface RgbPicture {
    width: number;
    height: number;
    rgb: Buffer;
}

/** The shape of DeepSeek V4.1's vision tower, which its pack's ds4.txt gives (`vision.*`). */
export interface DeepSeekPictureShape {
    /** Side of a patch, in pixels (14). */
    patch: number;
    /** Patches a side that one image token covers (3). */
    merge: number;
    /** Most image tokens one picture may take; 0: no limit. */
    maxTokens: number;
    /** Fewest pixels a picture is enlarged to (when that fits `maxTokens`). */
    minPixels: number;
}

/** Most bytes a picture may have; a picture URL is read up to this. */
export const MAX_PICTURE_BYTES = 32 << 20;

/** Most pixels a picture that sharp decodes may have, so that a small file cannot fill the memory; the DeepSeek
 *  engine's limit. Pictures that reach the picture reader as they are get only its decoder's limits. */
const MAX_PICTURE_PIXELS = 64 << 20;

/** Stands for a quoted placeholder while a prompt is rendered: two code points that Unicode keeps out of texts, in an
 *  order that a file which lists such code points does not have. */
const QUOTE_MARK = '\uFDD1\uFDD0';

/** Seconds to wait for the server of a picture URL. */
const DOWNLOAD_TIMEOUT_S = 60;

/** Reads the bytes of a picture a request names (a ContentPart's `source`): a data: URL, an http(s) URL, or a file
 *  on this computer (its full path or a file: URL). Throws a RangeError (a 400) saying why one cannot be read. */
export async function readPicture(source: string, signal?: AbortSignal): Promise<Buffer> {
    if (source.startsWith('data:'))
        return readDataUrl(source);
    if (/^https?:\/\//i.test(source))
        return download(source, signal);
    return readLocalFile(source);
}

/** Gets a picture's format from its first bytes; undefined for one Strataq does not read. */
export function getPictureFormat(bytes: Uint8Array): PictureFormat | undefined {
    const text = (start: number, end: number) => Buffer.from(bytes.subarray(start, end)).toString('latin1');
    if (text(0, 3) === '\xff\xd8\xff')
        return 'jpeg';
    if (text(0, 8) === '\x89PNG\r\n\x1a\n')
        return 'png';
    if (text(0, 6) === 'GIF87a' || text(0, 6) === 'GIF89a')
        return 'gif';
    if (text(0, 2) === 'BM')
        return 'bmp';
    if (text(0, 4) === 'RIFF' && text(8, 12) === 'WEBP')
        return 'webp';
    if (text(0, 4) === 'II*\0' || text(0, 4) === 'MM\0*')
        return 'tiff';
    // An ISO media file: its "ftyp" box lists its brand and the brands it is compatible with
    if (text(4, 8) === 'ftyp') {
        const end = Math.min(bytes.length, Buffer.from(bytes.subarray(0, 4)).readUInt32BE());
        for (let at = 8; at + 4 <= end; at += at === 8 ? 8 : 4) {
            if (text(at, at + 4) === 'avif' || text(at, at + 4) === 'avis')
                return 'avif';
        }
    }
    return undefined;
}

/** Gets a picture as the picture reader takes it, whose decoder reads JPEG, PNG, BMP and GIF: those as they are,
 *  but a JPEG that its EXIF data says is stored turned (a phone's portrait photo) upright, and other formats
 *  converted, both to PNG. */
export async function getReaderPicture(bytes: Buffer): Promise<Buffer> {
    const format = requireFormat(bytes);
    if (format === 'png' || format === 'gif' || format === 'bmp')
        return bytes;
    return decode(bytes, async pipeline => format === 'jpeg' && ((await pipeline.metadata()).orientation ?? 1) <= 1
        ? bytes : pipeline.png().toBuffer());
}

/** Gets a picture's pixels, upright and with any transparency over white, at the size `getSize` chooses from its
 *  own (resized with a Lanczos filter). */
export async function getRgbPicture(bytes: Buffer, getSize: (width: number, height: number) => [number, number])
    : Promise<RgbPicture> {
    if (requireFormat(bytes) === 'bmp')
        throw new RangeError('This model cannot read BMP pictures; send PNG or JPEG.');
    return decode(bytes, async pipeline => {
        const { data, info } = await pipeline.toColourspace('srgb').raw({ depth: 'uchar' })
            .toBuffer({ resolveWithObject: true });
        if (info.channels !== 3)
            throw new Error(`${info.channels} colour channels`);
        const [width, height] = getSize(info.width, info.height);
        const rgb = width === info.width && height === info.height ? data
            : await sharp(data, { raw: { width: info.width, height: info.height, channels: 3 } })
                .resize(width, height, { fit: 'fill', kernel: 'lanczos3' }).raw().toBuffer();
        return { width, height, rgb };
    });
}

/** The text that a family's chat template writes in place of a picture, which its tokenizer reads as one token. A
 *  family that reads no pictures has none. */
export const PICTURE_PLACEHOLDERS: Readonly<Partial<Record<ModelFamily, string>>> = {
    qwen: '<|image_pad|>', deepseek41: '<｜deepseek_image｜>', nemochonk: '[IMG]',
};

/** Gets the prompt that `render` makes of a conversation, and its tokens. Where the conversation quotes `placeholder`
 *  (its family's in PICTURE_PLACEHOLDERS), the prompt gets tokens that spell it out, so that the placeholder's own
 *  token always stands for a picture. */
export function encodePrompt(conversation: Conversation, placeholder: string | undefined,
    render: (conversation: Conversation) => string, encode: (text: string, parseSpecial?: boolean) => number[])
    : { text: string; tokens: number[] } {
    if (!placeholder) {
        const text = render(conversation);
        return { text, tokens: encode(text, true) };
    }
    const parts = render(replaceInTexts(conversation, placeholder, QUOTE_MARK) as Conversation).split(QUOTE_MARK);
    return { text: parts.join(placeholder),
        tokens: parts.flatMap((part, i) => [...i > 0 ? encode(placeholder) : [], ...encode(part, true)]) };
}

/** Gets the prompt's tokens with each picture's placeholder token `pad` repeated to fill the positions the picture
 *  takes (`counts`, in prompt order), and where each picture's run starts. `end` follows each run, if given. Throws a
 *  RangeError if the prompt does not hold one placeholder for each picture. */
export function expandPictureTokens(ids: readonly number[], pad: number, counts: readonly number[], end?: number)
    : { ids: number[]; starts: number[] } {
    const out: number[] = [], starts: number[] = [];
    ids.forEach(id => {
        if (id !== pad) {
            out.push(id);
        } else {
            if (starts.length === counts.length)
                throw new RangeError('The prompt and its pictures do not match.');
            starts.push(out.length);
            out.push(...new Array<number>(counts[starts.length - 1]).fill(pad));
            if (end !== undefined)
                out.push(end);
        }
    });
    if (starts.length !== counts.length)
        throw new RangeError('The prompt and its pictures do not match.');
    return { ids: out, starts };
}

/** Gets the number of image tokens a picture of this size takes in a DeepSeek V4.1 prompt: a row of merged patches
 *  for each `merge` patch rows, each row ended by a newline token, between a start and an end token (the engine's
 *  own count, ds4_model.cu). A partly covered cell counts as one. */
export function getDeepSeekSpanLength(width: number, height: number, shape: DeepSeekPictureShape): number {
    const rows = Math.ceil(Math.floor(height / shape.patch) / shape.merge);
    const columns = Math.ceil(Math.floor(width / shape.patch) / shape.merge);
    return rows * (columns + 1) + 2;
}

/** Gets the size DeepSeek V4.1's vision tower reads a picture of this size at: its own shape with both sides a
 *  multiple of a cell (`patch` x `merge` pixels, at least one cell), enlarged to `minPixels` if that fits and shrunk
 *  until it takes at most `maxTokens` image tokens. */
export function fitDeepSeekSize(width: number, height: number, shape: DeepSeekPictureShape): [number, number] {
    const cell = shape.patch * shape.merge;
    const snap = (scale: number): [number, number] => [Math.max(cell, Math.round(width * scale / cell) * cell),
        Math.max(cell, Math.round(height * scale / cell) * cell)];
    let scale = width * height < shape.minPixels ? Math.sqrt(shape.minPixels / (width * height)) : 1;
    let size = snap(scale);
    while (shape.maxTokens && getDeepSeekSpanLength(...size, shape) > shape.maxTokens
        && (size[0] > cell || size[1] > cell)) {
        scale *= 0.95;
        size = snap(scale);
    }
    return size;
}

/** Formats the picture file of a DeepSeek V4.1 request (`DSI1`, which the engine's ds4_images.hpp reads): int32
 *  count, then for each picture int64 start (its first image token's position in the prompt), int32 width, int32
 *  height and its RGB bytes, all little-endian. */
export function formatDeepSeekPictureFile(pictures: readonly (RgbPicture & { start: number })[]): Buffer {
    const head = Buffer.alloc(8);
    head.write('DSI1', 'latin1');
    head.writeInt32LE(pictures.length, 4);
    return Buffer.concat([head, ...pictures.flatMap(p => {
        const fields = Buffer.alloc(16);
        fields.writeBigInt64LE(BigInt(p.start));
        fields.writeInt32LE(p.width, 8);
        fields.writeInt32LE(p.height, 12);
        return [fields, p.rgb];
    })]);
}

/** Gets a copy of `value` with `from` replaced in every text in it, also in the names of fields. */
function replaceInTexts(value: unknown, from: string, to: string): unknown {
    if (typeof value === 'string')
        return value.replaceAll(from, to);
    if (Array.isArray(value))
        return value.map(v => replaceInTexts(v, from, to));
    return value && typeof value === 'object' ? Object.fromEntries(Object.entries(value)
        .map(([name, v]) => [name.replaceAll(from, to), replaceInTexts(v, from, to)])) : value;
}

/** Gets a picture's format; throws a RangeError for one Strataq does not read. */
function requireFormat(bytes: Buffer): PictureFormat {
    const format = getPictureFormat(bytes);
    if (!format)
        throw new RangeError('The picture is not in a format Strataq reads: JPEG, PNG, GIF, BMP, WebP, TIFF or AVIF.');
    return format;
}

/** Runs `use` on a sharp pipeline that decodes the picture's first frame upright, with any transparency over white.
 *  A decoder's error becomes a RangeError. */
async function decode<T>(bytes: Buffer, use: (pipeline: ReturnType<typeof sharp>) => Promise<T>): Promise<T> {
    try {
        return await use(sharp(bytes, { limitInputPixels: MAX_PICTURE_PIXELS }).autoOrient()
            .flatten({ background: '#ffffff' }));
    } catch (e) {
        throw new RangeError(`The picture could not be read (${(e as Error).message}).`);
    }
}

/** Gets the bytes of a base64 data: URL. */
function readDataUrl(url: string): Buffer {
    const comma = url.indexOf(',');
    if (comma < 0 || !/;base64$/i.test(url.slice(0, comma)))
        throw new RangeError('A picture\'s data: URL must hold base64 data (data:image/png;base64,...).');
    if ((url.length - comma) * 3 / 4 > MAX_PICTURE_BYTES)
        throw makeTooBigError();
    return Buffer.from(url.slice(comma + 1), 'base64');
}

/** Downloads a picture URL, up to MAX_PICTURE_BYTES. */
async function download(url: string, signal?: AbortSignal): Promise<Buffer> {
    const timeout = AbortSignal.timeout(DOWNLOAD_TIMEOUT_S * 1000);
    const chunks: Uint8Array[] = [];
    let size = 0;
    try {
        const res = await fetch(url, { signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
            headers: { 'User-Agent': 'strataq' } });
        if (!res.ok)
            throw new Error(`${res.status} ${res.statusText}`);
        if (Number(res.headers.get('content-length')) > MAX_PICTURE_BYTES) {
            await res.body?.cancel();
            throw makeTooBigError();
        }
        const reader = res.body!.getReader();
        for (let chunk; !(chunk = await reader.read()).done;) {
            size += chunk.value.length;
            if (size > MAX_PICTURE_BYTES) {
                await reader.cancel();
                throw makeTooBigError();
            }
            chunks.push(chunk.value);
        }
    } catch (e) {
        signal?.throwIfAborted();
        throw e instanceof RangeError ? e
            : new RangeError(`The picture at ${url} could not be downloaded (${(e as Error).message}).`);
    }
    return Buffer.concat(chunks);
}

/** Reads a picture file on this computer. */
async function readLocalFile(source: string): Promise<Buffer> {
    let file = source;
    if (/^file:\/\/[a-z]:/i.test(source))
        file = source.slice(7);         // a client's spelling of file:///C:/...
    else if (source.startsWith('file:'))
        file = getFilePath(source);
    // Windows connects to the computer that a \\host\share path names, signing in as the reader, at the first look
    if (/^[\\/]{2}|^\\\?\?\\/.test(file))
        throw new RangeError('A picture file must be on this computer: network paths are not read.');
    if (!path.isAbsolute(file))
        throw new RangeError('A picture must be a data: URL, an http(s) URL or the full path of a file on this '
            + 'computer.');
    const info = await stat(file).catch(() => undefined);
    if (!info?.isFile())
        throw new RangeError(`There is no picture file ${file}.`);
    if (info.size > MAX_PICTURE_BYTES)
        throw makeTooBigError();
    try {
        const bytes = await readFile(file);
        if (bytes.length > MAX_PICTURE_BYTES)
            throw makeTooBigError();
        return bytes;
    } catch (error) {
        throw error instanceof RangeError ? error
            : new RangeError(`The picture file ${file} could not be read (${(error as Error).message}).`);
    }

    /** Gets the path of a file: URL; throws a RangeError for one that names another computer. */
    function getFilePath(url: string) {
        try {
            return fileURLToPath(url);
        } catch {
            throw new RangeError('A picture file must be on this computer: network paths are not read.');
        }
    }
}

/** Gets the error for a picture over MAX_PICTURE_BYTES. */
function makeTooBigError() {
    return new RangeError(`The picture is larger than ${MAX_PICTURE_BYTES >> 20} MiB.`);
}

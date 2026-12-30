import { concatBytes } from './store-files.js';

const encoder = new TextEncoder();
const decoder = new TextDecoder();

/** Encodes text as UTF-8. */
export function encodeText(text: string): Uint8Array<ArrayBuffer> {
    return encoder.encode(text);
}

/** Decodes UTF-8 text. */
export function decodeText(bytes: Uint8Array): string {
    return decoder.decode(bytes);
}

/** Compresses `text` with gzip where the platform can (React Native can't), or else just encodes
 *  it. */
export async function gzip(text: string): Promise<Uint8Array> {
    const bytes = encodeText(text);
    return typeof CompressionStream === 'undefined' ? bytes : pipe(bytes, new CompressionStream('gzip'));
}

/** Reverses `gzip`. */
export async function gunzip(bytes: Uint8Array): Promise<string> {
    const isGzip = bytes[0] === 0x1f && bytes[1] === 0x8b;
    return decodeText(isGzip ? await pipe(bytes.slice(), new DecompressionStream('gzip')) : bytes);
}

/** Decodes a base64 data URL, giving `undefined` if `url` isn't one. */
export function decodeDataUrl(url: string): { type: string; bytes: Uint8Array } | undefined {
    const match = /^data:([\w.+/-]+);base64,/.exec(url);
    return match
        ? { type: match[1], bytes: decodeBase64(url.slice(match[0].length)) }
        : undefined;
}

export function decodeBase64(text: string): Uint8Array<ArrayBuffer> {
    return Uint8Array.from(atob(text), c => c.charCodeAt(0));
}

/** Makes a base64 data URL. */
export function encodeDataUrl(type: string, bytes: Uint8Array): string {
    let binary = '';
    for (let i = 0; i < bytes.length; i += 0x8000) {
        binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    }
    return `data:${type};base64,${btoa(binary)}`;
}

/** Hashes `text` into `length` (up to 20) letters and digits, to tell texts apart by name. It isn't
 *  secure, unlike `crypto.subtle`, which web pages have only over HTTPS. */
export function hashText(text: string, length = 20): string {
    return (hash53(text, 0) + hash53(text, 1)).slice(0, length);
}

/** The `cyrb53` hash, in 10 or 11 base-36 digits padded to 11. */
function hash53(text: string, seed: number): string {
    let a = 0xdeadbeef ^ seed;
    let b = 0x41c6ce57 ^ seed;
    for (let i = 0; i < text.length; i++) {
        const code = text.charCodeAt(i);
        a = Math.imul(a ^ code, 2654435761);
        b = Math.imul(b ^ code, 1597334677);
    }
    a = Math.imul(a ^ (a >>> 16), 2246822507) ^ Math.imul(b ^ (b >>> 13), 3266489909);
    b = Math.imul(b ^ (b >>> 16), 2246822507) ^ Math.imul(a ^ (a >>> 13), 3266489909);
    // The first digits vary least, so they go last
    return [...(4294967296 * (2097151 & b) + (a >>> 0)).toString(36).padStart(11, '0')].reverse().join('');
}

async function pipe(
    bytes: Uint8Array<ArrayBuffer>,
    stream: CompressionStream | DecompressionStream,
): Promise<Uint8Array> {
    const writer = stream.writable.getWriter();
    const written = writer.write(bytes).then(() => writer.close());
    const chunks: Uint8Array[] = [];
    const reader = stream.readable.getReader();
    const reading = (async () => {
        for (let item = await reader.read(); !item.done; item = await reader.read()) {
            chunks.push(item.value);
        }
    })();
    await Promise.all([written, reading]);
    return concatBytes(chunks);
}

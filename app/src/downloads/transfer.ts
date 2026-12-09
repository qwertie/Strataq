/**
 *  Downloading one file over HTTP so that it survives a lost connection and a restart: the bytes go into
 *  `<file>.part`, a later try continues from its end with a range request, and a dropped connection is tried again
 *  for as long as it takes, with growing waits. A Hugging Face token goes only to Hugging Face's own servers.
 */
import { createHash, type Hash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { open, rename, rm, stat } from 'node:fs/promises';

/** One run of bytes of a file on a server, which a download writes in order after the previous ones. */
export interface ByteRange {
    url: string;
    /** Where the run starts in the server's file. */
    start: number;
    length: number;
}

/** What a download reports while it runs, besides its bytes. */
export interface TransferEvents {
    /** Gets the number of bytes of the file written so far (the `.part` file's size), now and then. */
    onProgress(doneBytes: number): void;
    /** Gets why the download waits before trying again (`undefined` once it runs again). */
    onWaiting(message: string | undefined): void;
}

/** A failure that trying again would not mend (a missing file, a refused token, a damaged download). */
export class TransferError extends Error {}

/** Longest wait between two tries after a lost connection, in milliseconds. */
const MAX_RETRY_WAIT = 60_000;

/** Number of tries of retryRequest, and its first wait between two tries in milliseconds, which doubles each time. */
const REQUEST_TRIES = 5;
const REQUEST_RETRY_WAIT = 2000;

/** Time without a byte after which a connection counts as lost and is opened again, in milliseconds. */
const STALL_TIME = 60_000;

/** Downloads `ranges` into `file`, after `head` (bytes made here, such as a file header), and checks the result
 *  against `sha256` if given. Continues a `.part` file left by an earlier try. Throws an AbortError when `signal`
 *  aborts, and a TransferError for a failure that trying again would not mend; waits and tries again after any
 *  other. */
export async function downloadRanges(file: string, ranges: readonly ByteRange[], events: TransferEvents,
    signal: AbortSignal, { head = Buffer.alloc(0), sha256 }: { head?: Buffer; sha256?: string } = {}): Promise<void> {
    const total = head.length + ranges.reduce((sum, r) => sum + r.length, 0);
    const part = `${file}.part`;
    const hash = { hash: createHash('sha256'), bytes: 0 };
    await retryTransfer(() => writeMissingBytes(part, total, head, ranges, hash, events, signal), events, signal,
        () => hash.bytes);
    signal.throwIfAborted();
    if (sha256 && hash.hash.digest('hex') !== sha256) {
        await rm(part, { force: true });
        throw new TransferError(`${file} arrived damaged (its SHA-256 does not match); download it again.`);
    }
    await rename(part, file);
}

/** Retries network work for the queue, including the small reads that plan a tensor download. */
export async function retryTransfer<T>(work: () => Promise<T>, events: TransferEvents, signal: AbortSignal,
    getProgress = () => 0): Promise<T> {
    let failures = 0;
    for (;;) {
        signal.throwIfAborted();
        const before = getProgress();
        try {
            return await work();
        } catch (e) {
            if (signal.aborted || e instanceof TransferError)
                throw e;
            if (getProgress() > before)
                failures = 0;
            const wait = Math.min(MAX_RETRY_WAIT, 1000 * 2 ** failures++);
            events.onWaiting(`${(e as Error).message} Trying again in ${Math.round(wait / 1000)} s.`);
            await waitFor(wait, signal);
            events.onWaiting(undefined);
        }
    }
}

/** Calls `attempt` again after a failure, up to REQUEST_TRIES tries in all with growing waits, unless it fails with a
 *  TransferError (makeHttpError): AMD's, NVIDIA's and Hugging Face's servers sometimes drop connections. For requests
 *  outside the download queue, whose downloads retryTransfer tries for as long as it takes. */
export async function retryRequest<T>(attempt: () => Promise<T>): Promise<T> {
    for (let tries = 1; ; tries++) {
        try {
            return await attempt();
        } catch (e) {
            if (e instanceof TransferError || tries === REQUEST_TRIES)
                throw e;
            await new Promise(resolve => setTimeout(resolve, REQUEST_RETRY_WAIT * 2 ** (tries - 1)));
        }
    }
}

/** Makes the error for an HTTP answer of `status` that is not the one asked for, which `message` describes: an Error
 *  for a server's failure (5xx), a timeout or too many requests, which may pass, else a TransferError. */
export function makeHttpError(status: number, message: string): Error {
    return status >= 500 || status === 408 || status === 429 ? new Error(message) : new TransferError(message);
}

/** Reads a text file, retrying temporary failures and naming `what` (default: the URL) in errors. */
export function fetchText(url: string, options: { what?: string; headers?: Record<string, string> } = {})
    : Promise<string> {
    return fetchResponse(url, response => response.text(), options);
}

/** Reads a JSON file, retrying temporary failures including incomplete JSON responses. */
export function fetchJson<T = unknown>(url: string, options: { what?: string; headers?: Record<string, string> } = {})
    : Promise<T> {
    return fetchResponse(url, response => response.json(), options);
}

/** Reads and converts a response inside the same retry so a broken response body can be fetched again. */
async function fetchResponse<T>(url: string, read: (response: Response) => Promise<T>,
    { what = url, headers }: { what?: string; headers?: Record<string, string> }): Promise<T> {
    return retryRequest(async () => {
        const response = await fetch(url, { headers }).catch((e: Error) => {
            // fetch says only "fetch failed"; its cause says why ("getaddrinfo ENOTFOUND api.github.com")
            throw new Error(`${what} could not be read: ${e.cause instanceof Error ? e.cause.message : e.message}.`);
        });
        if (!response.ok)
            throw makeHttpError(response.status, `${what} could not be read (${response.status}).`);
        return read(response);
    });
}

/** Gets the URL of a file of a Hugging Face repository at a commit, on Hugging Face or the mirror that `HF_ENDPOINT`
 *  names (as Hugging Face's own tools take it). */
export function getHuggingFaceUrl(repo: string, revision: string, filePath: string): string {
    const endpoint = (process.env.HF_ENDPOINT || 'https://huggingface.co').replace(/\/+$/, '');
    return `${endpoint}/${repo}/resolve/${revision}/${filePath.split('/').map(encodeURIComponent).join('/')}`;
}

/** Reads `length` bytes from `start` of the file at `url`, or the whole file if `length` is absent (a small read: a
 *  header or an index). */
export async function fetchBytes(url: string, start = 0, length?: number, signal?: AbortSignal): Promise<Buffer> {
    const timeout = AbortSignal.timeout(STALL_TIME);
    const response = await openRange(url, start, length === undefined ? undefined : start + length - 1,
        signal ? AbortSignal.any([signal, timeout]) : timeout);
    const bytes = Buffer.from(await response.arrayBuffer());
    if (length !== undefined && bytes.length !== length)
        throw new Error(`${url} gave ${bytes.length} bytes where ${length} were asked for.`);
    return bytes;
}

/** Writes the bytes of `head` and `ranges` that the `.part` file lacks, keeping `hash` up to date with the file's
 *  bytes; `total` is their full size. Throws if a connection ends early. */
async function writeMissingBytes(part: string, total: number, head: Buffer, ranges: readonly ByteRange[],
    hash: { hash: Hash; bytes: number }, events: TransferEvents, signal: AbortSignal): Promise<void> {
    let size = (await stat(part).catch(() => undefined))?.size ?? 0;
    if (size > total) {
        await rm(part);
        size = 0;
    }
    if (hash.bytes !== size)
        await rehash(part, size, hash);
    const output = await open(part, 'a');
    try {
        const write = async (bytes: Uint8Array) => {
            for (let offset = 0; offset < bytes.length;) {
                signal.throwIfAborted();
                const { bytesWritten } = await output.write(bytes.subarray(offset));
                hash.hash.update(bytes.subarray(offset, offset + bytesWritten));
                size = hash.bytes += bytesWritten;
                offset += bytesWritten;
            }
        };
        if (size < head.length)
            await write(head.subarray(size));
        let rangeStart = head.length;
        for (const range of ranges) {
            const skip = size - rangeStart;
            rangeStart += range.length;
            if (skip >= range.length)
                continue;
            for await (const chunk of streamRange(range.url, range.start + skip, range.start + range.length - 1,
                signal)) {
                await write(chunk);
                events.onProgress(size);
            }
            if (size !== rangeStart)
                throw new Error('The connection closed early.');
        }
    } finally {
        await output.close();
    }
}

/** Starts `hash` over with the first `size` bytes of `file`. */
async function rehash(file: string, size: number, hash: { hash: Hash; bytes: number }) {
    hash.hash = createHash('sha256');
    hash.bytes = 0;
    if (!size)
        return;
    for await (const chunk of createReadStream(file, { end: size - 1 }) as AsyncIterable<Buffer>)
        hash.hash.update(chunk);
    hash.bytes = size;
}

/** Gets the bytes from `start` to `end` (inclusive) of the file at `url` as they arrive. A connection that sends
 *  nothing for STALL_TIME is closed, which ends the bytes early. */
async function* streamRange(url: string, start: number, end: number, signal: AbortSignal)
    : AsyncGenerator<Uint8Array> {
    const stall = new AbortController();
    let timer = setTimeout(() => stall.abort(), STALL_TIME);
    const both = AbortSignal.any([signal, stall.signal]);
    try {
        const reader = (await openRange(url, start, end, both)).body!.getReader();
        for (let read = await reader.read(); !read.done; read = await reader.read()) {
            clearTimeout(timer);
            timer = setTimeout(() => stall.abort(), STALL_TIME);
            yield read.value;
        }
    } catch (e) {
        if (stall.signal.aborted && !signal.aborted)
            throw new Error('The connection stopped sending.');
        throw e;
    } finally {
        clearTimeout(timer);
    }
}

/** Asks for the bytes from `start` to `end` (inclusive; the file's end if absent) of the file at `url`, following
 *  redirects by hand so that a Hugging Face token (`HF_TOKEN`) goes to Hugging Face's servers only. Throws a
 *  TransferError for an answer that asking again would not change. */
async function openRange(url: string, start: number, end?: number, signal?: AbortSignal): Promise<Response> {
    for (let redirects = 0; redirects < 10; redirects++) {
        const token = process.env.HF_TOKEN || process.env.HUGGING_FACE_HUB_TOKEN;
        const target = new URL(url);
        const isHuggingFace = target.protocol === 'https:' && /(^|\.)huggingface\.co$/.test(target.hostname);
        const response = await fetch(url, { signal, redirect: 'manual', headers: {
            Range: `bytes=${start}-${end ?? ''}`,
            ...token && isHuggingFace && { Authorization: `Bearer ${token}` } } });
        const location = response.headers.get('location');
        if (response.status >= 300 && response.status < 400 && location) {
            await response.body?.cancel();
            url = new URL(location, url).href;
            continue;
        }
        if (response.status === 200 && start === 0 && end === undefined)
            return response;
        if (response.status === 206 && response.headers.get('content-range')?.startsWith(`bytes ${start}-`))
            return response;
        await response.body?.cancel();
        const why = `${new URL(url).hostname} answered ${response.status} ${response.statusText}`;
        if (response.status === 401 || response.status === 403)
            throw new TransferError(`${why}: the files need a Hugging Face account that has accepted their terms; `
                + 'set HF_TOKEN to its token and start Strataq again.');
        if (response.status === 404 || response.status === 416 || response.status === 200)
            throw new TransferError(`${why} for ${url}.`);
        throw new Error(`${why}.`);
    }
    throw new TransferError(`${url} redirects too many times.`);
}

/** Waits `ms` milliseconds; throws an AbortError at once when `signal` aborts. */
function waitFor(ms: number, signal: AbortSignal): Promise<void> {
    signal.throwIfAborted();
    return new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
            signal.removeEventListener('abort', abort);
            resolve();
        }, ms);
        signal.addEventListener('abort', abort, { once: true });

        function abort() {
            clearTimeout(timer);
            reject(signal.reason);
        }
    });
}

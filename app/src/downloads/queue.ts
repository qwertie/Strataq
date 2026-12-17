/**
 *  The server's downloads: a queue, kept in a file so that it survives a restart, whose downloads run one at a
 *  time in the order they were asked for. A download that loses its connection waits and goes on by itself.
 */
import { execFile } from 'node:child_process';
import { mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { copyFile, link, mkdir, readdir, rename, rm, stat, statfs } from 'node:fs/promises';
import path from 'node:path';
import { promisify } from 'node:util';

import { type DownloadState, type TensorDownload } from '../base/downloads.ts';
import { formatBytes } from '../base/format.ts';
import { planTensorFile } from './tensor-file.ts';
import { downloadRanges, retryTransfer, TransferError } from './transfer.ts';
import { inflateZipData } from './zip.ts';

/** A download that downloadQueue.add takes: what to get and where. */
export interface NewDownload {
    title: string;
    /** The folder the files go in (shared pack files and add-ons may go in its parent; see `items`). */
    folder: string;
    items: DownloadItem[];
    /** The (first) model file of a pack, which the Models tab offers to configure once the download finishes. */
    modelFile?: string;
}

/** One file of a download: where it goes, and a file on the web or tensors of a release to make it from. A file to
 *  `unpack` is unpacked once all files of its download have arrived, and then deleted. */
export type DownloadItem = { file: string; unpack?: Unpacking } & ({ link: WebFile } | { tensors: TensorDownload });

/** How a downloaded file is unpacked: an archive with the system's tar (Windows' own reads zip archives too) into
 *  `folder`, all of it or the files that match `members` (tar wildcards) without their first `strip` folders; or the
 *  bytes of a file of a zip archive, compressed with deflate, into `inflateTo`, whose SHA-256 must be `sha256`. */
export type Unpacking = { folder: string; members?: string[]; strip?: number } | { inflateTo: string; sha256: string };

/** A file on the web, or a run of bytes of one. */
export interface WebFile {
    url: string;
    /** Where the bytes start in the file at `url`; 0 if absent. */
    start?: number;
    /** Size in bytes. */
    size: number;
    /** SHA-256 of the contents, in lowercase hex, if known. */
    sha256?: string;
    /** A name for the tensors the file holds, if files with other headers hold them too (DownloadFile.sameTensors). */
    sameTensors?: string;
}

/** A download as the queue's file keeps it, with the bytes it had when it last stopped, which a paused download
 *  goes on showing. */
type Job = NewDownload & Pick<DownloadState, 'id' | 'status' | 'message'> & { doneBytes?: number };

/** Time between two writes of the speed a download reports, in milliseconds. */
const SPEED_TIME = 2000;

/** The server's downloads, which run one at a time. */
export class DownloadQueue {
    /** The file that keeps the queue: a JSON array of Jobs. */
    private readonly file: string;
    private readonly jobs: Job[];
    /** The job that runs, and how to stop it. */
    private running?: { job: Job; stop: AbortController; doneBytes: number; speed?: number; settled?: Promise<void> };
    /** Prevents the queue from starting work after shutdown begins. */
    private closed = false;
    /** Counts removals whose partial files may still be open. */
    private removals = 0;
    /** The callers of whenFinished that wait, with the download each waits for. */
    private readonly waiters: { id: string; resolve(done: boolean): void }[] = [];
    /** Called after each successful download. */
    private readonly onDone?: () => void;

    /** Opens the queue kept in `file` and goes on with its downloads; calls `onDone` after each succeeds. */
    constructor(file: string, onDone?: () => void) {
        this.file = file;
        this.onDone = onDone;
        let jobs: Job[] = [];
        try {
            jobs = JSON.parse(readFileSync(file, 'utf8')) as Job[];
        } catch { /* no downloads yet */ }
        this.jobs = jobs;
        this.runNext();
    }

    /** Gets every download's state, oldest first. */
    getStates(): DownloadState[] {
        return this.jobs.map(job => {
            const run = this.running?.job === job ? this.running : undefined;
            const totalBytes = job.items.reduce((sum, item) => sum + getItemSize(item), 0);
            return { id: job.id, title: job.title, folder: job.folder, status: job.status, message: job.message,
                modelFile: job.modelFile, totalBytes, speed: run?.speed,
                doneBytes: job.status === 'done' ? totalBytes : run?.doneBytes ?? job.doneBytes ?? 0 };
        });
    }

    /** Adds a download at the end of the queue and starts it if nothing else is downloading. Returns its id. */
    add(download: NewDownload): string {
        const id = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
        this.jobs.push({ ...download, id, status: 'queued' });
        this.save();
        this.runNext();
        return id;
    }

    /** Waits until the download `id` has finished: true once it is done, false if it fails or is taken off the list.
     *  A paused download is waited for until it goes on and finishes. */
    whenFinished(id: string): Promise<boolean> {
        const status = this.jobs.find(j => j.id === id)?.status;
        return !status || status === 'done' || status === 'failed' ? Promise.resolve(status === 'done')
            : new Promise(resolve => this.waiters.push({ id, resolve }));
    }

    /** Stops a download for now; its bytes are kept for when it resumes. */
    pause(id: string): void {
        const job = this.getJob(id);
        if (job.status === 'done')
            return;
        job.status = 'paused';
        job.message = undefined;
        this.stopIfRunning(job);
        this.save();
    }

    /** Puts a paused or failed download back in the queue. */
    resume(id: string): void {
        const job = this.getJob(id);
        if (job.status !== 'paused' && job.status !== 'failed')
            return;
        job.status = 'queued';
        job.message = undefined;
        this.save();
        this.runNext();
    }

    /** Takes a download off the list; an unfinished one's partial files are deleted, finished files are kept. */
    async remove(id: string): Promise<void> {
        const job = this.getJob(id);
        this.removals++;
        try {
            const settled = this.running?.job === job ? this.running.settled : undefined;
            this.stopIfRunning(job);
            this.jobs.splice(this.jobs.indexOf(job), 1);
            this.save();
            this.notifyWaiters(id, false);
            await settled;
            if (job.status !== 'done')
                await Promise.all(job.items.map(item => rm(`${item.file}.part`, { force: true })));
        } finally {
            this.removals--;
            this.runNext();
        }
    }

    /** Stops the active download and waits for its files to close, keeping its bytes for the next start. */
    async close(): Promise<void> {
        this.closed = true;
        this.running?.stop.abort();
        await this.running?.settled;
    }

    /** Starts the oldest queued download if none runs. */
    private runNext() {
        if (this.running || this.closed || this.removals)
            return;
        // A download that ran when the server stopped goes on first
        const job = this.jobs.find(j => j.status === 'downloading' || j.status === 'waiting')
            ?? this.jobs.find(j => j.status === 'queued');
        if (!job)
            return;
        const run: DownloadQueue['running'] & {} = { job, stop: new AbortController(), doneBytes: job.doneBytes ?? 0 };
        this.running = run;
        job.status = 'downloading';
        run.settled = this.download(run).then(() => {
            if (run.stop.signal.aborted)
                return;
            job.status = 'done';
            job.message = undefined;
        }, (e: Error) => {
            if (run.stop.signal.aborted)
                return;
            job.status = 'failed';
            job.message = e.message;
        }).finally(() => {
            job.doneBytes = run.doneBytes;
            this.running = undefined;
            this.save();
            if (job.status === 'done')
                this.onDone?.();
            if (job.status === 'done' || job.status === 'failed')
                this.notifyWaiters(job.id, job.status === 'done');
            this.runNext();
        });
    }

    /** Downloads the files of the running job that are not on disk yet. */
    private async download(run: NonNullable<DownloadQueue['running']>) {
        const { job, stop } = run;
        await mkdir(job.folder, { recursive: true });
        // Try hard links before checking space; a fallback copy still needs room for the whole file.
        for (const item of job.items) {
            stop.signal.throwIfAborted();
            if (await isOnDisk(item))
                continue;
            const copy = 'link' in item ? await this.findCopy(item.file, item.link) : undefined;
            if (!copy)
                continue;
            await mkdir(path.dirname(item.file), { recursive: true });
            const part = `${item.file}.part`;
            await rm(part, { force: true });
            if (await link(copy, part).then(() => true, () => false))
                await rename(part, item.file);
        }
        await checkFreeSpace(job);
        let finished = 0;
        let sample = { time: Date.now(), bytes: 0 };
        for (const item of job.items) {
            stop.signal.throwIfAborted();
            const size = getItemSize(item);
            if (!await isOnDisk(item)) {
                await mkdir(path.dirname(item.file), { recursive: true });
                const events = {
                    onProgress: (bytes: number) => {
                        run.doneBytes = finished + Math.min(bytes, size);
                        const now = Date.now();
                        if (now - sample.time >= SPEED_TIME) {
                            run.speed = (run.doneBytes - sample.bytes) * 1000 / (now - sample.time);
                            sample = { time: now, bytes: run.doneBytes };
                        }
                    },
                    onWaiting: (message: string | undefined) => {
                        job.status = message ? 'waiting' : 'downloading';
                        job.message = message;
                        run.speed = undefined;
                    },
                };
                const copy = 'link' in item ? await this.findCopy(item.file, item.link) : undefined;
                if (copy) {
                    await copyFile(copy, `${item.file}.part`);
                    await rename(`${item.file}.part`, item.file);
                } else if ('link' in item) {
                    await downloadRanges(item.file, [{ url: item.link.url, start: item.link.start ?? 0, length: size }],
                        events, stop.signal, { sha256: item.link.sha256 });
                } else {
                    const { head, ranges } = await retryTransfer(() => planTensorFile(item.tensors, stop.signal),
                        events, stop.signal);
                    await downloadRanges(item.file, ranges, events, stop.signal, { head });
                }
            }
            finished += size;
            run.doneBytes = finished;
        }
        for (const item of job.items) {
            stop.signal.throwIfAborted();
            if (!item.unpack)
                continue;
            if ('folder' in item.unpack) {
                await unpackArchive(item.file, item.unpack.folder, item.unpack.members, item.unpack.strip);
            } else {
                await inflateZipData(item.file, item.unpack.inflateTo, item.unpack.sha256);
            }
            await rm(item.file);
        }
    }

    /** Finds a file that an earlier download put on disk, which a file of another download (`file`, from `web`) can
     *  be made from without downloading it: one with the same contents (ISTA-DASLab's Qwen3.8 packs share their
     *  second file under different names), or one of the same size and tensors (`sameTensors`). Returns undefined if
     *  there is none. */
    private async findCopy(file: string, web: WebFile): Promise<string | undefined> {
        for (const other of this.jobs.flatMap(j => j.items)) {
            if ('link' in other && other.file !== file && (isSame(other.link, 'sha256')
                || (isSame(other.link, 'sameTensors') && other.link.size === web.size)) && await isOnDisk(other))
                return other.file;
        }
        return undefined;

        function isSame(link: WebFile, key: 'sha256' | 'sameTensors') {
            return web[key] !== undefined && link[key] === web[key];
        }
    }

    /** Gets the download called `id`; throws a RangeError if there is none. */
    private getJob(id: string): Job {
        const job = this.jobs.find(j => j.id === id);
        if (!job)
            throw new RangeError(`There is no download "${id}".`);
        return job;
    }

    /** Tells the callers of whenFinished that wait for the download `id` whether it is `done`. */
    private notifyWaiters(id: string, done: boolean) {
        for (const waiter of this.waiters.filter(w => w.id === id)) {
            this.waiters.splice(this.waiters.indexOf(waiter), 1);
            waiter.resolve(done);
        }
    }

    /** Stops `job` if it is the one that runs. */
    private stopIfRunning(job: Job) {
        if (this.running?.job === job)
            this.running.stop.abort();
    }

    /** Writes the queue to its file. */
    private save() {
        try {
            mkdirSync(path.dirname(this.file), { recursive: true });
            writeFileSync(`${this.file}.tmp`, JSON.stringify(this.jobs, undefined, 1));
            renameSync(`${this.file}.tmp`, this.file);
        } catch (e) {
            console.error(`[strataq] Could not save the downloads in ${this.file}:`, e);
        }
    }
}

/** Gets the size of a download's file (for tensors, their data without the header). */
export function getItemSize(item: DownloadItem): number {
    return 'link' in item ? item.link.size : item.tensors.size;
}

/** Tells whether a download's file is on disk already, whole. */
async function isOnDisk(item: DownloadItem): Promise<boolean> {
    const size = (await stat(item.file).catch(() => undefined))?.size;
    return 'link' in item ? size === item.link.size : size !== undefined;
}

/** Throws a TransferError if the drive of a download's folder has less room than its missing bytes need. */
async function checkFreeSpace(job: Job) {
    let needed = 0;
    for (const item of job.items) {
        if (!await isOnDisk(item))
            needed += getItemSize(item) - ((await stat(`${item.file}.part`).catch(() => undefined))?.size ?? 0);
    }
    const disk = await statfs(job.folder);
    const free = disk.bavail * disk.bsize;
    if (free < needed)
        throw new TransferError(`The download needs ${formatBytes(needed)} free on the drive of ${job.folder}, `
            + `which has ${formatBytes(free)}.`);
}

/** Unpacks the archive `archive` into `folder` with the system's tar (Windows' own reads zip archives too): all of
 *  it, or the files that match `members` (tar wildcards) without their first `strip` folders. It unpacks into a
 *  hidden temporary folder beside `folder` (which the search for engines skips) and moves the files into `folder` only
 *  once all are unpacked, since the checks for downloaded engines and libraries take a file that is there as whole;
 *  an attempt removes what an interrupted one left there. */
export async function unpackArchive(archive: string, folder: string, members: readonly string[] = [], strip = 0)
    : Promise<void> {
    const temp = path.join(path.dirname(folder), `.${path.basename(folder)}.unpacking`);
    await rm(temp, { recursive: true, force: true });
    await mkdir(temp, { recursive: true });
    const windows = process.platform === 'win32';
    // GNU tar from Git for Windows, which may come first on the PATH, would take "C:" for another computer's name
    const tar = windows ? path.join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'tar.exe') : 'tar';
    // Windows' tar (bsdtar) takes every member as a pattern; GNU tar only with --wildcards
    await promisify(execFile)(tar, ['-xf', archive, '-C', temp, ...strip ? [`--strip-components=${strip}`] : [],
        ...members.length && !windows ? ['--wildcards'] : [], ...members], { windowsHide: true });
    await moveInto(temp, folder);
}

/** Moves the files and folders in `from` into the folder `to` (made if absent), replacing files of the same name,
 *  and removes `from`. A locked Windows file can stop a merge after earlier files moved; retrying unpacks again. */
async function moveInto(from: string, to: string) {
    if (!await stat(to).catch(() => undefined)) {
        await rename(from, to);
        return;
    }
    for (const entry of await readdir(from, { withFileTypes: true })) {
        const source = path.join(from, entry.name), target = path.join(to, entry.name);
        if (entry.isDirectory())
            await moveInto(source, target);
        else
            await rename(source, target);
    }
    await rm(from, { recursive: true, force: true });
}

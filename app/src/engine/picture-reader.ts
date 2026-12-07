import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createWriteStream, mkdirSync, type WriteStream } from 'node:fs';
import { readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { createInterface } from 'node:readline';

import { AsyncQueue } from '../base/async-queue.ts';

/** How to start one picture reader program. */
export interface PictureReaderCommand {
    exe: string;
    args: string[];
    env: NodeJS.ProcessEnv;
    /** True for a reader that runs on a GPU, for messages. */
    gpu: boolean;
}

/** A picture the reader has turned into rows. */
export interface EncodedPicture {
    /** A hash of the picture's bytes (16 hex digits), by which the engine's conversation cache knows the picture. */
    key: string;
    /** Prompt positions (`<|image_pad|>` tokens) the picture takes: one for each of its rows. */
    tokens: number;
    /** The reader's record of the rows (int32 'SVE1', rows, nx, ny, width, then the float rows), which a request's
     *  picture file holds one after another. */
    record: Buffer;
}

/** Seconds a reader may take to start (load its weights and warm up), and to read one picture. */
const START_TIMEOUT_S = 300, READ_TIMEOUT_S = 300;

/** Pictures whose rows are kept (about 10 MB each), so that a conversation that sends its pictures again with every
 *  turn has each read once. */
const KEPT_PICTURES = 64;

/** Lines of a reader's log kept for error messages. */
const LOG_TAIL_LINES = 12;

/**
 *  The picture reader `strata-vision` (engine/tools/vision: llama.cpp's mtmd library and the model's mmproj file),
 *  which turns a picture into the rows the Qwen engines read in place of its `<|image_pad|>` tokens. It is a
 *  separate program that keeps running: it prints `READY <width>`, then answers each `ENC <picture> <output>` line
 *  with `OK <rows> <nx> <ny> <ms>` (or `ERR <reason>`) once it has written the output file, and ends at `QUIT`.
 *  One picture is read at a time; the rows of recent pictures are kept in the work folder.
 */
export class PictureReader {
    /** Gets the width of each row: the text model's embedding size. */
    width = 0;
    /** Gets how the running reader was started: the first of `start`'s commands that started. */
    command: PictureReaderCommand;
    private process: ReaderProcess;
    private readonly folder: string;
    private readonly logFile?: string;
    /** The kept pictures' row counts and output files, by hash, least recently used first. */
    private readonly kept = new Map<string, { tokens: number; file: string }>();
    /** Ends when the reader has finished the pictures asked for so far. */
    private turn: Promise<unknown> = Promise.resolve();
    /** True once `stop` was called: pictures still waiting then fail instead of starting the reader again. */
    private stopped = false;

    private constructor(command: PictureReaderCommand, process: ReaderProcess, width: number, folder: string,
        logFile?: string) {
        this.command = command;
        this.process = process;
        this.width = width;
        this.folder = folder;
        this.logFile = logFile;
    }

    /** Starts the first of `commands` that starts (a GPU reader first, then the CPU reader to fall back on), in
     *  `folder` (a folder of its own, whose path has no spaces), appending its log to `logFile`. `note` gets a line
     *  for each reader that did not start before another was tried. Throws with every reader's reason if none
     *  starts. */
    static async start(commands: readonly PictureReaderCommand[], folder: string, logFile?: string,
        note: (line: string) => void = () => {}): Promise<PictureReader> {
        const reasons: string[] = [];
        for (const command of commands) {
            try {
                const { process, width } = await ReaderProcess.start(command, folder, logFile);
                return new PictureReader(command, process, width, folder, logFile);
            } catch (e) {
                reasons.push((e as Error).message);
                if (command !== commands.at(-1))
                    note(`${(e as Error).message} Trying the next picture reader.`);
            }
        }
        throw new Error(reasons.join('\n') || 'No picture reader was found.');
    }

    /** Turns a picture (a file the reader decodes: JPEG, PNG, BMP or GIF) into its rows, or gets those of the same
     *  picture read before. Throws a RangeError with the reader's reason if it cannot read the picture. */
    async encode(picture: Buffer): Promise<EncodedPicture> {
        const hash = createHash('sha256').update(picture).digest('hex').slice(0, 32);
        const work = this.turn.then(async () => {
            if (this.stopped)
                throw new Error('The picture reader is stopped.');
            const known = this.kept.get(hash);
            this.kept.delete(hash);
            const entry = known ?? await this.read(picture, hash);
            this.kept.set(hash, entry);
            for (const [old, { file }] of this.kept) {
                if (this.kept.size <= KEPT_PICTURES)
                    break;
                this.kept.delete(old);
                await rm(file, { force: true });
            }
            return { key: hash.slice(0, 16), tokens: entry.tokens, record: await readFile(entry.file) };
        });
        this.turn = work.catch(() => {});
        return work;
    }

    /** Stops the reader. */
    async stop() {
        this.stopped = true;
        await this.process.stop();
        await this.turn;
    }

    /** Has the reader write the rows of a picture to `<hash>.sve` in the work folder, starting it again first if it
     *  stopped (it is stopped when it takes too long). */
    private async read(picture: Buffer, hash: string) {
        if (!this.process.isRunning)
            ({ process: this.process, width: this.width } = await ReaderProcess.start(this.command, this.folder,
                this.logFile));
        // The names are relative to the reader's folder, so that the line has no spaces
        const input = `${hash}.img`, output = `${hash}.sve`;
        await writeFile(path.join(this.folder, input), picture);
        let reply: string;
        try {
            reply = await this.process.ask(`ENC ${input} ${output}`, READ_TIMEOUT_S);
        } finally {
            await rm(path.join(this.folder, input), { force: true });
        }
        const [word, rows] = reply.split(' ');
        if (word !== 'OK' || !(Number(rows) > 0))
            throw new RangeError(`The picture could not be read: ${word === 'ERR' ? reply.slice(4) : reply}`);
        return { tokens: Number(rows), file: path.join(this.folder, output) };
    }
}

/** One running picture reader program and the lines it prints. */
class ReaderProcess {
    private readonly child: ChildProcessWithoutNullStreams;
    private readonly lines = new AsyncQueue<string>();
    private readonly log?: WriteStream;
    /** The last lines of the reader's log, for error messages. */
    private readonly logTail: string[] = [];
    private readonly name: string;
    /** True once the program ended or could not be started (which emits no `exit`). */
    private ended = false;

    private constructor(command: PictureReaderCommand, folder: string, logFile?: string) {
        this.name = `The ${command.gpu ? 'GPU' : 'CPU'} picture reader (${path.basename(command.exe)})`;
        if (logFile) {
            mkdirSync(path.dirname(logFile), { recursive: true });
            this.log = createWriteStream(logFile, { flags: 'a' });
            this.log.on('error', () => {});
            this.log.write(`[strataq] ${new Date().toISOString()} picture reader started: ${command.exe} `
                + `${command.args.join(' ')}\n`);
        }
        this.child = spawn(command.exe, command.args, { cwd: folder, env: command.env, stdio: 'pipe',
            windowsHide: true });
        this.child.stdin.on('error', () => {});     // a write after exit is reported through the closed lines
        createInterface({ input: this.child.stderr, crlfDelay: Infinity }).on('line', line => {
            this.log?.write(line + '\n');
            this.logTail.push(line);
            if (this.logTail.length > LOG_TAIL_LINES)
                this.logTail.shift();
        });
        createInterface({ input: this.child.stdout, crlfDelay: Infinity }).on('line', line => this.lines.push(line));
        this.child.on('exit', code => {
            this.ended = true;
            this.log?.end(`[strataq] ${new Date().toISOString()} picture reader exited with code ${code}\n`);
            this.lines.close();
        });
        this.child.on('error', error => {
            this.ended = true;
            this.log?.end();
            this.logTail.push(error.message);
            this.lines.close();
        });
    }

    /** Starts a reader and waits for its READY line; throws with the reason if it says something else, ends or
     *  takes too long. */
    static async start(command: PictureReaderCommand, folder: string, logFile?: string) {
        const process = new ReaderProcess(command, folder, logFile);
        try {
            const line = await process.readLine(START_TIMEOUT_S);
            const width = Number(/^READY (\d+)$/.exec(line)?.[1]);
            if (!(width > 0))
                throw new Error(`${process.name} did not start: ${line.replace(/^ERR /, '')}`);
            return { process, width };
        } catch (error) {
            await process.stop();
            throw error;
        }
    }

    get isRunning() {
        return !this.ended && this.child.exitCode === null && this.child.signalCode === null;
    }

    /** Sends a line and gets the reply line. */
    async ask(line: string, timeoutS: number): Promise<string> {
        this.child.stdin.write(line + '\n');
        return this.readLine(timeoutS);
    }

    /** Asks the reader to end, and ends it if it has not after a few seconds. */
    async stop() {
        if (!this.isRunning)
            return;
        const exited = new Promise(resolve => this.child.once('exit', resolve));
        this.child.stdin.end('QUIT\n');
        const timer = setTimeout(() => this.child.kill(), 10_000);
        await exited;
        clearTimeout(timer);
    }

    /** Waits for the reader's next line. If it does not come within `timeoutS` seconds the reader is ended, so
     *  that it is started again for the next picture. */
    private async readLine(timeoutS: number): Promise<string> {
        let timer: NodeJS.Timeout | undefined;
        const line = await Promise.race([this.lines.next(), new Promise<'late'>(resolve => {
            timer = setTimeout(() => resolve('late'), timeoutS * 1000);
        })]).finally(() => clearTimeout(timer));
        if (line === 'late') {
            this.child.kill();
            throw new Error(`${this.name} said nothing for ${timeoutS} s.`);
        }
        if (line === undefined) {
            const code = this.child.exitCode;
            throw new Error(`${this.name} ended${code === null ? '' : ` with exit code ${code}`}.`
                + (this.logTail.length ? ` The end of its log:\n${this.logTail.join('\n')}` : ''));
        }
        return line;
    }
}

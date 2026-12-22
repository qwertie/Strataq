import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { EventEmitter } from 'node:events';
import { createWriteStream, mkdirSync, type WriteStream } from 'node:fs';
import path from 'node:path';
import { createInterface } from 'node:readline';
import { setTimeout as sleep } from 'node:timers/promises';

import { AsyncQueue } from '../base/async-queue.ts';
import { type DoneStats, type EngineStatus, type FinishReason, type MemoryReport,
    type RequestProgress } from '../base/engine-types.ts';
import { ProblemError, type Problem } from '../base/problems.ts';

/** How to start an engine program: its path, arguments (without `--serve`), folder and environment. */
export interface EngineCommand {
    exe: string;
    args: string[];
    cwd: string;
    env: NodeJS.ProcessEnv;
    /** File that receives the engine's standard error (its log), appended to. */
    logFile?: string;
    /** `hip` for a program built for AMD cards. */
    backend?: string;
}

/** An event of one generation: prompt-reading progress (from the engine's status, twice a second), a generated token
 *  (with its log probability if asked for), or the end. An engine error is thrown by the iterator instead. A request
 *  with `force=` (teacher forcing) also gets `hash`, a hash of the token's row of logits, to check bitwise equality. */
export type GenerationEvent =
    | { type: 'progress'; read: number; total: number; reused: number }
    | { type: 'token'; id: number }
    | { type: 'logprob'; logprob: number; top: [id: number, logprob: number][]; hash?: string }
    | { type: 'done'; stats: DoneStats };

/** A line from an engine (docs/contracts/protocol.md), or `progress`, which the client takes from `status`. */
interface EngineMessage {
    status?: EngineStatus;
    ready?: { maxContext: number; info: Record<string, number | string | boolean> };
    /** The command the line answers, which `done` or `error` ends. */
    id?: string;
    tokens?: number[];
    logprobs?: [logprob: number | null, ...top: [id: number, logprob: number][]][];
    hashes?: string[];
    done?: unknown;
    error?: string;
    progress?: RequestProgress;
}

/** The experts that requests routed to while an expert record ran (Engine.stopExpertRecord), as `layer:expert`, split
 *  by whether a GPU's pool held them, and how many experts the CPU computed meanwhile (each once a step). */
export interface ExpertRecord {
    gpu: string[];
    cpu: string[];
    cpuComputed: number;
}

/** How many of the experts listed for the GPUs and for the RAM's pool each one holds after Engine.placeExperts. */
export interface ExpertPlacement {
    gpu: number;
    gpuListed: number;
    ram: number;
    ramListed: number;
}

/** Options of one generation. `keys` are the engine's `key=value` request options (sampling and others; see
 *  docs/contracts/protocol.md), already in the engine's spelling. */
export interface GenerateOptions {
    maxNew: number;
    keys?: Record<string, string | number>;
    /** File of the pictures' embeddings. */
    pictureFile?: string;
    signal?: AbortSignal;
}

/** Options of Engine.start. */
export interface StartOptions {
    /** Seconds until an engine that is not ready is given up; default 900. */
    readyTimeoutS?: number;
    /** Gets what the engine says it is doing before it is ready (EngineStatus.doing). */
    onDoing?(doing: string | undefined): void;
    /** Ends the engine and the start when aborted. */
    signal?: AbortSignal;
}

/**
 *  A running engine program (`strata-qwen4`, `strata-ds41`) and its protocol (docs/contracts/protocol.md): commands of
 *  words on its standard input, each answered with JSON lines that name it, and a `status` line twice a second.
 *
 *  Emits `status` (an `EngineStatus`) for each of those, and `exit` (exit code) when the program ends.
 */
export class Engine extends EventEmitter {
    /** Gets facts about the engine for people, e.g. `engine` (its version) and `slots`. */
    info: Record<string, number | string | boolean> = {};
    /** Gets the per-conversation context the engine was started with. */
    maxContext = 0;
    /** Gets the latest status line; undefined after the engine exits. */
    status?: EngineStatus;
    /** The latest error: or fatal diagnostic, shown even if the engine keeps running. */
    problem?: Problem;
    /** Gets the last lines of the engine's log, for error messages. */
    readonly logTail: string[] = [];
    exitCode?: number | null;

    private readonly child: ChildProcessWithoutNullStreams;
    /** Why the program could not be started or stopped (the child process's 'error'), if that is how it ended. */
    private spawnError?: string;
    /** The answers to the commands that have not ended, by id. */
    private readonly answers = new Map<string, AsyncQueue<EngineMessage>>();
    private readonly log?: WriteStream;
    /** Opening lines of the engine's log (up to `STARTUP_HEAD_LINES`), kept for startup errors. */
    private readonly logHead: string[] = [];
    /** Total lines recorded from the engine's log, including any dropped from `logTail`. */
    private logLineCount = 0;
    /** Marked diagnostics kept apart from progress, with their original positions for startup excerpts. */
    private readonly logErrors: { index: number; line: string }[] = [];
    private nextId = 1;

    private constructor(command: EngineCommand) {
        super();
        if (command.logFile) {
            mkdirSync(path.dirname(command.logFile), { recursive: true });
            this.log = createWriteStream(command.logFile, { flags: 'a' });
            this.log.on('error', e => this.recordLogLine(`(cannot write the log file: ${e.message})`));
        }
        this.log?.write(`[strataq] ${new Date().toISOString()} engine started: ${command.exe} --serve `
            + `${command.args.join(' ')}\n`);
        // Ctrl+C must reach only the server, which then stops the engine with `quit`, so that the engine
        // can save its conversations (`save-on-shutdown`). On Linux, a terminal sends Ctrl+C's SIGINT to every
        // process of its foreground process group, and the engine, which has no handler for it, would end at once.
        // `detached` gives the engine a process group of its own. On Windows, `windowsHide` with piped input and
        // output already gives it a hidden console of its own, so Ctrl+C is isolated without detaching it.
        this.child = spawn(command.exe, ['--serve', ...command.args], {
            cwd: command.cwd, env: command.env, stdio: 'pipe', windowsHide: true,
            detached: process.platform !== 'win32',
        });
        this.child.stdin.on('error', () => {}); // a write after exit is reported through 'exit' instead
        createInterface({ input: this.child.stderr, crlfDelay: Infinity }).on('line', line => {
            this.log?.write(line + '\n');
            this.recordLogLine(line);
        });
        // 'close', not 'exit': by then the last lines of its error output, which say why it stopped, are read
        this.child.on('close', code => this.onExit(code));
        this.child.on('error', error => {
            this.recordLogLine(error.message);
            this.spawnError ??= error.message;
            this.onExit(null);
        });
    }

    /** Starts an engine and waits until it is ready. Throws with its startup log if it exits first, does not get
     *  ready in time or speaks an older protocol, and with the signal's reason if that aborts. */
    static async start(command: EngineCommand, options: StartOptions = {}): Promise<Engine> {
        const { readyTimeoutS = 900, onDoing, signal } = options;
        signal?.throwIfAborted();
        const engine = new Engine(command);
        const cleanUp = new AbortController();
        let failure: { error: unknown } | undefined;
        await new Promise<void>((resolve, reject) => {
            // The start fails once the program has ended, so that the next one finds its memory free
            const giveUp = (error: unknown) => {
                failure ??= { error };
                engine.child.kill();
            };
            const timer = setTimeout(() => giveUp(new Error(`The engine was not ready after ${readyTimeoutS} s.`)),
                readyTimeoutS * 1000);
            cleanUp.signal.addEventListener('abort', () => clearTimeout(timer));
            signal?.addEventListener('abort', () => giveUp(signal.reason), { signal: cleanUp.signal });
            engine.once('exit', () => reject(failure ? failure.error : new ProblemError({ log: engine.getStartupLog().split('\n'),
                message: engine.describeStop('The engine stopped while starting').message })));
            createInterface({ input: engine.child.stdout, crlfDelay: Infinity }).on('line', line => {
                if (!engine.isRunning || failure)
                    return;
                const message = parseMessage(line);
                if (!message) {
                    engine.log?.write(`[stdout] ${line}\n`);
                    if (!engine.maxContext && /^(READY|STATUS|INFO) /.test(line))
                        giveUp(new Error('This engine is too old for this version of Strataq.'));
                } else if (message.ready) {
                    ({ maxContext: engine.maxContext, info: engine.info } = message.ready);
                    resolve();
                } else {
                    engine.route(message);
                    if (!engine.maxContext)
                        onDoing?.(message.status?.doing);
                }
            });
        }).finally(() => cleanUp.abort());
        return engine;
    }

    get isRunning() {
        return this.exitCode === undefined;
    }

    /** Gets why the engine stopped, beginning with `what` ("The engine stopped while starting"): why it could not
     *  be started, the error it printed last (findEngineError), or else its exit code; with the end of its log as the
     *  details. */
    describeStop(what: string): Problem {
        const retained = this.logErrors.filter(entry => !this.maxContext || /\bfatal\b/i.test(entry.line));
        const log = [...retained.map(entry => entry.line), ...this.logTail];
        const error = this.spawnError ?? findEngineError(log, this.exitCode);
        return { message: error ? `${what}: ${error}` : `${what} (exit code ${this.exitCode}).`,
            log: this.logTail.slice(-LOG_SHOWN_LINES) };
    }

    /** Runs one generation of `tokens`, yielding its events. A preempted generation is resubmitted with the
     *  output so far appended to its prompt, so callers see one uninterrupted stream. Cancelling `signal` (or
     *  leaving the loop early) cancels the generation in the engine. */
    async *generate(tokens: readonly number[], options: GenerateOptions): AsyncGenerator<GenerationEvent> {
        const id = `r${this.nextId++}`;
        const queue = new AsyncQueue<EngineMessage>();
        const onAbort = () => this.write(`cancel ${id}`);
        options.signal?.throwIfAborted();
        let finished = false;
        try {
            if (!this.isRunning)
                throw new ProblemError(this.describeStop('The engine stopped'));
            this.answers.set(id, queue);
            options.signal?.addEventListener('abort', onAbort);
            const output: number[] = [];
            let total: LegStats | undefined;
            for (let prompt = tokens; ;) {
                this.write(this.formatRun(id, prompt, options.maxNew - output.length, options));
                if (options.signal?.aborted)
                    onAbort();
                const stats = yield* this.readEvents(queue, output);
                total = total ? addStats(total, stats) : stats;
                if (stats.finish !== 'preempted')
                    break;
                prompt = [...tokens, ...output];
            }
            finished = true;
            yield { type: 'done', stats: { ...total!, finish: total!.finish as FinishReason } };
        } finally {
            options.signal?.removeEventListener('abort', onAbort);
            if (!finished)
                onAbort();
            this.answers.delete(id);
        }
    }

    /** Gets the memory report: each memory's use, the live settings and the conversations held. During a long step
     *  of the model it is the one from before that step. */
    getMemory(): Promise<MemoryReport> {
        return this.ask('memory');
    }

    /** Changes live settings (`{ rows: 4 }`, by their names in the engine's list or an alias there) and gets the
     *  memory report after the change.
     *  Throws with the engine's reason if it refused, in which case nothing changed. */
    async changeSettings(values: Record<string, string | number>): Promise<MemoryReport> {
        const entries = Object.entries(values);
        if (entries.some(([name, value]) => !/^[a-z][a-z0-9_-]*$/.test(name)
            || (typeof value !== 'number' && typeof value !== 'string')
            || !/^[^\s=\x00-\x1f\x7f]+$/.test(String(value))))
            throw new RangeError('Live settings must have simple names and single-token values.');
        // (the change waits for the model's step, which can be a prompt chunk of many seconds)
        return this.ask('set', entries.map(([k, v]) => `${k}=${v}`), 600);
    }

    /** Gets the tokens of a conversation in the memory report, or undefined if the engine no longer holds it. */
    async getContext(id: string): Promise<number[] | undefined> {
        const contexts = await this.ask<Record<string, number[] | null>>('context', [`conversations=${id}`]);
        return contexts[id] ?? undefined;
    }

    /** Waits until the paged engines' expert pools hold every expert they can take now (those engines say `ready`
     *  before), and gets the seconds that took. */
    async waitForExperts(timeoutS = 1800): Promise<number> {
        const start = performance.now();
        while (!(await this.getMemory()).expertFill.loaded) {
            if (performance.now() - start > timeoutS * 1000)
                throw new Error(`The experts were still loading after ${timeoutS} s.`);
            await sleep(250);
        }
        return (performance.now() - start) / 1000;
    }

    /** Starts recording the experts that requests route to (paged engines; for checks by where experts run). */
    async startExpertRecord(): Promise<void> {
        await this.ask('record_experts', ['on']);
    }

    /** Ends the expert record and gets the experts it saw. */
    stopExpertRecord(): Promise<ExpertRecord> {
        return this.ask('record_experts', ['off']);
    }

    /** Pins experts (`layer:expert`, or `layer:*` for all of a layer's) in the GPUs' pools, the RAM's pool or
     *  both: each given list gets those experts, as many as fit, and no others, and the adaptive tier moves none
     *  of them. A pool without a list gets its usual experts back. Resolves once the pools hold them. */
    placeExperts(lists: { gpu?: string[]; ram?: string[] } = {}): Promise<ExpertPlacement> {
        return this.ask('place_experts', (['gpu', 'ram'] as const).filter(pool => lists[pool])
            .map(pool => `${pool}=${lists[pool]!.join(',')}`), 900);
    }

    /** Asks the engine to stop: running generations end, and an engine set to save conversations on shutdown
     *  writes them to the SSD. Kills it if it has not ended after the grace period. */
    async stop(graceS = this.info.save_on_shutdown ? 140 : 20): Promise<void> {
        if (!this.isRunning)
            return;
        const exited = new Promise(resolve => this.once('exit', resolve));
        this.write('quit');
        this.child.stdin.end();
        const timer = setTimeout(() => this.child.kill(), graceS * 1000);
        await exited;
        clearTimeout(timer);
    }

    /** Sends `<command> <id> <args>` and gets what it is `done` with. Throws the engine's reason if it refuses, or
     *  after `timeoutS` (a late answer is then discarded by its id). */
    private async ask<T>(command: string, args: string[] = [], timeoutS = 30): Promise<T> {
        const id = `c${this.nextId++}`;
        const queue = new AsyncQueue<EngineMessage>();
        if (!this.isRunning)
            throw new ProblemError(this.describeStop('The engine stopped'));
        this.answers.set(id, queue);
        const timer = setTimeout(() => queue.fail(new Error(`The engine did not answer "${command}" within `
            + `${timeoutS} s.`)), timeoutS * 1000);
        try {
            this.write([command, id, ...args].join(' '));
            for await (const { done, error } of queue) {
                if (error !== undefined)
                    throw new EngineRefusal(error);
                return done as T;
            }
            throw new Error('The engine stopped.');
        } finally {
            clearTimeout(timer);
            this.answers.delete(id);
        }
    }

    /** Reads one leg of a generation up to its end, yielding its events and appending its tokens to `output`; returns
     *  the leg's statistics. */
    private async *readEvents(queue: AsyncQueue<EngineMessage>, output: number[]): AsyncGenerator<GenerationEvent,
        LegStats> {
        for await (const { tokens = [], logprobs, hashes, progress, done, error } of queue) {
            if (error !== undefined)
                throw new EngineRefusal(error);
            if (done)
                return done as LegStats;
            if (progress)
                yield { type: 'progress', read: progress.read!, total: progress.total!, reused: progress.reused! };
            for (const [i, id] of tokens.entries()) {
                output.push(id);
                yield { type: 'token', id };
                if (logprobs) {
                    const [logprob, ...top] = logprobs[i];
                    yield { type: 'logprob', logprob: logprob ?? NaN, top, hash: hashes?.[i] };
                }
            }
        }
        throw new ProblemError(this.describeStop('The engine stopped'));
    }

    private formatRun(id: string, prompt: readonly number[], maxNew: number, options: GenerateOptions) {
        const args = { max_new: maxNew, ...options.keys, ...options.pictureFile && { pictures: options.pictureFile },
            tokens: prompt.join(',') };
        return ['generate', id, ...Object.entries(args).map(([k, v]) => `${k}=${v}`)].join(' ');
    }

    /** Takes a message from the engine: its status, or an answer for the command it names. */
    private route(message: EngineMessage) {
        if (message.id !== undefined) {
            this.answers.get(message.id)?.push(message);
        } else if (message.status) {
            this.status = message.status;
            for (const r of message.status.requests ?? [])
                if (r.state === 'reading' && r.total)
                    this.answers.get(r.id)?.push({ progress: r });
            this.emit('status', message.status);
        }
    }

    private write(line: string) {
        if (this.isRunning)
            this.child.stdin.write(line + '\n');
    }

    /** Stores a log line in memory for error messages (does not write to the log file). */
    private recordLogLine(line: string) {
        this.logLineCount++;
        if (this.logHead.length < STARTUP_HEAD_LINES)
            this.logHead.push(line);
        this.logTail.push(line);
        if (this.logTail.length > LOG_TAIL_LINES)
            this.logTail.shift();
        const message = findMarkedEngineError(line);
        if (message !== undefined) {
            this.logErrors.push({ index: this.logLineCount - 1, line });
            if (this.logErrors.length > LOG_TAIL_LINES)
                this.logErrors.shift();
            this.problem = { message, log: this.logTail.slice(-LOG_SHOWN_LINES) };
        }
    }

    /** Gets the startup log text for an early-exit error, keeping opening and closing lines with a middle
     *  ellipsis if the log is longer. */
    private getStartupLog(): string {
        const omitted = this.logLineCount - STARTUP_HEAD_LINES - STARTUP_TAIL_LINES;
        // Don't spend a line on an ellipsis to hide a single line; logTail holds every line up to that point
        if (omitted <= 1)
            return this.logTail.join('\n');
        const kept = new Map(this.logHead.map((line, index) => [index, line]));
        for (const { index, line } of this.logErrors)
            kept.set(index, line);
        this.logTail.slice(-STARTUP_TAIL_LINES).forEach((line, index) =>
            kept.set(this.logLineCount - STARTUP_TAIL_LINES + index, line));
        const lines: string[] = [];
        let previous = -1;
        for (const [index, line] of [...kept].sort(([a], [b]) => a - b)) {
            if (index > previous + 1)
                lines.push(`… (${index - previous - 1} lines omitted)`);
            lines.push(line);
            previous = index;
        }
        return lines.join('\n');
    }

    private onExit(code: number | null) {
        if (!this.isRunning)
            return;
        this.exitCode = code;
        this.status = undefined;
        this.log?.end(`[strataq] ${new Date().toISOString()} engine exited with code ${code}\n`);
        const error = new ProblemError(this.describeStop('The engine stopped'));
        for (const queue of this.answers.values())
            queue.fail(error);
        this.emit('exit', code);
    }
}

/** The engine refused a request or command; `message` is its reason. */
export class EngineRefusal extends Error {}

/** Statistics of one leg of a generation, whose `finish` may be `preempted`. */
type LegStats = Omit<DoneStats, 'finish'> & { finish: string };

/** Lines of the engine's log kept for error messages; must be at least
 *  `STARTUP_HEAD_LINES + STARTUP_TAIL_LINES + 1` so un-elided startup logs fit intact. */
const LOG_TAIL_LINES = 40;
/** Opening lines shown on startup failure (keeps CLI errors printed before usage text). */
const STARTUP_HEAD_LINES = 6;
/** Closing lines shown on startup failure. */
const STARTUP_TAIL_LINES = 6;
/** Lines of the engine's log an error shows as its details. */
const LOG_SHOWN_LINES = 20;

/**
 *  Finds the error that made an engine stop in the last lines of its log, `logTail`, without the name of the program
 *  that printed it, or undefined if it cannot tell. Prefer explicit error: or fatal diagnostics, whatever the exit
 *  code. Older engines left failures unmarked: for their exit codes 1 and 2, fall back to the last non-warning line.
 */
export function findEngineError(logTail: readonly string[], exitCode: number | null | undefined)
    : string | undefined {
    if (exitCode === 0)
        return undefined;
    const lines = exitCode === 1 || exitCode === 2 ? logTail
        : logTail;
    const marked = lines.map(findMarkedEngineError).findLast(message => message !== undefined);
    if (marked !== undefined)
        return marked;
    if (exitCode !== 1 && exitCode !== 2)
        return undefined;
    const line = lines.findLast(l => l.trim() && !/\b(warning|note):/i.test(l));
    return line === undefined ? undefined : stripEnginePrefix(line);
}

/** Recognizes explicit severity, without treating a warning that mentions an error as a new failure. */
function findMarkedEngineError(line: string): string | undefined {
    const marker = /\b(error:|fatal\b|warning:|note:)/i.exec(line);
    if (!marker || /^(warning|note):/i.test(marker[0]))
        return undefined;
    return stripEnginePrefix(stripEnginePrefix(line).replace(/^error:\s*/i, ''));
}

/** Removes an engine's name while preserving severity and the reason. */
function stripEnginePrefix(line: string): string {
    return line.trim().replace(/^(?:strata|ds4)[\w-]*(?: [\w-]+){0,2}: /, '');
}

/** Parses a line of the engine's output; undefined if it is not one of the protocol's. */
function parseMessage(line: string): EngineMessage | undefined {
    try {
        return line.startsWith('{') ? JSON.parse(line) : undefined;
    } catch {
        return undefined;
    }
}

/** Combines the statistics of a preempted leg and the leg that continued it. */
function addStats(a: LegStats, b: LegStats): LegStats {
    const add = (x?: number, y?: number) => (x === undefined && y === undefined ? undefined : (x ?? 0) + (y ?? 0));
    return {
        produced: a.produced + b.produced, promptTokens: a.promptTokens, promptMs: a.promptMs + b.promptMs,
        decodeMs: a.decodeMs + b.decodeMs, finish: b.finish, reused: a.reused,
        draftsAccepted: add(a.draftsAccepted, b.draftsAccepted), draftsOffered: add(a.draftsOffered, b.draftsOffered),
    };
}

import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { EventEmitter } from 'node:events';
import { createWriteStream, mkdirSync, type WriteStream } from 'node:fs';
import path from 'node:path';
import { createInterface } from 'node:readline';
import { setTimeout as sleep } from 'node:timers/promises';

import { AsyncQueue } from '../base/async-queue.ts';
import { type DoneStats, type EngineStats, type FinishReason, type HeldConversation,
    type MemoryReport } from '../base/engine-types.ts';
import { ProblemError, type Problem } from '../base/problems.ts';
import { parseConversationLine, parseMemoryReport } from './memory-report.ts';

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

/** An event of one generation: admission, prompt-reading progress, a generated token (with its log
 *  probability if asked for), or the end. An engine error is thrown by the iterator instead. A request with
 *  `force=` (teacher forcing) also gets `hash`, a hash of the token's row of logits, to check bitwise equality. */
export type GenerationEvent =
    | { type: 'started' }
    | { type: 'progress'; read: number; total: number; ms: number }
    | { type: 'token'; id: number }
    | { type: 'logprob'; logprob: number; top: [id: number, logprob: number][]; hash?: string }
    | { type: 'done'; stats: DoneStats };

/** The experts that requests routed to while an expert record ran (`EXPERT_RECORD stop`), as `layer:expert`, split
 *  by whether a GPU's pool held them, and how many experts the CPU computed meanwhile (each once a step; -1 from an
 *  engine that does not say). */
export interface ExpertRecord {
    gpu: string[];
    cpu: string[];
    cpuComputed: number;
}

/** How many of the experts listed for the GPUs and for the RAM's pool each one holds after `EXPERT_PLACE`. */
export interface ExpertPlacement {
    gpu: number;
    gpuListed: number;
    ram: number;
    ramListed: number;
}

/** Options of one generation. `keys` are the engine's `key=value` request options (sampling and others; see
 *  docs/contracts/requests.md), already in the engine's spelling. */
export interface GenerateOptions {
    maxNew: number;
    keys?: Record<string, string | number>;
    /** Picture embeddings file for `RUNI`. */
    pictureFile?: string;
    signal?: AbortSignal;
}

/**
 *  A running engine program (`strata-qwen4`, `strata-ds41`, `strata-q36`) and the line protocol on its standard
 *  input and output (docs/contracts/requests.md): `RUN` generations whose events come back prefixed with their
 *  request id, `ASK` commands whose replies are prefixed with their command id, and untagged `STATS` and `STATUS`
 *  lines.
 *
 *  Emits `stats` (an `EngineStats`) once a second on engines that report them, `line` for each untagged line it
 *  does not understand, and `exit` (exit code) when the program ends.
 */
export class Engine extends EventEmitter {
    /** Gets the `INFO key=value` facts the engine printed before `READY` (numbers where they parse). */
    readonly info: Record<string, number | string> = {};
    /** Gets the capability words of the `READY` line, e.g. `settings`, `memory`, `conversations`. */
    readonly caps = new Set<string>();
    /** Gets the per-conversation context the engine was started with (the `READY` line's number). */
    maxContext = 0;
    /** Gets the latest `STATS` line. */
    stats?: EngineStats;
    /** Gets the text of the engine's latest `STATUS` line, which says what it is loading (the experts after `READY`,
     *  say); undefined once it says it has finished, when it becomes ready, and after it exits. */
    status?: string;
    /** The latest error: or fatal diagnostic, shown even if the engine keeps running. */
    problem?: Problem;
    /** Gets the last lines of the engine's log, for error messages. */
    readonly logTail: string[] = [];
    exitCode?: number | null;

    private readonly child: ChildProcessWithoutNullStreams;
    /** Why the program could not be started or stopped (the child process's 'error'), if that is how it ended. */
    private spawnError?: string;
    private readonly requests = new Map<string, AsyncQueue<string>>();
    private readonly commands = new Map<string, AsyncQueue<string>>();
    private readonly log?: WriteStream;
    /** Opening lines of the engine's log (up to `STARTUP_HEAD_LINES`), kept for startup errors. */
    private readonly logHead: string[] = [];
    /** Total lines recorded from the engine's log, including any dropped from `logTail`. */
    private logLineCount = 0;
    /** Marked diagnostics kept apart from progress, with their original positions for startup excerpts. */
    private readonly logErrors: { index: number; line: string }[] = [];
    private nextId = 1;
    /** Limits generations in flight on engines that cannot queue requests themselves (`strata-q36`). */
    private readonly slots = new Semaphore(Infinity);

    private constructor(command: EngineCommand) {
        super();
        if (command.logFile) {
            mkdirSync(path.dirname(command.logFile), { recursive: true });
            this.log = createWriteStream(command.logFile, { flags: 'a' });
            this.log.on('error', e => this.recordLogLine(`(cannot write the log file: ${e.message})`));
        }
        this.log?.write(`[strataq] ${new Date().toISOString()} engine started: ${command.exe} --serve `
            + `${command.args.join(' ')}\n`);
        // Ctrl+C must reach only the server, which then stops the engine with STOP and QUIT, so that the engine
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

    /** Starts an engine and waits until it is ready. `onStatus` gets the text of each `STATUS` line before then
     *  (what the engine is loading). Throws with its startup log if it exits first or does not get ready within
     *  `readyTimeoutS` seconds. */
    static async start(command: EngineCommand, readyTimeoutS = 900,
        onStatus?: (status: string | undefined) => void): Promise<Engine> {
        const engine = new Engine(command);
        const lines = createInterface({ input: engine.child.stdout, crlfDelay: Infinity });
        await new Promise<void>((resolve, reject) => {
            const timer = setTimeout(() => {
                lines.off('line', onLine);
                engine.child.kill();
                reject(new Error(`The engine was not ready after ${readyTimeoutS} s.`));
            }, readyTimeoutS * 1000);
            const onEarlyExit = () => {
                clearTimeout(timer);
                reject(new ProblemError({ ...engine.describeStop('The engine stopped while starting'),
                    log: engine.getStartupLog().split('\n') }));
            };
            engine.once('exit', onEarlyExit);
            const onLine = (line: string) => {
                if (!engine.isRunning)
                    return;
                if (line.startsWith('INFO ')) {
                    for (const pair of line.slice(5).split(' ')) {
                        const [k, v = ''] = pair.split('=', 2);
                        engine.info[k] = v !== '' && Number.isFinite(Number(v)) ? Number(v) : v;
                    }
                } else if (engine.readStatus(line)) {
                    onStatus?.(engine.status);
                } else if (line.startsWith('READY')) {
                    const [, ctx, ...caps] = line.split(' ');
                    engine.maxContext = Number(ctx);
                    caps.forEach(c => engine.caps.add(c));
                    engine.status = undefined;   // (the start's status ends with it)
                    clearTimeout(timer);
                    engine.off('exit', onEarlyExit);
                    lines.off('line', onLine);
                    lines.on('line', l => engine.route(l));
                    resolve();
                } else {
                    engine.log?.write(`[stdout] ${line}\n`);
                }
            };
            lines.on('line', onLine);
        });
        if (!engine.caps.has('requests')) {
            await engine.stop();
            throw new Error('This engine is too old: it does not speak the request-ID protocol.');
        }
        if (!engine.info.request_queue)
            engine.slots.limit = Number(engine.info.request_capacity) || 1;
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
        const queue = new AsyncQueue<string>();
        const onAbort = () => this.write(`CANCEL ${id}`);
        options.signal?.throwIfAborted();
        await this.slots.acquire();
        let finished = false;
        try {
            options.signal?.throwIfAborted();
            if (!this.isRunning)
                throw new ProblemError(this.describeStop('The engine stopped'));
            this.requests.set(id, queue);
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
                this.write(`CANCEL ${id}`);
            this.requests.delete(id);
            this.slots.release();
        }
    }

    /** Gets the memory report: each memory's use, the live settings and the conversations held. */
    async getMemory(): Promise<MemoryReport> {
        return parseMemoryReport(await this.ask('GET_MEMORY_USE', 'END_MEMORY', 30));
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
        const pairs = entries.map(([k, v]) => `${k}=${v}`).join(' ');
        return parseMemoryReport(await this.ask(`CHANGE_SETTINGS ${pairs}`, 'END_MEMORY', 30));
    }

    /** Lists the conversations the engine holds, in VRAM or paused. */
    async listConversations(): Promise<HeldConversation[]> {
        const lines = await this.ask('LIST_CONVERSATIONS', 'END_CONVERSATIONS', 300);
        return lines.filter(l => l.startsWith('CONVERSATION ')).map(parseConversationLine);
    }

    /** Gets the tokens of the given conversations (`undefined` for one the engine no longer holds). */
    async getContextWindows(ids: string[]): Promise<Map<string, number[] | undefined>> {
        const out = new Map<string, number[] | undefined>();
        for (const line of await this.ask(`GET_CONTEXT_WINDOWS ${ids.join(' ')}`, 'END_CONTEXT_WINDOWS', 300)) {
            const [kind, id, n, list] = line.split(' ');
            if (kind === 'CONTEXT_WINDOW')
                out.set(id, n === 'gone' ? undefined : list ? list.split(',').map(Number) : []);
        }
        return out;
    }

    /** Waits until the paged engines' expert pools hold every expert they can take now (those engines say READY
     *  before), and gets the seconds that took. An engine whose memory report has no expert fill counts as loaded. */
    async waitForExperts(timeoutS = 1800): Promise<number> {
        const start = performance.now();
        while ((await this.getMemory()).expertFill?.loaded === false) {
            if (performance.now() - start > timeoutS * 1000)
                throw new Error(`The experts were still loading after ${timeoutS} s.`);
            await sleep(250);
        }
        return (performance.now() - start) / 1000;
    }

    /** Starts recording the experts that requests route to (paged engines; for checks by where experts run). */
    async startExpertRecord(): Promise<void> {
        await this.askLine('EXPERT_RECORD start', 'RECORDING', 30);
    }

    /** Ends the expert record and gets the experts it saw. */
    async stopExpertRecord(): Promise<ExpertRecord> {
        const words = (await this.askLine('EXPERT_RECORD stop', 'RECORDED', 30)).split(' ');
        const fields = new Map(words.slice(1).map(w => w.split('=', 2) as [string, string]));
        const list = (side: string) => (fields.get(side) ?? '').split(',').filter(Boolean);
        return { gpu: list('gpu'), cpu: list('cpu'), cpuComputed: Number(fields.get('cpu_computed') ?? -1) };
    }

    /** Pins experts (`layer:expert`, or `layer:*` for all of a layer's) in the GPUs' pools, the RAM's pool or
     *  both: each given list gets those experts, as many as fit, and no others, and the adaptive tier moves none
     *  of them. A pool without a list gets its usual experts back. Resolves once the pools hold them. */
    async placeExperts(lists: { gpu?: string[]; ram?: string[] } = {}): Promise<ExpertPlacement> {
        const words = (['gpu', 'ram'] as const).filter(pool => lists[pool])
            .map(pool => `${pool}=${lists[pool]!.join(',')}`);
        const reply = await this.askLine(`EXPERT_PLACE ${words.join(' ') || 'default'}`, 'PLACED', 900);
        const [gpu, gpuListed, ram, ramListed] = reply.split(' ').slice(1).map(Number);
        return { gpu, gpuListed, ram, ramListed };
    }

    /** Asks the engine to stop: running generations end, and an engine set to save conversations on shutdown
     *  writes them to the SSD. Kills it if it has not ended after the grace period. */
    async stop(graceS = this.info.save_on_shutdown ? 140 : 20): Promise<void> {
        if (!this.isRunning)
            return;
        const exited = new Promise(resolve => this.once('exit', resolve));
        this.write('STOP');
        this.write('QUIT');
        this.child.stdin.end();
        const timer = setTimeout(() => this.child.kill(), graceS * 1000);
        await exited;
        clearTimeout(timer);
    }

    /** Sends `ASK <id> <command>` and collects its reply lines up to the one starting with `end`, which is left
     *  out. */
    private async ask(command: string, end: string, timeoutS: number): Promise<string[]> {
        return (await this.askThrough(command, end, timeoutS)).slice(0, -1);
    }

    /** Sends a command whose reply is one line, and gets that line, which must start with `reply`. */
    private async askLine(command: string, reply: string, timeoutS: number): Promise<string> {
        const [line] = await this.askThrough(command, '', timeoutS);
        if (!line.startsWith(reply))
            throw new Error(`The engine answered ${command.split(' ')[0]} with "${line}".`);
        return line;
    }

    /** Sends `ASK <id> <command>` and collects its reply lines up to and including the one starting with `end`.
     *  Throws with the engine's reason on `ERR`, or after `timeoutS` (a late reply is then discarded by its id). */
    private async askThrough(command: string, end: string, timeoutS: number): Promise<string[]> {
        const id = `c${this.nextId++}`;
        const queue = new AsyncQueue<string>();
        this.commands.set(id, queue);
        const timer = setTimeout(() => queue.fail(new Error(`The engine did not answer ${command.split(' ')[0]} `
            + `within ${timeoutS} s.`)), timeoutS * 1000);
        try {
            this.write(`ASK ${id} ${command}`);
            const lines: string[] = [];
            for await (const line of queue) {
                if (line.startsWith('ERR'))
                    throw new EngineRefusal(line.slice(4));
                lines.push(line);
                if (line.startsWith(end))
                    return lines;
            }
            throw new Error('The engine stopped.');
        } finally {
            clearTimeout(timer);
            this.commands.delete(id);
        }
    }

    /** Reads one leg of a generation up to its DONE line, yielding its events and appending its tokens to
     *  `output`; returns the leg's statistics. */
    private async *readEvents(queue: AsyncQueue<string>, output: number[]): AsyncGenerator<GenerationEvent,
        LegStats> {
        for await (const line of queue) {
            const space = line.indexOf(' ');
            const kind = space < 0 ? line : line.slice(0, space), rest = space < 0 ? '' : line.slice(space + 1);
            if (kind === 'T') {
                output.push(Number(rest));
                yield { type: 'token', id: Number(rest) };
            } else if (kind === 'LP') {
                const [lp, ...fields] = rest.split(' ');
                const hash = fields.find(f => f.startsWith('h='));
                yield {
                    type: 'logprob', logprob: Number(lp), hash: hash?.slice(2),
                    top: fields.filter(f => f !== hash).map(t => t.split(':').map(Number) as [number, number]),
                };
            } else if (kind === 'PP') {
                const [read, total, ms] = rest.split(' ').map(Number);
                yield { type: 'progress', read, total, ms };
            } else if (kind === 'STARTED') {
                yield { type: 'started' };
            } else if (kind === 'DONE') {
                return parseDone(rest);
            } else if (kind === 'ERR') {
                throw new EngineRefusal(rest);
            }
        }
        throw new ProblemError(this.describeStop('The engine stopped'));
    }

    private formatRun(id: string, prompt: readonly number[], maxNew: number, options: GenerateOptions) {
        const keys = Object.entries(options.keys ?? {}).map(([k, v]) => `${k}=${v}`);
        const verb = options.pictureFile ? 'RUNI' : 'RUN';
        return [verb, id, maxNew, ...keys, ...(options.pictureFile ? [options.pictureFile] : []), prompt.join(',')]
            .join(' ');
    }

    /** Dispatches a line from the engine to the generation or command it belongs to. */
    private route(line: string) {
        if (line.startsWith('R ') || line.startsWith('C ')) {
            const space = line.indexOf(' ', 2);
            const id = line.slice(2, space < 0 ? undefined : space);
            const target = (line[0] === 'R' ? this.requests : this.commands).get(id);
            target?.push(space < 0 ? '' : line.slice(space + 1));
        } else if (line.startsWith('STATS ')) {
            try {
                this.stats = JSON.parse(line.slice(6));
                this.emit('stats', this.stats);
            } catch { /* a malformed line is skipped; the next comes in a second */ }
        } else if (!this.readStatus(line)) {
            this.emit('line', line);
        }
    }

    /** Keeps the text of a `STATUS` line in `status` (undefined for an empty one) and tells whether `line` was one. */
    private readStatus(line: string): boolean {
        if (line !== 'STATUS' && !line.startsWith('STATUS '))
            return false;
        this.status = this.isRunning ? line.slice(7) || undefined : undefined;
        return true;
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
        for (const queue of [...this.requests.values(), ...this.commands.values()])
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
        : logTail.filter(line => !/^error:\s+S?ERR\b/i.test(line));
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

/** Parses the rest of a `DONE` line: `<produced> <prompt_tokens> <prompt_ms> <decode_ms> <finish>
 *  [drafts_accepted drafts_offered reused ...] [key=value ...]`. */
function parseDone(rest: string): LegStats {
    const f = rest.split(' ');
    const positional = f.filter(x => !x.includes('='));
    const optional = (i: number) => (positional[i] === undefined ? undefined : Number(positional[i]));
    return {
        produced: Number(f[0]), promptTokens: Number(f[1]), promptMs: Number(f[2]), decodeMs: Number(f[3]),
        finish: f[4], draftsAccepted: optional(5), draftsOffered: optional(6), reused: optional(7),
    };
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

/** Limits how many callers hold a slot at once. */
class Semaphore {
    limit: number;
    private held = 0;
    private readonly waiting: (() => void)[] = [];

    constructor(limit: number) {
        this.limit = limit;
    }

    async acquire() {
        while (this.held >= this.limit)
            await new Promise<void>(resolve => this.waiting.push(resolve));
        this.held++;
    }

    release() {
        this.held--;
        this.waiting.shift()?.();
    }
}

/**
 *  Compares Strataq, Strata and llama.cpp on the same model files, prompts and settings (README.md has the method).
 *
 *      node --experimental-transform-types compare.ts [--run] [--only mistral/strataq,qwen4/llama.cpp]
 *          [--rounds 3] [--no-prose] [--models DIR] [--work DIR] [--strataq-engine DIR] [--port 8099]
 *
 *  Without --run it starts nothing: it says what each arm still needs and prints its command line. With --run it
 *  starts one server at a time and writes `results-<time>.json` beside this file after every start, so that a stopped
 *  run keeps what it measured. It stops before a start if another program holds much graphics memory or RAM, or the
 *  port. Ctrl+C ends the running server too.
 *
 *  A round starts every arm of a model once, in an order that rotates by one place a round. Each start is measured
 *  after a warm-up (a long text to read and an answer to it): one 512-token answer to each of the four standard
 *  prompts, then the reading of long prompts. Failed starts are kept in the results.
 */
import { execFileSync, spawn, type ChildProcess } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { accessSync, constants, mkdirSync, openSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { connect } from 'node:net';
import path from 'node:path';
import { createInterface } from 'node:readline';
import { setTimeout as sleep } from 'node:timers/promises';
import { parseArgs } from 'node:util';

import { startStayingAwake } from '../../../app/scripts/common/stay-awake.ts';
import { getLongPrompt, STANDARD_PROMPTS } from '../../../app/src/base/benchmarks.ts';
import { type MemoryReport } from '../../../app/src/base/engine-types.ts';
import { getArms, MODELS, REQUEST_KEYS, type Arm, type Places } from './arms.ts';
import { formatSpread, getRotated, measureAnswer, type Answer } from './measure.ts';

const CHECKOUT = path.resolve(import.meta.dirname, '../../..');
const ANSWER_TOKENS = 512;
/** Long prompts are answered this briefly: only their reading is measured. */
const SHORT_ANSWER_TOKENS = 16;
/** The words of the word lists. The standard benchmark's list of the same generator has 14,336 tokens. */
const LIST_WORDS = [3000, 10000];
/** Real text, which uses more of a model's experts than a word list (docs/ENGINE_NOTES_RTX_3000.md), from a fixed
 *  commit so that it never changes. */
const PROSE_SOURCE = 'dd6ecb895:docs/ENGINE_NOTES_QWEN.md';
/** Another real text, which every program reads before it is measured, so that its cards hold experts that
 *  such text uses. */
const WARMUP_SOURCE = 'dd6ecb895:docs/DEVELOPING.md';
/** What must be free before a start: less means that another program would share the hardware. */
const MOST_USED_GPU_MIB = 5120, LEAST_FREE_RAM_GIB = 34;
/** A model of 50 GB is read from the SSD before the first answer. */
const START_MINUTES = 20;
/** Marks the environment of every server started here, and so of the engine it starts, for findStarted. */
const RUN_ID = randomUUID();
/** Aborts on Ctrl+C: the running answer then fails, and measureStart ends its server. */
export const interrupt = new AbortController();

interface Test {
    name: string;
    prompt: string;
    maxTokens: number;
}

interface Start {
    arm: string;
    round: number;
    date: string;
    engineSha256: string;
    command: string[];
    config?: object;
    /** Seconds from the start of the program to its first answer. */
    loadSeconds?: number;
    answers: Record<string, Answer>;
    /** The most memory in use on each card and the least RAM free during the tests, all programs together. */
    gpuUsedMiB?: number[];
    ramFreeGiB?: number;
    error?: string;
}

async function main() {
    const { values: o } = parseArgs({ options: {
        'run': { type: 'boolean', default: false },
        'only': { type: 'string' },
        'rounds': { type: 'string', default: '3' },
        'no-prose': { type: 'boolean', default: false },
        'models': { type: 'string', default: '/var/lib/strataq/models' },
        'work': { type: 'string', default: path.join(CHECKOUT, '../bench-3way') },
        'strataq-engine': { type: 'string' },
        'port': { type: 'string', default: '8099' },
    } });
    // (full paths, because Strataq's server runs in another folder)
    const places: Places = { models: path.resolve(o.models), work: path.resolve(o.work), checkout: CHECKOUT,
        strataqEngine: o['strataq-engine'] && path.resolve(o['strataq-engine']), port: Number(o.port) };
    const only = o.only?.split(','), arms = getArms(places).filter(arm => !only || only.includes(getName(arm)));
    const unknown = only?.filter(name => !arms.some(arm => getName(arm) === name)) ?? [];
    if (unknown.length)
        throw new Error(`Unknown arms: ${unknown.join(', ')}`);

    const ready = arms.filter(reportArm);
    const busy = await findOtherUse(places.port);
    console.log(busy ? `\nThis PC is busy: ${busy}` : '\nThis PC is free.');
    if (!o.run) {
        console.log('Nothing was started. Add --run to measure.');
        return;
    }
    if (busy || ready.length < arms.length)
        throw new Error('Not started. Free the PC, and give the arms what they need or leave them out with --only.');

    for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP'] as const) {
        process.on(signal, () => {
            console.log('\nStopping, after the running server has ended...');
            interrupt.abort(new Error(`Stopped by ${signal}.`));
        });
    }
    const letSleep = startStayingAwake('Comparing Strataq, Strata and llama.cpp');
    try {
        await runRounds(arms, Number(o.rounds), getTests(!o['no-prose']), places);
    } finally {
        letSleep();
    }
}

/** Prints what `arm` needs and its command. Gets whether it can start. */
function reportArm(arm: Arm): boolean {
    const missing = [arm.engine, ...arm.needs].filter(file => !isReadable(file));
    console.log(`\n${missing.length ? 'NOT READY' : 'ready    '} ${getName(arm)}`);
    for (const file of missing)
        console.log(`    can't read ${file}`);
    console.log(`    ${arm.command.join(' ')}`);
    if (arm.config)
        console.log(`    model configuration: ${JSON.stringify(arm.config)}`);
    return !missing.length;
}

async function runRounds(arms: Arm[], rounds: number, tests: Test[], places: Places) {
    const starts: Start[] = [], pc = describePc();
    const time = new Date().toISOString().slice(0, 16).replace(':', '');
    const file = path.join(import.meta.dirname, `results-${time}.json`);
    try {
        // One model after the other, so that a round's arms find the same file in the system's file cache
        for (const model of MODELS) {
            for (let round = 0; round < rounds; round++) {
                for (const arm of getRotated(arms.filter(a => a.model === model), round)) {
                    const busy = await findOtherUse(places.port);
                    if (busy)
                        throw new Error(`Stopped, because this PC is busy: ${busy}`);
                    console.log(`\n${getName(arm)}, round ${round + 1} of ${rounds}`);
                    starts.push(await measureStart(arm, round, tests, places));
                    writeFileSync(file, JSON.stringify({ pc, tests, starts }, null, 1));
                    interrupt.signal.throwIfAborted();
                }
            }
        }
    } finally {
        if (starts.length)
            console.log(`\n${formatSummary(starts, tests)}\n\nWritten to ${file}`);
    }
}

/** Starts the arm's server, runs the tests and stops it. */
export async function measureStart(arm: Arm, round: number, tests: Test[], places: Places): Promise<Start> {
    const start: Start = { arm: getName(arm), round, date: new Date().toISOString(), answers: {},
        engineSha256: createHash('sha256').update(readFileSync(arm.engine)).digest('hex'), command: arm.command,
        config: arm.config };
    const ask = (prompt: string, maxTokens: number) => measureAnswer(`http://127.0.0.1:${places.port}`, prompt,
        maxTokens, { ...REQUEST_KEYS[arm.model], ...arm.keys }, interrupt.signal);
    const usedBefore = getGpuUse();
    const server = startServer(arm, places, round), began = performance.now();
    const watch = watchMemory();
    try {
        await waitForAnswer(server, () => ask('Say hello.', 8));
        start.loadSeconds = (performance.now() - began) / 1000;
        if (arm.config)     // (Strataq)
            await waitForExperts(places.port);
        await ask(`${readDoc(WARMUP_SOURCE)}\n\nExplain the text above to a beginner.`, ANSWER_TOKENS);
        watch.reset();
        for (const test of tests) {
            // The first line keeps a server from reusing an earlier prompt. Every arm gets the same one, because
            // another prompt gets another answer, which the drafter may guess more or less often
            const answer = await ask(`[Round ${round + 1}, ${test.name}]\n${test.prompt}`, test.maxTokens);
            start.answers[test.name] = answer;
            console.log(`  ${test.name}: read ${answer.promptTokens} at ${answer.promptSpeed.toFixed(0)} tok/s, `
                + `wrote ${answer.answerTokens} at ${answer.answerSpeed.toFixed(1)} tok/s`);
        }
    } catch (e) {
        start.error = (e as Error).message;
        console.log(`  FAILED: ${start.error}`);
    } finally {
        Object.assign(start, watch.stop());
        await stopServer(server);
        await waitForGpus(usedBefore);
    }
    return start;
}

function startServer(arm: Arm, places: Places, round: number): ChildProcess {
    if (arm.config) {
        const folder = path.join(places.work, 'strataq-user-data');
        mkdirSync(folder, { recursive: true });
        writeFileSync(path.join(folder, `${arm.model}.json`), JSON.stringify(arm.config, null, 1));
    }
    const logs = path.join(places.work, 'logs');
    mkdirSync(logs, { recursive: true });
    const log = openSync(path.join(logs, `${arm.model}-${arm.program}-${round + 1}.log`), 'w');
    // (in a process group of its own, so that Ctrl+C reaches only this program, which then ends the server)
    return spawn(arm.command[0], arm.command.slice(1), { cwd: arm.cwd, detached: true, stdio: ['ignore', log, log],
        env: { ...process.env, CUDA_DEVICE_ORDER: 'PCI_BUS_ID', COMPARE_RUN_ID: RUN_ID } });
}

/** Waits until the server answers `ask`, which every program refuses in its own way while it loads. */
async function waitForAnswer(server: ChildProcess, ask: () => Promise<Answer>) {
    let problem = '', refusal = '';
    server.once('error', e => problem = e.message);
    for (const end = Date.now() + START_MINUTES * 60_000; Date.now() < end; await sleep(1000)) {
        interrupt.signal.throwIfAborted();
        if (problem || hasEnded(server))
            throw new Error(`The server ended while loading (${problem || (server.exitCode ?? server.signalCode)}).`);
        try {
            await ask();
            return;
        } catch (e) {
            refusal = (e as Error).message;
        }
        // Strataq's server goes on without a model after a failed load
        if (refusal.includes('No model is loaded'))
            throw new Error('Strataq could not load the model; its log says why.');
    }
    throw new Error(`The server gave no answer in ${START_MINUTES} minutes: ${refusal}`);
}

/** Waits until Strataq's engine holds all the experts it has room for. It answers before that, more slowly; the other
 *  programs load first. */
async function waitForExperts(port: number) {
    const isLoaded = async () => {
        const response = await fetch(`http://127.0.0.1:${port}/api/memory`, { signal: interrupt.signal });
        return (await response.json() as Pick<MemoryReport, 'expertFill'>).expertFill.loaded;
    };
    if (!await waitUntil(isLoaded, 300))
        throw new Error('Strataq was still loading experts after 5 minutes.');
}

/** Tells the server to end, which ends its engine, and kills what still runs after that. */
async function stopServer(server: ChildProcess) {
    if (server.pid !== undefined && !hasEnded(server))
        process.kill(-server.pid, 'SIGTERM');
    await waitUntil(() => server.pid === undefined || hasEnded(server), 90);
    await waitUntil(() => !findStarted().length, 5);
    for (const pid of findStarted()) {
        try {
            process.kill(pid, 'SIGKILL');
        } catch {
            // (it ended together with one killed before it)
        }
    }
    if (!await waitUntil(() => !findStarted().length, 30))
        console.log(`  Warning: still running: ${findStarted().join(', ')}`);
}

/** Gets the process ids of the servers and engines started here that still run. A process group would miss engines:
 *  Strataq and Strata start theirs in a group of its own. */
function findStarted(): number[] {
    return readdirSync('/proc').filter(name => /^\d+$/.test(name)).map(Number).filter(pid => {
        try {
            return readFileSync(`/proc/${pid}/environ`, 'latin1').includes(RUN_ID);
        } catch {
            return false;   // (another user's process, or one that just ended)
        }
    });
}

function hasEnded(server: ChildProcess): boolean {
    return server.exitCode !== null || server.signalCode !== null;
}

/** Waits until the cards have the memory back that the last server used: the next one sizes its caches by it. */
async function waitForGpus(usedBefore: number[]) {
    if (!await waitUntil(() => getGpuUse().every((used, gpu) => used < usedBefore[gpu] + 300), 60))
        console.log('  Warning: the cards did not get all of their memory back.');
}

/** Waits until `isDone`, for up to `seconds`. Gets whether it was in time. */
async function waitUntil(isDone: () => boolean | Promise<boolean>, seconds: number): Promise<boolean> {
    for (let i = 0; i < seconds && !await isDone(); i++)
        await sleep(1000);
    return isDone();
}

/** Follows the memory in use every 2 seconds until stopped. One nvidia-smi runs all the time, because waiting for a
 *  new one each time would hold up the clock of the answer being measured. */
function watchMemory() {
    let gpuUsedMiB: number[] = [], ramFreeGiB = Infinity;
    const smi = spawn('nvidia-smi', ['--query-gpu=index,memory.used', '--format=csv,noheader,nounits', '--loop=2'],
        { stdio: ['ignore', 'pipe', 'ignore'] });
    createInterface(smi.stdout).on('line', line => {
        const [gpu, used] = line.split(',').map(Number);
        gpuUsedMiB[gpu] = Math.max(used, gpuUsedMiB[gpu] ?? 0);
        ramFreeGiB = Math.min(ramFreeGiB, getFreeRamGiB());
    });
    return {
        reset() {
            gpuUsedMiB = [];
            ramFreeGiB = Infinity;
        },
        stop() {
            smi.kill();
            return { gpuUsedMiB, ramFreeGiB };
        },
    };
}

function getTests(prose: boolean): Test[] {
    return [
        ...['seasons', 'pac-man', 'sprites', 'parser'].map((name, i) => ({ name, prompt: STANDARD_PROMPTS[i],
            maxTokens: ANSWER_TOKENS })),
        ...LIST_WORDS.map(words => ({ name: `list-${words}`, prompt: getLongPrompt(words),
            maxTokens: SHORT_ANSWER_TOKENS })),
        ...prose ? [{ name: 'prose', maxTokens: SHORT_ANSWER_TOKENS,
            prompt: `${readDoc(PROSE_SOURCE)}\n\nSummarize the text above in five sentences.` }] : [],
    ];
}

/** Reads a file of this repository as it was at a commit, given as `<commit>:<path>`. */
function readDoc(source: string): string {
    return execFileSync('git', ['-C', CHECKOUT, 'show', source], { encoding: 'utf8' });
}

/** Makes the results' Markdown table, and lists what makes arms hard to compare. */
export function formatSummary(starts: readonly Start[], tests: readonly Test[]): string {
    const names = [...new Set(starts.map(s => s.arm))];
    const lines = ['| Test | ' + names.join(' | ') + ' |', '| --- |' + ' ---: |'.repeat(names.length)];
    const warnings: string[] = [];
    for (const { name, maxTokens } of tests) {
        const isAnswer = maxTokens === ANSWER_TOKENS;
        const cells = names.map(arm => formatSpread(starts.filter(s => s.arm === arm && s.answers[name])
            .map(s => isAnswer ? s.answers[name].answerSpeed : s.answers[name].promptSpeed)));
        lines.push(`| ${name}, ${isAnswer ? 'answer' : 'prompt'} tok/s | ${cells.join(' | ')} |`);
    }
    for (const model of MODELS) {
        for (const { name } of tests) {
            const answers = starts.filter(s => s.arm.startsWith(`${model}/`) && s.answers[name])
                .map(s => ({ arm: s.arm, ...s.answers[name] }));
            if (new Set(answers.map(a => a.promptTokens)).size > 1) {
                const sizes = new Set(answers.map(a => `${a.arm} ${a.promptTokens}`));
                warnings.push(`${model} ${name}: the prompts differ in tokens: ${[...sizes].join(', ')}`);
            }
            for (const a of answers.filter(a => a.reusedTokens > 32))
                warnings.push(`${a.arm} ${name}: ${a.reusedTokens} prompt tokens were reused`);
            for (const a of answers.filter(a => a.finish !== 'length'))
                warnings.push(`${a.arm} ${name}: the answer ended early, after ${a.answerTokens} tokens`);
        }
    }
    for (const s of starts.filter(s => s.error))
        warnings.push(`${s.arm}, round ${s.round + 1}, failed: ${s.error}`);
    return [...lines, '', ...warnings.map(w => `- ${w}`)].join('\n').trimEnd();
}

/** Says what another program uses that a measurement needs: the port, whose server would be measured instead, or
 *  much of the memory; undefined if nothing. */
async function findOtherUse(port: number): Promise<string | undefined> {
    if (await isPortTaken(port))
        return `another program answers on port ${port}.`;
    const used = getGpuUse(), free = getFreeRamGiB();
    if (used.some(mib => mib > MOST_USED_GPU_MIB))
        return `${used.join(' and ')} MiB of graphics memory are in use.`;
    return free < LEAST_FREE_RAM_GIB ? `only ${free.toFixed(1)} GiB of RAM are free.` : undefined;
}

function isPortTaken(port: number): Promise<boolean> {
    return new Promise(resolve => {
        const socket = connect(port, '127.0.0.1').once('error', () => resolve(false)).once('connect', () => {
            socket.destroy();
            resolve(true);
        });
    });
}

function describePc() {
    const query = 'name,memory.total,driver_version,power.limit,pcie.link.gen.max,pcie.link.width.current';
    return {
        cpu: /model name\s*: (.*)/.exec(readFileSync('/proc/cpuinfo', 'utf8'))?.[1],
        gpus: runNvidiaSmi(query), kernel: readFileSync('/proc/version', 'utf8').split(' ')[2],
        strataqCommit: execFileSync('git', ['-C', CHECKOUT, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(),
    };
}

/** Gets the MiB in use on each card, by all programs. */
function getGpuUse(): number[] {
    return runNvidiaSmi('memory.used').map(Number);
}

function runNvidiaSmi(query: string): string[] {
    return execFileSync('nvidia-smi', [`--query-gpu=${query}`, '--format=csv,noheader,nounits'], { encoding: 'utf8' })
        .trim().split('\n');
}

function getFreeRamGiB(): number {
    return Number(/MemAvailable:\s*(\d+)/.exec(readFileSync('/proc/meminfo', 'utf8'))![1]) / 1024 ** 2;
}

function isReadable(file: string): boolean {
    try {
        accessSync(file, constants.R_OK);
        return true;
    } catch {
        return false;
    }
}

function getName(arm: Arm): string {
    return `${arm.model}/${arm.program}`;
}

if (import.meta.main)
    await main();

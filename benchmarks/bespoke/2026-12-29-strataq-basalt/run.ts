/**
 *  Measures Strataq on the three answers of Basalt-Ampere's own benchmark (`basalt-bench -t conv,struct,prose`): the
 *  same prompts to the token, temperatures and lengths, so that its saved results can be compared with Strataq's.
 *
 *      node --experimental-transform-types run.ts --config FILE --out DIR [--label NAME] [--exe FILE]
 *          [--set NAME=VALUE,...] [--env NAME=VALUE,...] [--tests conv,prose] [--read 6400,12600] [--starts 1]
 *          [--repeats 2] [--app DIR] [--port 8098]
 *
 *  FILE is a Strataq model configuration. --set changes or adds engine arguments (`--ram-mib=30720`), --env its
 *  environment. Each start measures the three answers --repeats times without a warm-up, as basalt-bench does, so the
 *  first round is the cold one. --read then measures the reading of real text of about that many tokens. Results are
 *  added to `<out>/<label>.json`, and the logs go to `<out>/logs`.
 */
import { execFileSync, spawn, type ChildProcess } from 'node:child_process';
import { existsSync, mkdirSync, openSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { parseArgs } from 'node:util';

import { setArg, type ModelConfig } from '../../../app/src/base/model-configs.ts';
import { measureAnswer, type Answer } from '../2026-12-28-strataq-strata-llama/measure.ts';

/** basalt-bench's `kDecode`, with the text of its token ids. */
const TESTS = [
    { name: 'conv', temperature: 0.6, maxTokens: 1200,
        prompt: 'Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words.' },
    { name: 'struct', temperature: 0, maxTokens: 8192,
        prompt: 'Output a JSON array of 200 objects, no prose, no fence. Keys in order: "id" (1..200), "name" '
            + '("item_"+id), "category" (cycle alpha,beta,gamma,delta), "value" (id*7), "active" (true if id even), '
            + '"tags" (["t1","t2"]). Start with [ end with ].' },
    { name: 'prose', temperature: 0.6, maxTokens: 1200, prompt: 'Write an essay on the Odyssey.' },
];
const CHECKOUT = path.resolve(import.meta.dirname, '../../..');
/** Marks the processes started here, for findStarted. */
const RUN_ID = crypto.randomUUID();

const { values: o } = parseArgs({ options: {
    config: { type: 'string' }, label: { type: 'string', default: 'run' }, exe: { type: 'string' },
    set: { type: 'string' }, env: { type: 'string' }, starts: { type: 'string', default: '1' },
    repeats: { type: 'string', default: '2' }, app: { type: 'string', default: path.join(CHECKOUT, 'app') },
    out: { type: 'string', default: import.meta.dirname }, port: { type: 'string', default: '8098' },
    tests: { type: 'string' }, read: { type: 'string' },
} });

const config = getConfig(), url = `http://127.0.0.1:${o.port}`;
const file = path.join(o.out!, `${o.label}.json`);
const results = existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) as object[] : [];
for (let start = 0; start < Number(o.starts); start++)
    await measureStart(start);

async function measureStart(start: number) {
    const server = startServer(start), rounds: Record<string, Answer>[] = [];
    try {
        await waitUntil('the model', 600, async () => {
            if (server.exitCode !== null)
                throw new Error('The server ended while loading.');
            return (await ask('Say hello.', 8, 0)).answerTokens > 0;
        });
        await waitUntil('the experts', 300, async () => {
            const memory = await (await fetch(`${url}/api/memory`)).json() as { expertFill: { loaded: boolean } };
            return memory.expertFill.loaded;
        });
        for (let round = 0; round < Number(o.repeats); round++) {
            const answers: Record<string, Answer> = {};
            for (const test of TESTS.filter(t => !o.tests || o.tests.split(',').includes(t.name)))
                answers[test.name] = await ask(test.prompt, test.maxTokens, test.temperature);
            rounds.push(answers);
            const speeds = Object.entries(answers).map(([name, a]) =>
                `${name} ${a.answerSpeed.toFixed(1)} (${a.answerTokens})`);
            for (const size of o.read?.split(',').map(Number) ?? []) {
                const answer = answers[`read-${size}`] = await ask(getLongText(round, size), 8, 0);
                speeds.push(`read ${answer.promptTokens} at ${answer.promptSpeed.toFixed(0)}`);
            }
            console.log(`${o.label} start ${start + 1} round ${round + 1}: ${speeds.join('  ')}`);
        }
    } finally {
        results.push({ label: o.label, date: new Date().toISOString(), config, rounds });
        writeFileSync(file, JSON.stringify(results, null, 1));
        await stopServer(server);
    }
}

function ask(prompt: string, maxTokens: number, temperature: number) {
    const thinking = config.arch === 'nemochonk' ? { reasoning_effort: 'low' } : { enable_thinking: false };
    return measureAnswer(url, prompt, maxTokens,
        { temperature, top_p: 0.95, top_k: 20, reasoning_effort: 'low', chat_template_kwargs: thinking });
}

/** Gets a prompt of about `tokens` tokens of this repository's documents, another part of them each round. */
function getLongText(round: number, tokens: number): string {
    const text = ['ENGINE_NOTES_QWEN', 'DEVELOPING', 'ENGINE_NOTES_RTX_3000'].map(name => execFileSync('git',
        ['-C', CHECKOUT, 'show', `1fd56b82c:docs/${name}.md`], { encoding: 'utf8' })).join('\n\n');
    const from = round * 9000, characters = Math.round(tokens * 3.05);
    // (the first line keeps the server from reusing an earlier prompt)
    return `[Reading ${crypto.randomUUID()}]\n${text.slice(from, from + characters)}\n\n`
        + 'Answer with one word: which language is this text in?';
}

function getConfig(): ModelConfig {
    const config = JSON.parse(readFileSync(o.config!, 'utf8')) as ModelConfig;
    if (o.exe)
        config.exe = o.exe;
    for (const pair of o.set?.split(',') ?? []) {
        const at = pair.indexOf('=');
        config.args = setArg(config.args, pair.slice(0, at), pair.slice(at + 1));
    }
    if (o.env)
        config.env = { ...config.env, ...Object.fromEntries(o.env.split(',').map(pair => pair.split('='))) };
    return config;
}

function startServer(start: number): ChildProcess {
    const userData = path.join(o.out!, 'user-data'), logs = path.join(o.out!, 'logs');
    mkdirSync(userData, { recursive: true });
    mkdirSync(logs, { recursive: true });
    writeFileSync(path.join(userData, 'bench.json'), JSON.stringify(config, null, 1));
    const log = openSync(path.join(logs, `${o.label}-${start + 1}.server.log`), 'w');
    return spawn(process.execPath, ['--experimental-transform-types', '--disable-warning=ExperimentalWarning',
        'src/server/main.ts', '--host', '127.0.0.1', '--port', o.port!, '--user-data', userData, '--logs',
        path.join(logs, `${o.label}-${start + 1}`), '--load', 'bench'],
    { cwd: o.app, detached: true, stdio: ['ignore', log, log],
        env: { ...process.env, CUDA_DEVICE_ORDER: 'PCI_BUS_ID', COMPARE_RUN_ID: RUN_ID } });
}

/** Ends the server and its engine, and waits until the cards have their memory back. */
async function stopServer(server: ChildProcess) {
    if (server.exitCode === null)
        process.kill(-server.pid!, 'SIGTERM');
    for (let i = 0; i < 90 && findStarted().length; i++)
        await sleep(1000);
    for (const pid of findStarted())
        process.kill(pid, 'SIGKILL');
    await sleep(5000);
}

function findStarted(): number[] {
    return readdirSync('/proc').filter(name => /^\d+$/.test(name)).map(Number).filter(pid => {
        try {
            return pid !== process.pid && readFileSync(`/proc/${pid}/environ`, 'latin1').includes(RUN_ID);
        } catch {
            return false;   // (another user's process, or one that just ended)
        }
    });
}

async function waitUntil(what: string, seconds: number, isDone: () => Promise<boolean>) {
    let problem = '';
    for (const end = Date.now() + seconds * 1000; Date.now() < end; await sleep(1000)) {
        try {
            if (await isDone())
                return;
        } catch (e) {
            problem = (e as Error).message;
            if (problem.includes('ended') || problem.includes('No model is loaded'))
                throw e;
        }
    }
    throw new Error(`Waited ${seconds} s for ${what}: ${problem}`);
}

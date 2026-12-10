/** Checks whole-model answers by where the experts run, for the paged engines (strata-qwen4, strata-ds41): do the
 *  CPU's experts give essentially the GPU's answers, and did a change move the answers?
 *  (engine/tests/model_parity/README.md)
 *
 *      node scripts/model-parity.ts run iq3_s --out ../results/parity/q38 [--save] [--exact] [-- --gpu-mib 55800]
 *      node scripts/model-parity.ts compare NEW.json.gz [--snapshot OLD.json.gz] [--exact]
 *
 *  `run` starts the engine of a model configuration (a name from the model configurations folder, --user-data,
 *  default: the checkout's `user-data`; or a path to a model configuration file), runs every setup on it
 *  (scripts/parity/setups.ts) and compares them with the pack's newest snapshot in engine/tests/model_parity, or with
 *  --snapshot FILE. It writes OUT.json.gz, and the engine's logs beside it. Arguments after `--` go to the engine
 *  last. Its other options:
 *
 *      --exe FILE        the engine program (default: the model configuration's)
 *      --tokens N        the forced answer's tokens: a new answer's (default 128), or the first N of the snapshot's
 *                        (a short check, compared with its first positions)
 *      --seed N          chooses the mixed setups' experts (default 1)
 *      --no-snapshot     compare with no snapshot, and generate a new answer
 *      --save            keep the result as the pack's newest snapshot
 *      --exact           pass only when every setup is bitwise the snapshot's
 *      --noise-env N=V   start the engine again with this setting and run `gpu` there as `noise_env`
 *      --prompt-file F   ask this file's text instead of the short question: only the question runs on the prompt
 *                        path (the answer is fed in decode steps), so a long one checks that path's settings;
 *                        ignored when there is a snapshot
 *      --gpu-stream      start the engine again with --gpu-experts-only and run `gpu_stream` there
 *
 *  `compare` prints the same table for two saved results (default snapshot: the pack's newest other than NEW). Both
 *  exit with 1 on a FAIL.
 *
 *  The route prior and expert skips are set to 0 during the run (they make routing depend on placement) and put
 *  back after. strata-qwen4 starts with --pcie-frac 0, so that its GPU computes no expert a setup places on the CPU.
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { cpSync, readdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';

import { findEngineOfProgram } from '../src/base/engines.ts';
import { getArg, getModelConfigWithEnv, setArg, type ModelConfigEntry } from '../src/base/model-configs.ts';
import { fromOpenAI } from '../src/chat/messages.ts';
import { getEngineCommand, prepareModel } from '../src/engine/launch.ts';
import { LoadedModel } from '../src/server/model.ts';
import { ModelConfigStore } from '../src/server/model-config-store.ts';
import { getCheckoutEngineFolders, getCheckoutFolders } from '../src/server/user-folders.ts';
import { FORMAT, SNAPSHOTS, findSnapshot, getPackKey, loadResult, report, saveResult,
    type ParityResult } from './parity/results.ts';
import { NOISE_ROWS, PURE_LAYERS, generateAnswer, runOnGpus, runSetups, runStreamed,
    switchRoutingOff } from './parity/setups.ts';

/** The repository's folder. */
const ROOT = path.resolve(import.meta.dirname, '../..');
/** The question whose answer every setup is fed, when there is no snapshot to take it from. */
const PROMPT = 'Write a short story about a lighthouse keeper who finds a message in a bottle.';
/** The length of a new answer. */
const ANSWER_TOKENS = 128;

/** The command line's options (see the usage above). */
const OPTIONS = {
    'user-data': { type: 'string', default: getCheckoutFolders().userData },
    out: { type: 'string' },
    exe: { type: 'string' },
    tokens: { type: 'string' },
    seed: { type: 'string', default: '1' },
    snapshot: { type: 'string' },
    'no-snapshot': { type: 'boolean' },
    save: { type: 'boolean' },
    exact: { type: 'boolean' },
    'noise-env': { type: 'string' },
    'prompt-file': { type: 'string' },
    'gpu-stream': { type: 'boolean' },
} as const;

/** The options' values, as parseArgs gives them. */
type Options = ReturnType<typeof parseArgs<{ options: typeof OPTIONS; allowPositionals: true }>>['values'];

async function main() {
    const { values: o, positionals } = parseArgs({ options: OPTIONS, allowPositionals: true });
    const [command, target, ...engineArgs] = positionals;
    if (command === 'compare' && target) {
        const fresh = loadResult(target);
        const old = o.snapshot ? loadResult(o.snapshot) : findSnapshot(fresh.meta.pack, target);
        if (!old)
            throw new Error(`There is no snapshot of ${fresh.meta.pack} to compare with.`);
        process.exit(report(fresh, old, o.exact) ? 0 : 1);
    }
    if (command !== 'run' || !target || !o.out) {
        // The usage is this file's first comment
        console.log(readFileSync(import.meta.filename, 'utf8').split('*/')[0]
            .replace(/^\/\*\*\n|^ \*(?: {1,2})?/gm, ''));
        process.exit(1);
    }
    process.exit(await run(o, target, engineArgs) ? 0 : 1);
}

/** Starts the engine of the model configuration `configName` (with `engineArgs` last), runs every setup, writes the
 *  result and prints the table; gets whether it passed. */
async function run(o: Options, configName: string, engineArgs: string[]): Promise<boolean> {
    const store = new ModelConfigStore(o['user-data']);
    const entry = await prepareModel(await store.getByNameOrFile(configName), console.log);
    const out = path.resolve(o.out!), seed = Number(o.seed), tokens = o.tokens ? Number(o.tokens) : undefined;
    if (!Number.isSafeInteger(seed) || (tokens !== undefined && (!Number.isSafeInteger(tokens) || tokens < 1)))
        throw new Error('--seed must be an integer and --tokens must be a positive integer.');
    const command = getEngineCommand({ ...entry, config: { ...entry.config,
        ...o.exe && { exe: path.resolve(o.exe) } } }, path.dirname(out), getCheckoutEngineFolders());
    const exe = command.exe;
    const commit = getCommit(), date = getLocalTime();
    let args = setArg(setArg(entry.config.args, '--vision', undefined), '--save-on-shutdown', 'off');
    if (findEngineOfProgram(exe)?.arch === 'qwen4exp')
        args = setArg(args, '--pcie-frac', '0');
    // What the result keeps, without the run's own folders, since a snapshot goes into the repository
    const shown = [...args, ...engineArgs];
    const pack = getArg(shown, '--pack');
    const packKey = getPackKey(exe, typeof pack === 'string' ? pack : undefined);
    const privatePack = typeof pack === 'string' ? copySmallPack(path.resolve(command.cwd, pack), `${out}-pack`)
        : undefined;
    const runArgs = [...privatePack ? setArg(shown, '--pack', privatePack) : shown, '--pause-dir', `${out}-pause`];
    const snapshot = o['no-snapshot'] ? undefined : o.snapshot ? loadResult(o.snapshot) : findSnapshot(packKey);
    const getStart = (suffix: string, extraArgs: string[] = [], env: Record<string, string> = {})
        : ModelConfigEntry => ({
        ...entry,
        config: getModelConfigWithEnv({ ...entry.config, exe: o.exe ? exe : entry.config.exe,
            args: [...runArgs, ...extraArgs], log: `${out}${suffix}.log` }, env, true),
    });
    let result: ParityResult;
    try {
        const { prompt, forced, setups, experts } = await withEngine(getStart(''), async model => {
            const question = o['prompt-file'] ? readFileSync(o['prompt-file'], 'utf8') : PROMPT;
            const conversation = fromOpenAI({ messages: [{ role: 'user', content: question }],
                chat_template_kwargs: { enable_thinking: false } }, model.family);
            const prompt = snapshot?.prompt
                ?? { text: question, ids: model.tokenizer.encode(model.renderPrompt(conversation), true) };
            const forced = snapshot ? snapshot.forced.slice(0, tokens)
                : await generateAnswer(model.engine, prompt.ids, tokens ?? ANSWER_TOKENS);
            return { prompt, forced, ...await runSetups(model.engine, prompt.ids, forced, seed) };
        });
        const noiseEnv = o['noise-env'];
        if (noiseEnv) {
            const [name, value] = noiseEnv.split(/=(.*)/s);
            setups.noise_env = await withEngine(getStart('-noise', [], { [name]: value }), async model => {
                await switchRoutingOff(model.engine);
                return (await runOnGpus(model.engine, prompt.ids, forced, experts))[0];
            });
        }
        if (o['gpu-stream']) {
            setups.gpu_stream = await withEngine(getStart('-stream', ['--gpu-experts-only']), async model => {
                await switchRoutingOff(model.engine);
                return runStreamed(model.engine, prompt.ids, forced, experts);
            });
        }
        result = {
            format: FORMAT, version: 1, prompt, forced,
            meta: { commit, date, seed, pure_layers: PURE_LAYERS, noise_rows: NOISE_ROWS, experts: experts.size,
                ...noiseEnv && { noise_env: noiseEnv }, pack: packKey, exe,
                exe_sha256: await hashFile(command.exe), args: shown, env: entry.config.env ?? {} },
            setups,
        };
    } finally {
        rmSync(`${out}-pause`, { recursive: true, force: true });
        if (privatePack)
            rmSync(privatePack, { recursive: true, force: true });
    }
    saveResult(result, `${out}.json.gz`);
    const passed = report(result, snapshot, o.exact);
    if (o.save) {   // (also a run that fails: saving it accepts a change of the answers as the new snapshot)
        const file = path.join(SNAPSHOTS, packKey, `${date.slice(0, 10)}-${commit.slice(0, 9)}.json.gz`);
        saveResult(result, file);
        console.log(`snapshot saved: ${path.relative(ROOT, file)}`);
    }
    return passed;
}

/** Loads the already prepared `entry`, preserving the parity run's private pack copy, waits until its experts
 *  are loaded, gets use(model) and unloads it. */
async function withEngine<T>(entry: ModelConfigEntry, use: (model: LoadedModel) => Promise<T>): Promise<T> {
    const model = await LoadedModel.load({ ...entry, config: { ...entry.config, model: undefined } },
        path.dirname(entry.file), getCheckoutEngineFolders());
    try {
        console.log(`waited ${(await model.engine.waitForExperts()).toFixed(1)} s for experts`);
        return await use(model);
    } finally {
        await model.unload();
    }
}

/** Copies the pack folder to `to` when it is under 256 MB (DeepSeek's engine rewrites the pack's expert profile
 *  after each request, which the run must not leave behind); gets the copy's path, or undefined. */
function copySmallPack(pack: string, to: string): string | undefined {
    if (!statSync(pack, { throwIfNoEntry: false })?.isDirectory())
        return undefined;
    const files = readdirSync(pack, { recursive: true, withFileTypes: true }).filter(f => f.isFile());
    if (files.reduce((sum, f) => sum + statSync(path.join(f.parentPath, f.name)).size, 0) >= 256 << 20)
        return undefined;
    rmSync(to, { recursive: true, force: true });
    cpSync(pack, to, { recursive: true, filter: source => !source.endsWith('.tmp') });
    return to;
}

/** Gets the checkout's commit, with "-dirty" when the engine's sources differ from it. */
function getCommit(): string {
    const git = (...a: string[]) => execFileSync('git', a, { cwd: ROOT, encoding: 'utf8' }).trim();
    const dirty = git('status', '--porcelain', '--', 'engine/src', 'engine/include') !== '';
    return git('rev-parse', 'HEAD') + (dirty ? '-dirty' : '');
}

/** Gets the local time as `YYYY-MM-DDTHH:MM:SS`, the snapshots' date format. */
function getLocalTime(): string {
    const now = new Date();
    return new Date(now.getTime() - now.getTimezoneOffset() * 60_000).toISOString().slice(0, 19);
}

/** Identifies the engine program that made a result. */
async function hashFile(file: string): Promise<string> {
    return createHash('sha256').update(await readFile(file)).digest('hex');
}

void main();

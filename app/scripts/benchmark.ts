/**
 *  Records a standard benchmark of one or more profiles (presets) into the checkout's `benchmarks/` folder, which
 *  the benchmarks page (benchmarks.html) shows. Double-click Run-benchmark.cmd (Windows) or run ./Run-benchmark.sh
 *  (Linux) in the checkout to be asked which profiles to use and with which settings, or give them here:
 *
 *      node scripts/benchmark.ts [PROFILE ...] [--standard | --profile-settings] [--presets DIR]
 *
 *  A PROFILE is a name from the presets folder (--presets, default: the checkout's folder) or a path to a preset
 *  file. --standard uses the profile's model, engine and memory with the standard settings (NEW_PRESET's, with
 *  every "hack" off: HACKS_OFF); --profile-settings uses all of the profile's own settings. Without either, it asks
 *  when the two differ.
 *
 *  Each profile's engine starts once and measures a battery of tests (STANDARD_TESTS): the speed of generation with
 *  a number of conversations at once, each answering one of the standard prompts after a warm-up, and of reading a
 *  long prompt, with the drafter and without. Each measurement runs twice, or three times when the first two differ
 *  by more than 1%.
 *  The battery needs the paged engines' live row and drafter controls; Qwen3.6's engine does not expose them.
 *
 *  When a person runs it (in a terminal), it then shows the benchmarks page in the browser, the new results
 *  highlighted, until Enter is pressed; --no-browser skips that.
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, readdir, readFile, rename, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { type AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { createInterface } from 'node:readline/promises';
import { parseArgs } from 'node:util';

import {
    addLoad, BENCHMARK_FORMAT, BENCHMARK_VERSION, formatModelSpec, formatTest, getHighlightKey, getLongPrompt,
    HACKS_OFF, LONG_PROMPT_TOKENS, STANDARD_PROMPTS,
    type BenchmarkFile, type BenchmarkIndex, type BenchmarkSettings, type EngineLoad, type EntryInputs,
    type GenTrial, type Hardware, type PromptTrial, type TestResult, type TestRun, type TestSettings,
    type TransferSpeeds,
} from '../src/base/benchmarks.ts';
import { type SamplingRequest } from '../src/base/dialects.ts';
import { type EngineStats, type MemoryInfo, type MemoryReport } from '../src/base/engine-types.ts';
import {
    getArg, getFamily, NEW_PRESET, setArg, splitArgs, type Preset, type PresetEntry,
} from '../src/base/presets.ts';
import { findSizedModel } from '../src/base/model-sizes.ts';
import { findSetting } from '../src/base/settings.ts';
import { fromOpenAI } from '../src/chat/messages.ts';
import { getEngineCommand } from '../src/engine/launch.ts';
import { getModelBaseName } from '../src/packs/packs.ts';
import { getSamplingKeys, LoadedModel } from '../src/server/model.ts';
import { findFile, openInBrowser, serveFile } from '../src/server/http.ts';
import { PresetStore } from '../src/server/presets-store.ts';

/** The checkout's folder, where presets and `benchmarks/` are. */
const CHECKOUT = path.resolve(import.meta.dirname, '../..');
const RESULTS = path.join(CHECKOUT, 'benchmarks');
/** The warm-up before generation is measured: at least this long and this many tokens. */
const WARMUP = { seconds: 5, tokens: 100 };
/** One trial's generation measurement: at least this long and this many tokens. */
const MEASURE = { seconds: 20, tokens: 1000 };
/** The time after which prompt reading stops at the end of its current chunk, so that a slow PC does not spend
 *  minutes reading the whole long prompt; the speed then counts the chunks read. */
const PROMPT_SECONDS = 30;
/** The difference between the first two trials' speeds above which a third trial runs. */
const AGREEMENT = 0.01;
/** The flags of the model's files, which a benchmark records as its quant instead. */
const MODEL_FILE_FLAGS = ['--pack', '--native', '--ple-gguf', '--mtp'];
/** The flags the standard settings keep from the profile: the model's files and the machine's memory and GPUs. */
const STANDARD_KEPT_FLAGS = [...MODEL_FILE_FLAGS, '--eos', '--gpu-mib', '--ram-mib', '--vram-reserve-mib',
    '--expert-profile', '--layer-split', '--split-device'];
/** The flags every benchmark sets: no conversations saved at the end, the memories' speeds measured at start. */
const BENCHMARK_FLAGS: [string, string][] = [['--save-on-shutdown', 'off'], ['--measure-memory', '1']];
/** The drafter setting's values, by the number the engine reports. */
const DRAFTER_MODES = ['off', 'on', 'auto'];
/** The tokens of an answer after which the drafter's automatic setting has decided for new settings (it decides
 *  after 50). */
const DRAFTER_DECISION_TOKENS = 100;
/** The battery of tests: conversations at once and rows (the conversations' and the drafter's guesses together).
 *  `toggleTemperature` runs a test at the other temperature (getTests). */
const STANDARD_TESTS: readonly (Omit<TestSettings, 'temperature'> & { toggleTemperature?: boolean })[] = [
    { concurrency: 1, rows: 1 }, { concurrency: 1, rows: 3 }, { concurrency: 1, rows: 8 },
    { concurrency: 2, rows: 2 }, { concurrency: 2, rows: 8 }, { concurrency: 2, rows: 8, toggleTemperature: true },
    { concurrency: 3, rows: 3 }, { concurrency: 3, rows: 8 },
    { concurrency: 4, rows: 4 }, { concurrency: 4, rows: 8 },
];

async function main() {
    const { values: o, positionals } = parseArgs({
        allowPositionals: true,
        options: {
            'standard': { type: 'boolean' },
            'profile-settings': { type: 'boolean' },
            'presets': { type: 'string', default: CHECKOUT },
            'logs': { type: 'string', default: path.join(os.tmpdir(), 'strataq-benchmark-logs') },
            'no-browser': { type: 'boolean' },
            'help': { type: 'boolean' },
        },
    });
    if (o.help || (o.standard && o['profile-settings'])) {
        // The usage is this file's first comment
        console.log(String(await readFile(import.meta.filename, 'utf8')).split('*/')[0]
            .replace(/^\/\*\*\n|^ \*(?: {1,2})?/gm, ''));
        process.exit(o.help ? 0 : 1);
    }
    const store = new PresetStore(o.presets);
    const input = createInterface({ input: process.stdin, output: process.stdout });
    try {
        const profiles = positionals.length ? await Promise.all(positionals.map(p => store.getByNameOrFile(p)))
            : await askProfiles(store, input);
        const plans: { profile: PresetEntry; standard: boolean }[] = [];
        const newLoads: string[] = [];
        for (const profile of profiles)
            plans.push({ profile, standard: await chooseSettings(profile, o, input) });
        for (const { profile, standard } of plans) {
            console.log(`\n${profile.name}: ${standard ? 'standard' : 'the profile\'s own'} settings`);
            const { inputs, load, results } = await runBenchmark(getBenchmarkPreset(profile, standard), standard,
                o.logs);
            const file = await saveLoad(inputs, load, results);
            newLoads.push(load.date);
            console.log(`${profile.name}: saved in ${path.relative(CHECKOUT, file)}`);
        }
        if (process.stdin.isTTY && !o['no-browser'])
            await showResults(newLoads, input);
        else
            console.log('\nTo see every result, start Strataq and open benchmarks.html at its address '
                + '(http://127.0.0.1:8080/benchmarks.html by default).');
    } finally {
        input.close();
    }
}

/** Asks which of `store`'s profiles to benchmark; exits when there are none. */
async function askProfiles(store: PresetStore, input: ReturnType<typeof createInterface>): Promise<PresetEntry[]> {
    const profiles = (await store.list()).filter(e => !e.error);
    if (!profiles.length) {
        console.log(`There are no profiles in ${store.folder}. Create one on Strataq's Models tab first.`);
        process.exit(1);
    }
    console.log('Profiles:');
    for (const [i, profile] of profiles.entries())
        console.log(`  ${i + 1}. ${profile.name}`);
    for (;;) {
        const answer = await ask(input, 'Which profile(s) to benchmark? Type a number, or several separated by '
            + 'commas: ');
        const numbers = answer.split(',').map(s => Number(s.trim()));
        if (numbers.length && numbers.every(n => Number.isInteger(n) && n >= 1 && n <= profiles.length))
            return numbers.map(n => profiles[n - 1]);
        console.log(`Please type numbers from 1 to ${profiles.length}.`);
    }
}

/** Decides whether `profile` runs with the standard settings: as the options say, or as the user answers when
 *  the profile's own settings differ from the standard ones. */
async function chooseSettings(profile: PresetEntry, o: { 'standard'?: boolean; 'profile-settings'?: boolean },
    input: ReturnType<typeof createInterface>): Promise<boolean> {
    if (o.standard || o['profile-settings'])
        return !!o.standard;
    const describe = (p: Preset) => JSON.stringify([splitArgs(p.args ?? []).map(a => a.join(' ')).sort(),
        p.sampling]);
    if (describe(getBenchmarkPreset(profile, true).preset) === describe(getBenchmarkPreset(profile, false).preset))
        return true;
    for (;;) {
        const answer = (await ask(input, `${profile.name}: use (1) the profile's own settings or (2) the standard `
            + 'settings? Type 1 or 2: ')).trim();
        if (answer === '1' || answer === '2')
            return answer === '2';
    }
}

/** Asks `question` and gets the answer; exits when the input has ended. */
async function ask(input: ReturnType<typeof createInterface>, question: string): Promise<string> {
    try {
        return await input.question(question);
    } catch {
        console.log('\nNo answer; stopping.');
        process.exit(1);
    }
}

/** Gets the preset a benchmark of `profile` starts: its own settings or the standard ones (the profile's model,
 *  engine and memory, the rest NEW_PRESET's and HACKS_OFF, and for a Qwen model of the paged engine, no saving of
 *  the expert profile), without picture reading, with BENCHMARK_FLAGS. */
function getBenchmarkPreset(profile: PresetEntry, standard: boolean): PresetEntry {
    const preset = structuredClone(profile.preset);
    if (standard) {
        preset.args = splitArgs(preset.args ?? []).filter(([flag]) => STANDARD_KEPT_FLAGS.includes(flag))
            .flatMap(([flag, values]) => [flag, ...values]).concat(NEW_PRESET.args, HACKS_OFF);
        preset.sampling = { ...NEW_PRESET.sampling };
        if (preset.arch === 'qwen4exp')     // the standard prompts must not reshape the ranking learned from real use
            preset.args = setArg(preset.args, '--save-expert-profile', '0');
    }
    preset.args = setArg(preset.args, '--vision', 'off');
    for (const [flag, value] of BENCHMARK_FLAGS)
        preset.args = setArg(preset.args, flag, value);
    return { ...profile, preset };
}

/**
 *  Starts the engine of `profile`, measures the battery of tests in it (getTests) and stops it. A test that leaves
 *  rows free for the drafter's guesses runs only if the drafter loads (as its setting and the GPUs' memory decide);
 *  prompt reading is measured before the first test without such rows and before the first with them. Gets the
 *  entry's inputs, the engine start's measurements and the tests'.
 */
async function runBenchmark(profile: PresetEntry, standard: boolean, logs: string)
    : Promise<{ inputs: EntryInputs; load: EngineLoad; results: TestResult[] }> {
    const date = new Date().toISOString();
    console.log('  starting the engine and waiting for its experts to load');
    const model = await LoadedModel.load(profile, logs);
    try {
        const sampling = getSamplingKeys(getSampling(model));
        await model.engine.waitForExperts();
        const start = await model.engine.getMemory();
        const longPrompt = getLongPromptOfTokens(model, LONG_PROMPT_TOKENS);
        const prompt: PromptTrial[] = [];
        const results: TestResult[] = [];
        const promptMeasured = new Set<boolean>();   // (whether the tests had free rows for the drafter)
        let drafterTests = start.settings.drafter !== 0;   // (0: off, or no drafter)
        let firstReport: MemoryReport | undefined;
        for (const test of getTests(start, Number(sampling.temperature ?? 0), standard)) {
            const label = formatTest(test), drafts = test.rows > test.concurrency;
            const keys = { ...sampling, ...test.temperature === undefined ? {} : { temperature: test.temperature } };
            if (drafts && !drafterTests)
                continue;
            const set = await model.engine.changeSettings({ concurrent: test.concurrency, rows: test.rows,
                lookahead: test.rows - test.concurrency,
                drafter: drafts ? DRAFTER_MODES[start.settings.drafter] ?? 'off' : 'off' });
            if (set.settings.concurrent !== test.concurrency || set.settings.rows !== test.rows) {
                console.log(`  ${label}: skipped; the engine took ${set.settings.concurrent} conversations and `
                    + `${set.settings.rows} rows`);
                continue;
            }
            if (!promptMeasured.has(drafts)) {
                if (drafts && !await isDrafterLoadedAfterAnswer(model, keys)) {
                    console.log('  the drafter did not load, so the tests with drafts are skipped');
                    drafterTests = false;
                    continue;
                }
                prompt.push(...await measurePrompt(model, longPrompt, keys));
                promptMeasured.add(drafts);
            }
            const { run, report } = await measureTest(model, label, keys, date);
            firstReport ??= report;
            results.push({ test, run });
        }
        if (!firstReport)
            throw new Error('No test could run.');
        const s = start.settings;
        return {
            inputs: {
                model: getModelName(profile.preset), quant: getQuant(profile.preset),
                modelSpec: formatModelSpec({ totalMiB: s.weights_mib ?? 0, expertMiB: s.expert_weights_mib ?? 0,
                    expertsPerToken: s.experts_per_token ?? 0, expertsPerLayer: s.experts_per_layer ?? 0 }),
                commit: getCommit(),
                engineSha256: createHash('sha256').update(await readFile(getEngineCommand(profile, logs).exe))
                    .digest('hex'),
                hardware: getHardware(firstReport), settings: getSettings(profile.preset, standard, sampling),
                engineReported: { drafter: DRAFTER_MODES[s.drafter ?? 0] ?? '?',
                    draftRule: start.details.draft_rule ?? '?', prefillChunk: s.prefill_chunk },
            },
            load: { date, engine: path.basename(getEngineCommand(profile, logs).exe),
                transfer: await readTransferSpeeds(profile, logs), prompt },
            results,
        };
    } finally {
        await model.unload();
    }
}

/** Gets the tests to run in an engine that started with the report `start`: STANDARD_TESTS, the toggled temperature
 *  being 0.7 if the settings' `temperature` is 0 and else 0, and in profile mode (not `standard`) the engine's
 *  starting number of conversations and rows if they are not among them. Tests without free rows for the drafter's
 *  guesses come first, so that the drafter loads only once. */
function getTests(start: MemoryReport, temperature: number, standard: boolean): TestSettings[] {
    const tests: TestSettings[] = STANDARD_TESTS.map(({ toggleTemperature, ...test }) =>
        toggleTemperature ? { ...test, temperature: temperature ? 0 : 0.7 } : test);
    const own = { concurrency: start.settings.concurrent ?? 1, rows: start.settings.rows ?? 1 };
    if (!standard && !tests.some(t => t.concurrency === own.concurrency && t.rows === own.rows
        && t.temperature === undefined))
        tests.push(own);
    return tests.sort((a, b) => Number(a.rows > a.concurrency) - Number(b.rows > b.concurrency));
}

/** Generates a short answer, after which the drafter's automatic setting has decided for the engine's current
 *  settings, and tells whether the drafter is loaded then. */
async function isDrafterLoadedAfterAnswer(model: LoadedModel, keys: Record<string, string | number>)
    : Promise<boolean> {
    const answer = model.engine.generate(getPromptTokens(model, STANDARD_PROMPTS[0]),
        { maxNew: DRAFTER_DECISION_TOKENS, keys });
    for await (const _ of answer) {
        // (only the tokens' count matters)
    }
    return !!(await model.engine.getMemory()).settings.drafter_loaded;
}

/** Measures the reading of `prompt` after a warm-up: two trials, or three when the first two disagree
 *  (needsTrial). */
async function measurePrompt(model: LoadedModel, prompt: string, keys: Record<string, string | number>)
    : Promise<PromptTrial[]> {
    const drafter = !!(await model.engine.getMemory()).settings.drafter_loaded;
    await readPrompt(model, prompt, keys, 'warm-up');
    const trials: PromptTrial[] = [];
    while (needsTrial(trials)) {
        const { tokens, seconds } = await readPrompt(model, prompt, keys, `trial ${trials.length + 1}`);
        trials.push({ tokens, seconds: roundToMs(seconds), drafter });
        console.log(`  prompt reading${drafter ? ' with the drafter' : ''}, trial ${trials.length}: `
            + `${(tokens / seconds).toFixed(1)} tok/s`);
    }
    return trials;
}

/** Measures generation in the engine's current settings: two trials, or three when the first two disagree
 *  (needsTrial). Gets the test's run and the engine's report from the start of its first measurement. */
async function measureTest(model: LoadedModel, label: string, keys: Record<string, string | number>, date: string)
    : Promise<{ run: TestRun; report: MemoryReport }> {
    const trials: GenTrial[] = [];
    let report: MemoryReport | undefined;
    while (needsTrial(trials)) {
        const trial = await measureGeneration(model, keys, async () => {
            report ??= await model.engine.getMemory();
        });
        trials.push({ ...trial, seconds: roundToMs(trial.seconds) });
        console.log(`  ${label}, trial ${trials.length}: ${(trial.tokens / trial.seconds).toFixed(2)} tok/s`);
    }
    const gpus = getGpus(report!);
    return {
        run: { date, vramPct: getVramPct(report!), trials,
            experts: gpus.every(m => m.uses.experts !== undefined) ? gpus.map(m => getGB(m.uses.experts!))
                : undefined },
        report: report!,
    };
}

/** Tells whether a measurement needs another trial: until there are two, and a third when the first two speeds
 *  differ by more than AGREEMENT. */
function needsTrial(trials: readonly { tokens: number; seconds: number }[]): boolean {
    if (trials.length < 2)
        return true;
    const [a, b] = trials.map(t => t.tokens / t.seconds);
    return trials.length < 3 && Math.abs(a - b) > AGREEMENT * Math.max(a, b);
}

/** Reads `prompt` once, with a marker of its own so that no cached conversation is reused, and gets the engine's
 *  measurement of it: of the whole prompt, or of the chunks read when PROMPT_SECONDS had passed, the reading then
 *  cancelled. */
async function readPrompt(model: LoadedModel, prompt: string, keys: Record<string, string | number>, label: string)
    : Promise<{ tokens: number; seconds: number }> {
    const marker = `[benchmark ${label} ${Date.now().toString(36)}]`;
    const stop = new AbortController();
    let partial: { tokens: number; seconds: number } | undefined;
    for await (const e of model.engine.generate(getPromptTokens(model, `${marker} ${prompt}`),
        { maxNew: 1, keys, signal: stop.signal })) {
        // (the engine reports progress at the end of each chunk, with the time since the request began)
        if (e.type === 'progress' && !partial && e.ms >= PROMPT_SECONDS * 1000 && e.read < e.total) {
            partial = { tokens: e.read, seconds: e.ms / 1000 };
            stop.abort();
        } else if (e.type === 'done') {
            return partial
                ?? { tokens: e.stats.promptTokens - (e.stats.reused ?? 0), seconds: e.stats.promptMs / 1000 };
        }
    }
    throw new Error('The prompt reading ended without statistics.');
}

/**
 *  Measures generation with as many conversations as the engine runs at once, each answering one of
 *  STANDARD_PROMPTS (the next one, after a conversation ends). Time and tokens count only while every conversation
 *  is generating, after the WARMUP, until MEASURE is reached; a conversation that ends is started again. Calls
 *  `onStart` when the measurement starts. Gets the tokens and seconds measured, and the draft counts meanwhile.
 */
async function measureGeneration(model: LoadedModel, keys: Record<string, string | number>,
    onStart: () => Promise<void>): Promise<GenTrial> {
    const report = await model.engine.getMemory();
    const conversations = Math.max(1, report.settings.concurrent ?? 1);
    const stop = new AbortController();
    const generating = new Array<boolean>(conversations).fill(false);
    let phase: 'warm-up' | 'measure' = 'warm-up';
    let tokens = 0, seconds = 0, last: number | undefined, started: Promise<void> | undefined;
    let startError: unknown;
    let statsAtStart: EngineStats | undefined;
    let nextPrompt = 0;
    await Promise.all(generating.map(async (_, i) => {
        while (!stop.signal.aborted) {
            const prompt = getPromptTokens(model, STANDARD_PROMPTS[nextPrompt++ % STANDARD_PROMPTS.length]);
            try {
                for await (const e of model.engine.generate(prompt, { maxNew: getRoom(model, prompt), keys,
                    signal: stop.signal })) {
                    if (e.type === 'token')
                        onToken(i);
                }
            } catch (e) {
                if (!stop.signal.aborted) {
                    stop.abort();
                    throw e;
                }
            }
            generating[i] = false;
            last = undefined;
        }
    }));
    await started;
    if (startError)
        throw startError;
    const drafts = (s?: EngineStats) => [s?.decode?.guesses ?? 0, s?.decode?.kept ?? 0];
    const [drafted0, kept0] = drafts(statsAtStart), [drafted1, kept1] = drafts(model.engine.stats);
    return { tokens, seconds, ...(drafted1 > drafted0
        ? { drafted: drafted1 - drafted0, kept: kept1 - kept0 } : {}) };

    /** Counts a token of conversation `i`: its time since the previous token counts while every conversation is
     *  generating (the first token of an answer only starts its conversation's count). */
    function onToken(i: number) {
        if (stop.signal.aborted)
            return;
        const now = performance.now() / 1000;
        if (!generating[i]) {
            generating[i] = true;
            last = generating.every(Boolean) ? now : undefined;
            return;
        }
        if (last === undefined)
            return;
        seconds += now - last;
        tokens++;
        last = now;
        if (phase === 'warm-up' && seconds >= WARMUP.seconds && tokens >= WARMUP.tokens) {
            phase = 'measure';
            tokens = seconds = 0;
            statsAtStart = model.engine.stats;
            started = onStart().catch(e => {
                startError = e;
                stop.abort();
            });
        } else if (phase === 'measure' && seconds >= MEASURE.seconds && tokens >= MEASURE.tokens) {
            stop.abort();
        }
    }
}

/** Gets the sampling of the benchmark's requests: the preset's, over the model card's, without thinking. */
function getSampling(model: LoadedModel): SamplingRequest {
    return model.getDefaultSampling(false);
}

/** Gets the long prompt (getLongPrompt) whose conversation, with readPrompt's marker, is about `tokens` of the
 *  model's tokens: the fewest words that reach them. */
function getLongPromptOfTokens(model: LoadedModel, tokens: number): string {
    const count = (words: number) => getPromptTokens(model, `[benchmark trial 1 ${Date.now().toString(36)}] `
        + getLongPrompt(words)).length;
    let low = 1, high = 2 * tokens;   // (a word is at least one token)
    while (low < high) {
        const middle = Math.floor((low + high) / 2);
        if (count(middle) >= tokens)
            high = middle;
        else
            low = middle + 1;
    }
    return getLongPrompt(low);
}

/** Gets the prompt tokens of a one-message conversation, without thinking. */
function getPromptTokens(model: LoadedModel, text: string): number[] {
    const conversation = fromOpenAI({ messages: [{ role: 'user', content: text }],
        chat_template_kwargs: { enable_thinking: false } }, model.family);
    return model.tokenizer.encode(model.renderPrompt(conversation), true);
}

/** Gets the most tokens an answer to `prompt` may have: as many as fit in the context, up to 16,384. */
function getRoom(model: LoadedModel, prompt: readonly number[]): number {
    return Math.max(1, Math.min(16384, model.engine.maxContext - prompt.length - 8));
}

/** Gets the percent of the model's weights in the GPUs' memory: their experts and every dense weight (the paged
 *  engines keep the dense weights in the GPUs). The report's expert category also includes drafter experts;
 *  exact main-model residency needs a separate engine counter. */
function getVramPct(report: MemoryReport): number {
    const total = report.settings.weights_mib ?? 0, experts = report.settings.expert_weights_mib ?? 0;
    const gpuExperts = getGpus(report).reduce((sum, m) => sum + (m.uses.experts ?? 0), 0) / 2 ** 20;
    return total > 0 ? Math.round(1000 * (total - experts + gpuExperts) / total) / 10 : 0;
}

/** Reads the speeds the engine measured at its start from its latest start's lines in its log. */
async function readTransferSpeeds(profile: PresetEntry, logs: string): Promise<TransferSpeeds> {
    const log = String(await readFile(getEngineCommand(profile, logs).logFile!, 'utf8'));
    const lastStart = log.lastIndexOf(' engine started: ');
    const start = log.slice(lastStart >= 0 ? Math.max(0, log.lastIndexOf('\n', lastStart)) : 0);
    const find = (pattern: RegExp) => {
        const m = pattern.exec(start);
        return m ? Number(m[1]) : undefined;
    };
    const vram = [...start.matchAll(/'s memory speed: ([\d.]+) GB\/s/g)].map(m => Number(m[1]));
    return {
        ssd: find(/reading the SSD: ([\d.]+) GB\/s/), pcie: find(/link to RAM: ([\d.]+) GB\/s to the GPU/),
        ram: find(/the RAM's speed: ([\d.]+) GB\/s/), ...(vram.length ? { vram } : {}),
    };
}

/** Gets the model's name from the preset's family. */
function getModelName(preset: Preset): string {
    return getFamily(preset) === 'deepseek41' ? 'DeepSeek-V4.1-Flash'
        : preset.arch === 'qwen35moe' ? 'Qwen3.6-35B-A3B'
        : findSizedModel(preset) === 'qwen4' ? 'Qwen4-35B-A3B' : 'Qwen3.8-Flash-Next';
}

/** Gets the quant from the model's file name (or a Strata-era preset's pack folder name), without the model's name;
 *  GGUF quant names in capitals. */
function getQuant(preset: Preset): string {
    const pack = getArg(preset.args, '--pack');
    const source = preset.model ?? (typeof pack === 'string' ? pack : undefined);
    const name = source ? getModelBaseName(source).replace(/^.*?(?=(?:UD-)?I?Q\d|BF16|F16)/i, '') : '?';
    const quant = name.replace(/^(qwen3\.[68](?:-flash-next|-35b-a3b)?|deepseek-v4\.1-flash)-/i, '');
    return /^(i?q\d|bf16|f16)/i.test(quant) ? quant.toUpperCase() : quant;
}

/** Gets the checkout's commit, with `-dirty` when its engine sources have uncommitted changes. */
function getCommit(): string {
    const git = (...args: string[]) => execFileSync('git', ['-C', CHECKOUT, ...args], { encoding: 'utf8' }).trim();
    try {
        return git('rev-parse', '--short=8', 'HEAD') + (git('status', '--porcelain', '--', 'engine') ? '-dirty' : '');
    } catch {
        return '?';
    }
}

/** Gets this PC's description, with the GPUs and the memory the engine was given in its `report`. */
function getHardware(report: MemoryReport): Hardware {
    const os_ = { win32: 'Windows', linux: 'Linux', darwin: 'macOS' }[process.platform as string] ?? process.platform;
    return {
        os: os_, arch: process.arch, cpu: os.cpus()[0]?.model.trim() ?? '?',
        ramTotalGB: getGB(os.totalmem()),
        ramAlloc: getGB((report.settings['memory_mib.ram'] ?? 0) * 2 ** 20),
        gpus: getGpus(report).map(m => ({
            name: m.name ?? m.id, vramGB: getGB(m.total ?? 0),
            ...m.shared ? { sharedGB: getGB(m.shared) } : {}, alloc: getGB(m.setting ?? 0),
        })),
    };
}

/** Gets the GPUs of an engine's report, in its order. */
function getGpus(report: MemoryReport): MemoryInfo[] {
    return report.memories.filter(m => m.id.startsWith('gpu'));
}

/** Gets the settings a benchmark of `preset` ran with, from the preset and the requests' `sampling`. */
function getSettings(preset: Preset, standard: boolean, sampling: Record<string, string | number>)
    : BenchmarkSettings {
    const recorded = splitArgs(preset.args ?? []).filter(([flag]) => !MODEL_FILE_FLAGS.includes(flag)
        && !BENCHMARK_FLAGS.some(([f]) => f === flag) && flag !== '--gpu-mib' && flag !== '--ram-mib');
    return {
        standard, sampling, prompts: 'sp', longPromptTokens: LONG_PROMPT_TOKENS,
        args: recorded.map(([flag, values]) => [flag, ...values.map(v => isPathFlag(flag) ? path.basename(v) : v)]
            .join(' ')),
        env: preset.env ?? {},
    };
}

/** Tells whether `flag` takes a file or folder, whose path a benchmark records by its name alone. */
function isPathFlag(flag: string): boolean {
    const kind = findSetting(flag)?.kind;
    return kind === 'file' || kind === 'folder';
}

/** Rounds `seconds` to the millisecond. */
function roundToMs(seconds: number): number {
    return Math.round(seconds * 1000) / 1000;
}

/** Converts the OS or driver's byte count to GB (2^30 bytes), without rounding. */
function getGB(bytes: number): number {
    return bytes / 2 ** 30;
}

/**
 *  Serves the built benchmarks page and the results to this computer only, opens the page in the browser with the
 *  tests measured in the engine starts of `loadDates` highlighted, and stops serving when Enter is pressed.
 */
async function showResults(loadDates: readonly string[], input: ReturnType<typeof createInterface>) {
    const web = path.join(CHECKOUT, 'app', 'dist');
    if (!existsSync(path.join(web, 'benchmarks.html'))) {
        console.log('\nTo see the results, run "npm run build" in the app folder, then start Strataq and open '
            + 'benchmarks.html at its address.');
        return;
    }
    const server = createServer((req, res) => {
        const urlPath = new URL(req.url ?? '/', 'http://x').pathname;
        const result = urlPath.match(/^\/benchmarks\/(.*)/)?.[1];
        if (!serveFile(res, result === undefined ? findFile(web, urlPath) : findFile(RESULTS, result)))
            res.writeHead(404).end();
    });
    await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
    const { port } = server.address() as AddressInfo;
    const url = `http://127.0.0.1:${port}/benchmarks.html#new=${loadDates.map(getHighlightKey).join(',')}`;
    openInBrowser(url);
    await ask(input, `\nThe results are open in your browser (${url}). Press Enter to stop showing them. `);
    server.close();
}

/** Adds an engine start's measurements to its month's file for its model (addLoad), and lists that file in
 *  `benchmarks/index.json`. Gets the file's path. */
async function saveLoad(inputs: EntryInputs, load: EngineLoad, results: readonly TestResult[]): Promise<string> {
    const file = path.join(RESULTS, load.date.slice(0, 7), `benchmark-results-${inputs.model.toLowerCase()}.json`);
    const contents: BenchmarkFile = existsSync(file) ? JSON.parse(await readFile(file, 'utf8'))
        : { format: BENCHMARK_FORMAT, version: BENCHMARK_VERSION, entries: [] };
    if (contents.format !== BENCHMARK_FORMAT || contents.version !== BENCHMARK_VERSION)
        throw new Error(`${file} has another format; move it away to start a new one.`);
    addLoad(contents, inputs, load, results);
    await writeJson(file, contents);
    const months = (await readdir(RESULTS, { withFileTypes: true })).filter(d => d.isDirectory()).map(d => d.name);
    const files: string[] = [];
    for (const month of months.sort())
        files.push(...(await readdir(path.join(RESULTS, month))).filter(f => /^benchmark-results-.+\.json$/.test(f))
            .sort().map(f => `${month}/${f}`));
    await writeJson(path.join(RESULTS, 'index.json'), {
        '//': "this helps serve benchmarks in ../app/benchmarks.html which can't ask web server for this list",
        files,
    } satisfies BenchmarkIndex);
    return file;
}

/** Writes `value` as indented JSON, replacing the file safely. */
async function writeJson(file: string, value: unknown) {
    await mkdir(path.dirname(file), { recursive: true });
    await writeFile(`${file}.tmp`, JSON.stringify(value, null, 2) + '\n');
    await rename(`${file}.tmp`, file);
}

void main();

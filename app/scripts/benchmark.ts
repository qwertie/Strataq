/**
 *  Records a standard benchmark of one or more model configurations into the checkout's `benchmarks/` folder, which
 *  the benchmarks page (benchmarks.html) shows. Double-click Run-benchmark.cmd (Windows) or run ./Run-benchmark.sh
 *  (Linux) in the checkout to be asked which model configurations to use and with which settings, or give them here:
 *
 *      npm run benchmark -- [CONFIG ...] [--standard | --own-settings] [--user-data DIR]
 *          [--tests LIST | --tests-file FILE] [--unload-between] [--trials N] [--cool-seconds N]
 *          [--no-stay-awake]
 *
 *  A CONFIG is the name of a model configuration in the user data folder (--user-data, default: the checkout's
 *  `user-data`) or the path of a model configuration file. --standard uses its model, engine and memory with the
 *  standard settings (NEW_MODEL_CONFIG's, with every "hack" off: HACKS_OFF); --own-settings uses all of its own
 *  settings. Without either, it asks when the two differ.
 *
 *  Each model configuration's engine starts once (see --unload-between) and measures a battery of tests: the speed of
 *  generation with a number of conversations at once, each answering one of the standard prompts after a warm-up,
 *  and of reading a long prompt, with the drafter and without. Each measurement runs twice, or three times when the
 *  first two differ by more than 1%; --trials 1 or 2 runs that many instead, which is faster but noisier. The tests
 *  without draft rows run first, so that the drafter loads only once. The battery needs the paged engines' live row
 *  and drafter controls; Qwen3.6's engine does not expose them.
 *
 *  A GPU that grows hot runs slower, so a long battery can make later tests look worse than earlier ones.
 *  --cool-seconds N waits N seconds before each trial but the battery's first, prompt reading's trials included, to
 *  give the fans time to cool it down. Run without a CONFIG, it asks for the trials and the wait.
 *
 *  It keeps the computer awake while it runs (--stay-awake, the default), so that a long battery is not cut short
 *  by the computer's idle timer; --no-stay-awake leaves the timer alone. Closing a laptop's lid still puts it to
 *  sleep. Ctrl+C stops the benchmark and its engine.
 *
 *  Right after each start of the engine, it warns loudly if the engine got so little memory that the run is hobbled
 *  (findHobbles): most often another program holds the memory. The run goes on, and the benchmarks page marks its
 *  results with ⚠ and hides them by default.
 *
 *  A test is C conversations at once and D draft rows (rows for the drafter's guesses), and may change settings.
 *  The standard battery is 1+0, 1+2, 1+7, 2+0, 2+6, 2+6 at another temperature (0, or 0.7 if the model
 *  configuration's is 0), 3+0, 3+5, 4+0 and 4+4, and the model configuration's own test if it is not among them: the
 *  engine's starting conversations, with its starting draft rows if the drafter is not off. --tests or --tests-file
 *  runs exactly the tests given:
 *
 *      --tests 1+0,2+6,2+6@temperature=0@lookahead=3
 *      --tests-file battery.json      [{ "concurrency": 2, "rows": 8, "set": { "temperature": 0 } }, ...]
 *
 *  where `rows` is C + D. A setting is a request key, such as temperature, top_p or top_k, or one of the engine's
 *  settings (its --list-settings). A test's engine settings change before it runs, and change back after it. A
 *  setting that cannot change while the engine runs needs --unload-between, which starts the engine anew for
 *  each test with that test's such settings as arguments.
 *
 *  A test with more conversations than the engine holds in graphics memory by default (its vram-conversations)
 *  raises that limit for itself. Run without a CONFIG, it asks first whether to do so or to skip such tests.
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
    addLoad, BENCHMARK_FORMAT, BENCHMARK_VERSION, findHobbles, formatModelSpec, formatTest, getHighlightKey,
    HACKS_OFF, LONG_PROMPT_TOKENS, STANDARD_PROMPTS,
    type AnswerPrint, type BenchmarkFile, type BenchmarkIndex, type BenchmarkSettings, type EngineLoad,
    type EntryInputs,
    type GenTrial, type Hardware, type ModelWeights, type PromptTrial, type TestResult, type TestRun,
    type TestSettings, type TransferSpeeds,
} from '../src/base/benchmarks.ts';
import { type SamplingRequest } from '../src/base/dialects.ts';
import { findModelFamily, readCatalog } from '../src/downloads/catalog.ts';
import {
    type EngineSetting, type EngineStatus, type LiveValues, type MemoryInfo, type MemoryReport,
} from '../src/base/engine-types.ts';
import {
    getArg, getFamily, NEW_MODEL_CONFIG, setArg, splitArgs, type ModelConfig, type ModelConfigEntry,
} from '../src/base/model-configs.ts';
import { findSizedModel } from '../src/base/model-sizes.ts';
import { findSetting, getNumber } from '../src/base/settings.ts';
import { EngineRefusal } from '../src/engine/engine.ts';
import { getEngineSettings } from '../src/engine/engine-help.ts';
import { findModel, getEngineCommand } from '../src/engine/launch.ts';
import { getBitsPerWeight, getShardPaths, readGguf } from '../src/packs/gguf.ts';
import { getModelBaseName, readModelName } from '../src/packs/packs.ts';
import { getSamplingKeys, LoadedModel } from '../src/server/model.ts';
import { findFile, openInBrowser, serveFile } from '../src/server/http.ts';
import { ModelConfigStore } from '../src/server/model-config-store.ts';
import { getCheckoutEngineFolders, getCheckoutFolders } from '../src/server/user-folders.ts';
import {
    checkTests, getStandardTests, getStartValues, parseTestList, routeSettings,
} from './benchmark/battery.ts';
import {
    makeCoolDown, MOST_COOL_SECONDS, MOST_TRIALS, needsTrial, readPace, tryReadWholeNumber, type CoolDown, type Pace,
} from './benchmark/pace.ts';
import {
    generateAnswer, getAnswerPrint, getGreedyKeys, getLongPromptOfTokens, getPromptTokens, getRoom,
    readLatestStartLog,
} from './common/engine-runs.ts';
import { startStayingAwake, type LetSleep } from './common/stay-awake.ts';

/** The checkout's folder, where `benchmarks/` is. */
const CHECKOUT = path.resolve(import.meta.dirname, '../..');
const RESULTS = path.join(CHECKOUT, 'benchmarks');
/** The catalog of the models Strataq can download, which names the model's family. */
const CATALOG = path.join(CHECKOUT, 'data', 'downloadable-models.json');
/** The warm-up before generation is measured: at least this long and this many tokens. */
const WARMUP = { seconds: 5, tokens: 100 };
/** One trial's generation measurement: at least this long and this many tokens. */
const MEASURE = { seconds: 20, tokens: 1000 };
/** The time after which prompt reading stops at the end of its current chunk, so that a slow PC does not spend
 *  minutes reading the whole long prompt; the speed then counts the chunks read. */
const PROMPT_SECONDS = 30;
/** The flags of the model's files, which a benchmark records as its quant instead. */
const MODEL_FILE_FLAGS = ['--pack', '--native', '--ple-gguf', '--mtp'];
/** The flags the standard settings keep from the model configuration: the model's files and the machine's memory and
 *  GPUs. */
const STANDARD_KEPT_FLAGS = [...MODEL_FILE_FLAGS, '--eos', '--gpu-mib', '--ram-mib', '--vram-reserve-mib',
    '--expert-profile', '--layer-split', '--split-device'];
/** The flags every benchmark sets: no picture reading, no conversations saved at the end, the memories' speeds
 *  measured at start. */
const BENCHMARK_FLAGS: [string, string][] = [['--vision', 'off'], ['--save-on-shutdown', 'off'],
    ['--measure-memory', '1']];
/** The tokens of an answer after which the drafter's automatic setting has decided for new settings (it decides
 *  after 50). */
const DRAFTER_DECISION_TOKENS = 100;
/** The tokens of each answer that EngineLoad.answers fingerprints. */
const ANSWER_CHECK_TOKENS = 64;

/** A model configuration to benchmark, as getBenchmarkModelConfig prepares it, whether that has the standard
 *  settings, and the battery the caller gave (absent for the standard battery) with the engine's list of its settings,
 *  by which the tests' settings reach the engine (routeSettings). */
interface Plan {
    entry: ModelConfigEntry;
    standard: boolean;
    tests?: TestSettings[];
    engineSettings: EngineSetting[];
    /** Whether a test with more conversations than the engine holds in graphics memory raises that limit
     *  (`vram-conversations`) instead of being skipped. */
    raiseVramLimit: boolean;
}

/** The command-line options that planning a benchmark reads. */
interface Options {
    'standard'?: boolean;
    'own-settings'?: boolean;
    'tests'?: string;
    'tests-file'?: string;
    'unload-between'?: boolean;
    'trials'?: string;
    'cool-seconds'?: string;
    'logs': string;
}

/** What one start of the engine measured: its entry's inputs, the start's measurements and its tests'. */
interface Measurement {
    inputs: EntryInputs;
    load: EngineLoad;
    results: TestResult[];
}

async function main() {
    const { values: o, positionals } = parseArgs({
        allowPositionals: true,
        options: {
            'standard': { type: 'boolean' },
            'own-settings': { type: 'boolean' },
            'user-data': { type: 'string', default: getCheckoutFolders().userData },
            'logs': { type: 'string', default: path.join(os.tmpdir(), 'strataq-benchmark-logs') },
            'tests': { type: 'string' },
            'tests-file': { type: 'string' },
            'unload-between': { type: 'boolean' },
            'trials': { type: 'string' },
            'cool-seconds': { type: 'string' },
            'stay-awake': { type: 'boolean' },      // (accepted and ignored: it is the default, and --no-stay-awake
                                                    //  is what turns it off)
            'no-stay-awake': { type: 'boolean' },
            'no-browser': { type: 'boolean' },
            'help': { type: 'boolean' },
        },
    });
    if (o.help || (o.standard && o['own-settings']) || (o.tests !== undefined && o['tests-file'] !== undefined)) {
        // The usage is this file's first comment
        console.log(String(await readFile(import.meta.filename, 'utf8')).split('*/')[0]
            .replace(/^\/\*\*\n|^ \*(?: {1,2})?/gm, ''));
        process.exit(o.help ? 0 : 1);
    }
    let pace: Pace;
    try {
        pace = readPace(o.trials, o['cool-seconds']);
    } catch (e) {
        console.log((e as Error).message);
        process.exit(1);
    }
    const store = new ModelConfigStore(o['user-data']);
    const input = createInterface({ input: process.stdin, output: process.stdout });
    const letSleep = o['no-stay-awake'] ? () => undefined : startBenchmarkStayingAwake();
    stopOnCtrlC(input, letSleep);
    try {
        const configs = positionals.length ? await Promise.all(positionals.map(p => store.getByNameOrFile(p)))
            : await askConfigs(store, input);
        const raiseVramLimit = positionals.length > 0 || await askChoice(input, 'Tests run up to 4 conversations '
            + 'at once, which may be more than fit in graphics memory by default. (1) Raise that limit so that every '
            + 'test runs, or (2) keep it and skip the tests that do not fit?') === 1;
        if (!positionals.length)
            pace = await askPace(input, o, pace);
        const plans = await planBenchmarks(configs, o, input, raiseVramLimit).catch((e: Error) => {
            console.log(e.message);
            process.exit(1);
        });
        const newLoads: string[] = [];
        for (const plan of plans) {
            const name = plan.entry.name;
            console.log(`\n${name}: ${plan.standard ? 'standard' : 'its own'} settings`);
            for await (const { inputs, load, results } of runBenchmark(plan, o.logs, !!o['unload-between'], pace)) {
                const file = await saveLoad(inputs, load, results);
                newLoads.push(load.date);
                console.log(`${name}: saved in ${path.relative(CHECKOUT, file)}`);
            }
        }
        if (process.stdin.isTTY && !o['no-browser'])
            await showResults(newLoads, input);
        else
            console.log('\nTo see every result, start Strataq and open benchmarks.html at its address '
                + '(http://127.0.0.1:8080/benchmarks.html by default).');
    } finally {
        input.close();
        letSleep();
    }
}

/** The model the benchmark is loading or has loaded, which Ctrl+C unloads (stopOnCtrlC). */
let loadedModel: Promise<LoadedModel> | undefined;

/**
 *  Makes Ctrl+C stop the benchmark: it unloads the engine (after the engine has started, if it is starting, as a
 *  start cannot be cancelled), lets the computer sleep again and exits; a second Ctrl+C exits at once, leaving the
 *  engine to end when it sees the end of its input. The question reader `input` keeps a terminal in raw mode, where Ctrl+C reaches it as a key rather
 *  than as a signal to the program and its engine: without this, the key would only close the reader, and the run
 *  would go on.
 */
function stopOnCtrlC(input: ReturnType<typeof createInterface>, letSleep: LetSleep) {
    let stopping = false;
    input.on('SIGINT', stop);
    process.on('SIGINT', stop);   // (when the input is not a terminal)

    async function stop() {
        if (stopping) {
            console.log('Stopped without waiting for the engine, which may go on running for a while.');
            process.exit(130);
        }
        stopping = true;
        console.log(`\nStopping the benchmark${loadedModel ? ' and its engine, after it has started' : ''}... `
            + '(Ctrl+C again to stop at once)');
        await loadedModel?.then(model => model.unload()).catch(() => undefined);
        letSleep();
        process.exit(130);
    }
}

/** Plans the benchmark of each of `configs`: with which settings (chooseSettings) and which tests. Throws if the
 *  battery that the options give is faulty, or needs --unload-between without it. */
async function planBenchmarks(configs: readonly ModelConfigEntry[], o: Options,
    input: ReturnType<typeof createInterface>, raiseVramLimit: boolean): Promise<Plan[]> {
    const battery = await readBattery(o);
    const plans: Plan[] = [];
    for (const entry of configs) {
        const standard = await chooseSettings(entry, o, input), benchmarked = getBenchmarkModelConfig(entry, standard);
        const engineSettings = battery === undefined ? []
            : await getEngineSettings(getEngineCommand(benchmarked, o.logs, getCheckoutEngineFolders()));
        plans.push({ entry: benchmarked, standard, engineSettings, raiseVramLimit,
            tests: battery === undefined ? undefined : checkTests(battery, engineSettings, !!o['unload-between']) });
    }
    return plans;
}

/** Keeps the computer awake until the returned function is called, and says so, because a benchmark that waits
 *  for the GPU to cool can leave the computer untouched for an hour. */
function startBenchmarkStayingAwake(): LetSleep {
    console.log('Keeping the computer awake until the benchmark ends; --no-stay-awake turns that off.');
    return startStayingAwake('Strataq is measuring the speed of a model');
}

/** Reads the battery that --tests or --tests-file gives, in the form of a battery file; undefined for the standard
 *  battery. */
async function readBattery(o: Options): Promise<unknown> {
    const file = o['tests-file'];
    if (file === undefined)
        return o.tests === undefined ? undefined : parseTestList(o.tests);
    const text = await readFile(file, 'utf8');
    try {
        return JSON.parse(text);
    } catch (e) {
        throw new Error(`${file} is not JSON: ${(e as Error).message}`);
    }
}

/** Asks which of `store`'s model configurations to benchmark; exits when there are none. */
async function askConfigs(store: ModelConfigStore, input: ReturnType<typeof createInterface>)
    : Promise<ModelConfigEntry[]> {
    const configs = (await store.list()).filter(e => !e.error);
    if (!configs.length) {
        console.log(`There are no model configurations in ${store.folder}. Create one on Strataq's Models page `
            + 'first.');
        process.exit(1);
    }
    console.log('Model configurations:');
    for (const [i, entry] of configs.entries())
        console.log(`  ${i + 1}. ${entry.name}`);
    for (;;) {
        const answer = await ask(input, 'Which model configuration(s) to benchmark? Type a number, or several '
            + 'separated by commas: ');
        const numbers = answer.split(',').map(s => Number(s.trim()));
        if (numbers.length && numbers.every(n => Number.isInteger(n) && n >= 1 && n <= configs.length))
            return numbers.map(n => configs[n - 1]);
        console.log(`Please type numbers from 1 to ${configs.length}.`);
    }
}

/** Decides whether `entry` runs with the standard settings: as the options say, or as the user answers when
 *  its own settings differ from the standard ones. */
async function chooseSettings(entry: ModelConfigEntry, o: Options, input: ReturnType<typeof createInterface>)
    : Promise<boolean> {
    if (o.standard || o['own-settings'])
        return !!o.standard;
    const describe = (standard: boolean) => {
        const p = getBenchmarkModelConfig(entry, standard).config;
        return JSON.stringify([splitArgs(p.args ?? []).map(a => a.join(' ')).sort(), p.sampling]);
    };
    if (describe(true) === describe(false))
        return true;
    return await askChoice(input, `${entry.name}: use (1) the standard settings or (2) its own?`) === 1;
}

/** Asks about whichever of --trials and --cool-seconds the command line left out: how many trials each measurement
 *  runs, and how long to wait between trials for the GPU to cool down. */
async function askPace(input: ReturnType<typeof createInterface>, o: Options, pace: Pace): Promise<Pace> {
    let { trials, coolSeconds } = pace;
    if (o.trials === undefined) {
        const choice = await askChoice(input, 'Each measurement runs twice, or three times when the two differ. '
            + '(1) Keep the two or three, or (2) run it once instead, which is faster but noisier?');
        trials = choice === 2 ? 1 : MOST_TRIALS;
    }
    if (o['cool-seconds'] === undefined)
        coolSeconds = await askSeconds(input, 'A GPU runs slower as it grows hot, which makes later tests look '
            + 'worse. How many seconds should it wait before each trial, so that the fans cool it down? Type a '
            + 'number of seconds (0 by default, for no wait): ');
    return { trials, coolSeconds };
}

/** Asks `question` until the answer is a whole number of seconds from 0 to MOST_COOL_SECONDS (an empty answer
 *  being 0), and gets it. */
async function askSeconds(input: ReturnType<typeof createInterface>, question: string): Promise<number> {
    for (;;) {
        const answer = (await ask(input, question)).trim();
        const seconds = tryReadWholeNumber(answer === '' ? '0' : answer, 0, MOST_COOL_SECONDS);
        if (seconds !== undefined)
            return seconds;
        console.log(`Please type a whole number of seconds from 0 to ${MOST_COOL_SECONDS}.`);
    }
}

/** Asks `question`, which must offer a choice written as "(1) ... or (2) ...", and gets the number chosen; it
 *  adds the request to type one of them, and keeps asking until it gets one. Pressing Enter chooses 1, so the
 *  first choice of every such question should be the one most runs want. */
async function askChoice(input: ReturnType<typeof createInterface>, question: string): Promise<1 | 2> {
    for (;;) {
        const answer = (await ask(input, `${question} Type 1 or 2 (1 by default): `)).trim();
        if (answer === '' || answer === '1')
            return 1;
        if (answer === '2')
            return 2;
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

/** Gets the model configuration a benchmark of `entry` starts: its own settings or the standard ones (its model,
 *  engine and memory, the rest NEW_MODEL_CONFIG's and HACKS_OFF, and for a Qwen model of the paged engine, no
 *  saving of the expert profile), with BENCHMARK_FLAGS. */
function getBenchmarkModelConfig(entry: ModelConfigEntry, standard: boolean): ModelConfigEntry {
    const config = structuredClone(entry.config);
    if (standard) {
        config.args = splitArgs(config.args ?? []).filter(([flag]) => STANDARD_KEPT_FLAGS.includes(flag))
            .flatMap(([flag, values]) => [flag, ...values]).concat(NEW_MODEL_CONFIG.args, HACKS_OFF);
        config.sampling = { ...NEW_MODEL_CONFIG.sampling };
        if (config.arch === 'qwen4exp')     // the standard prompts must not reshape the ranking learned from real use
            config.args = setArg(config.args, '--save-expert-profile', '0');
    }
    for (const [flag, value] of BENCHMARK_FLAGS)
        config.args = setArg(config.args, flag, value);
    return { ...entry, config };
}

/**
 *  Measures the tests of `plan`, or the standard battery (getStandardTests) if it has none: in one start of the
 *  engine, or with `restart` in a start of its own for each test, which gets the settings of the test that cannot
 *  change while the engine runs as arguments. The wait for the GPU to cool (pace.coolSeconds) spans the starts, so
 *  that every trial but this battery's first waits. Yields each start's measurements.
 */
async function* runBenchmark(plan: Plan, logs: string, restart: boolean, pace: Pace): AsyncGenerator<Measurement> {
    let battery = plan.tests;
    const coolDown = makeCoolDown(pace);
    for (let i = 0; i < (restart ? battery?.length ?? 1 : 1); i++) {
        const args = restart && battery ? routeSettings(battery[i].set, plan.engineSettings).restart : {};
        const measured = await measureInEngine(plan, args, logs, pace, coolDown, (start, temperature) => {
            battery ??= getStandardTests(start, temperature);
            return restart ? [battery[i]] : battery;
        });
        if (measured)
            yield measured;
    }
}

/**
 *  Starts the engine of `plan` with the extra arguments `args` (by setting name), measures the tests that
 *  `chooseTests` chooses for it and stops it. `chooseTests` gets the engine's report at start and the temperature
 *  of its requests. A test that leaves rows free for the drafter's guesses runs only if the drafter loads (as its
 *  setting and the GPUs' memory decide); prompt reading is measured before the first test without such rows and
 *  before the first with them. `pace` says how many trials a measurement runs, and `coolDown` waits for the GPU to
 *  cool before each trial. Gets the entry's inputs, the engine start's measurements and the tests', or undefined if
 *  no test could run.
 */
async function measureInEngine(plan: Plan, args: Record<string, string | number>, logs: string, pace: Pace,
    coolDown: CoolDown,
    chooseTests: (start: MemoryReport, temperature: number) => TestSettings[]): Promise<Measurement | undefined> {
    const { entry, standard } = plan;
    const date = new Date().toISOString();
    const argText = Object.entries(args).map(([name, value]) => `--${name} ${value}`).join(' ');
    console.log(`  starting the engine${argText && ` with ${argText}`} and waiting for its experts to load`);
    const model = await (loadedModel = LoadedModel.load(getModelConfigWithArgs(entry, args), logs,
        getCheckoutEngineFolders()));
    try {
        warnIfHobbled(await model.engine.getMemory());
        const sampling = getSamplingKeys(getSampling(model));
        await model.engine.waitForExperts();
        const start = await model.engine.getMemory();
        const answers = await getGreedyAnswers(model);
        const tests = chooseTests(start, Number(sampling.temperature ?? 0));
        const routed = tests.map(t => routeSettings(t.set, plan.engineSettings));
        const restore = getStartValues(start, routed.slice(0, -1).flatMap(r => Object.keys(r.live)));
        const longPrompt = getLongPromptOfTokens(model, LONG_PROMPT_TOKENS,   // (after readPrompt's marker)
            `[benchmark trial 1 ${Date.now().toString(36)}] `);
        const prompt: PromptTrial[] = [];
        const results: TestResult[] = [], warnings: string[] = [];
        // Prompt trials are shared by drafter state. Settings that affect prefill need --unload-between
        // for separate prompt measurements.
        const promptMeasured = new Set<boolean>();
        let drafterTests = start.settings.drafter !== 'off';   // (also without a drafter)
        let firstReport: MemoryReport | undefined;
        for (const [i, test] of tests.entries()) {
            const label = formatTest(test), drafts = test.rows > test.concurrency;
            const keys = { ...sampling, ...routed[i].request };
            if (drafts && !drafterTests)
                continue;
            const vramLimit = Math.max(test.concurrency, getNumber(start.settings['vram-conversations']) ?? 0);
            const changed = await model.engine.changeSettings({ ...restore, concurrent: test.concurrency,
                rows: test.rows, lookahead: test.rows - test.concurrency,
                ...plan.raiseVramLimit ? { 'vram-conversations': vramLimit } : {},
                drafter: drafts ? start.settings.drafter ?? 'off' : 'off', ...routed[i].live }).catch((e: unknown) => {
                if (!(e instanceof EngineRefusal))
                    throw e;
                console.log(`  ${label}: skipped; the engine refused its settings: ${e.message}`);
            });
            if (!changed)
                continue;
            if (changed.shortfall) {
                warnings.push(`${label}: ${changed.shortfall}`);
                warnLoudly([`WARNING: ${warnings.at(-1)}`]);
            }
            if (changed.settings.concurrent !== test.concurrency || changed.settings.rows !== test.rows) {
                console.log(`  ${label}: skipped; the engine took ${changed.settings.concurrent} conversations and `
                    + `${changed.settings.rows} rows`);
                continue;
            }
            if (!promptMeasured.has(drafts)) {
                if (drafts && !await isDrafterLoadedAfterAnswer(model, keys)) {
                    console.log('  the drafter did not load, so the tests with drafts are skipped');
                    drafterTests = false;
                    continue;
                }
                prompt.push(...await measurePrompt(model, longPrompt, keys, pace, coolDown));
                promptMeasured.add(drafts);
            }
            const { run, report } = await measureTest(model, label, keys, date, pace, coolDown);
            firstReport ??= report;
            results.push({ test, run });
        }
        if (!firstReport) {
            console.log('  no test could run in this start of the engine');
            return undefined;
        }
        const s = start.settings;
        const engineExe = getEngineCommand(entry, logs, getCheckoutEngineFolders()).exe;
        return {
            inputs: {
                model: await findModelName(entry),
                ...await findQuant(entry, model.engine.info.converted_to_8_bit === true),
                modelSpec: formatModelSpec(getModelWeights(s)),
                commit: getCommit(),
                engineSha256: createHash('sha256').update(await readFile(engineExe)).digest('hex'),
                hardware: getHardware(firstReport), settings: getSettings(entry.config, standard, sampling),
                engineReported: { drafter: String(s.drafter ?? '?'), draftRule: String(s['draft-rule'] ?? '?'),
                    prefillChunk: getNumber(s['prefill-chunk']) },
            },
            load: { date, engine: path.basename(engineExe),
                transfer: await readTransferSpeeds(entry, logs), prompt, answers,
                ...warnings.length ? { warnings } : {} },
            results,
        };
    } finally {
        await model.unload();
        loadedModel = undefined;
    }
}

/** Warns loudly when the engine that just started got so little memory that its run is hobbled (findHobbles). */
function warnIfHobbled(report: MemoryReport) {
    const hobbles = findHobbles(getHardware(report), undefined, getModelWeights(report.settings));
    if (!hobbles.length)
        return;
    warnLoudly(['WARNING: the engine got too little memory, so this run will be slower than this computer can be:',
        ...hobbles.map(h => `  - ${h}`),
        'Unless the model configuration sets --gpu-mib or --ram-mib, the engine takes the memory that is free when it',
        'starts, so another program probably holds the rest: another engine, Strataq with a model loaded, or a game.',
        'nvidia-smi lists the programs that use an NVIDIA card\'s memory; on Windows, Task Manager\'s Details tab',
        'does too (its "Dedicated GPU memory" column).',
        'Press Ctrl+C to stop, close those programs, and run the benchmark again. If you let it go on, the benchmarks',
        'page marks its results with ⚠ and hides them until "Show hobbled runs" is ticked.']);
}

/** Prints `lines` so that they stand out among the run's other lines: framed and, in a terminal, in yellow. */
function warnLoudly(lines: readonly string[]) {
    const bar = '!'.repeat(112), text = ['', bar, ...lines.map(line => `!! ${line}`), bar, ''].join('\n');
    console.log(process.stdout.isTTY ? `\x1b[1;33m${text}\x1b[0m` : text);
}

/** Gets the sizes of the model's weights from the settings of the engine's report. */
function getModelWeights(s: LiveValues): ModelWeights {
    return { totalMiB: getNumber(s.weights_mib) ?? 0, expertMiB: getNumber(s.expert_weights_mib) ?? 0,
        expertsPerToken: getNumber(s.experts_per_token) ?? 0, expertsPerLayer: getNumber(s.experts_per_layer) ?? 0 };
}

/** Gets `entry` with the engine arguments `args` (by setting name) set. */
function getModelConfigWithArgs(entry: ModelConfigEntry, args: Record<string, string | number>): ModelConfigEntry {
    return { ...entry, config: { ...entry.config, args: Object.entries(args)
        .reduce((all, [name, value]) => setArg(all, `--${name}`, String(value)), entry.config.args ?? []) } };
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

/** Gets the fingerprints of the model's greedy answers to STANDARD_PROMPTS (EngineLoad.answers), and prints their
 *  hashes. */
async function getGreedyAnswers(model: LoadedModel): Promise<AnswerPrint[]> {
    const keys = getGreedyKeys(model), answers: AnswerPrint[] = [];
    for (const prompt of STANDARD_PROMPTS)
        answers.push(getAnswerPrint((await generateAnswer(model, prompt, ANSWER_CHECK_TOKENS, keys)).text));
    console.log(`  greedy answers: ${answers.map(a => a.hash).join(' ')}`);
    return answers;
}

/** Measures the reading of `prompt`, as many trials as `pace` asks for (needsTrial): an unmeasured warm-up read
 *  first, then each trial after a wait for the GPU to cool (coolDown). */
async function measurePrompt(model: LoadedModel, prompt: string, keys: Record<string, string | number>, pace: Pace,
    coolDown: CoolDown): Promise<PromptTrial[]> {
    const drafter = !!(await model.engine.getMemory()).settings.drafter_loaded;
    await readPrompt(model, prompt, keys, 'warm-up');
    const trials: PromptTrial[] = [];
    while (needsTrial(trials, pace)) {
        await coolDown();
        const { tokens, seconds } = await readPrompt(model, prompt, keys, `trial ${trials.length + 1}`);
        trials.push({ tokens, seconds: roundToMs(seconds), drafter });
        console.log(`  prompt reading${drafter ? ' with the drafter' : ''}, trial ${trials.length}: `
            + `${(tokens / seconds).toFixed(1)} tok/s`);
    }
    return trials;
}

/** Measures generation in the engine's current settings: as many trials as `pace` asks for (needsTrial), each after
 *  a wait for the GPU to cool (coolDown). Gets the test's run and the engine's report from the start of its first
 *  measurement. */
async function measureTest(model: LoadedModel, label: string, keys: Record<string, string | number>, date: string,
    pace: Pace, coolDown: CoolDown): Promise<{ run: TestRun; report: MemoryReport }> {
    const trials: GenTrial[] = [];
    let report: MemoryReport | undefined;
    while (needsTrial(trials, pace)) {
        await coolDown();
        const trial = await measureGeneration(model, keys, async () => {
            report ??= await model.engine.getMemory();
        });
        trials.push({ ...trial, seconds: roundToMs(trial.seconds) });
        console.log(`  ${label}, trial ${trials.length}: ${(trial.tokens / trial.seconds).toFixed(2)} tok/s`);
    }
    const gpus = getGpus(report!), hardware = getHardware(report!);
    return {
        run: { date, vramPct: getVramPct(report!), trials,
            experts: gpus.every(m => m.uses.experts !== undefined) ? gpus.map(m => getGiB(m.uses.experts!))
                : undefined,
            ramAlloc: hardware.ramAlloc, gpuAlloc: hardware.gpus.map(g => g.alloc) },
        report: report!,
    };
}

/** Reads `prompt` once, with a marker of its own so that no cached conversation is reused, and gets the engine's
 *  measurement of it: of the whole prompt, or of the chunks read when PROMPT_SECONDS had passed, the reading then
 *  cancelled. */
async function readPrompt(model: LoadedModel, prompt: string, keys: Record<string, string | number>, label: string)
    : Promise<{ tokens: number; seconds: number }> {
    const marker = `[benchmark ${label} ${Date.now().toString(36)}]`;
    const stop = new AbortController();
    let partial: { tokens: number; seconds: number } | undefined;
    let start: { tokens: number; at: number } | undefined;   // where the engine began to read
    for await (const e of model.engine.generate(getPromptTokens(model, `${marker} ${prompt}`),
        { maxNew: 1, keys, signal: stop.signal })) {
        if (e.type === 'progress') {
            start ??= { tokens: e.read, at: performance.now() };
            const seconds = (performance.now() - start.at) / 1000;
            if (!partial && seconds >= PROMPT_SECONDS && e.read < e.total) {
                partial = { tokens: e.read - start.tokens, seconds };
                stop.abort();
            }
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
    const conversations = Math.max(1, getNumber(report.settings.concurrent) ?? 1);
    const stop = new AbortController();
    const generating = new Array<boolean>(conversations).fill(false);
    let phase: 'warm-up' | 'measure' = 'warm-up';
    let tokens = 0, seconds = 0, last: number | undefined, started: Promise<void> | undefined;
    let startError: unknown;
    let statsAtStart: EngineStatus | undefined;
    let nextPrompt = 0;
    await Promise.all(generating.map(async (_, i) => {
        while (!stop.signal.aborted) {
            const prompt = getPromptTokens(model, STANDARD_PROMPTS[nextPrompt++ % STANDARD_PROMPTS.length]);
            try {
                for await (const e of model.engine.generate(prompt, { maxNew: getRoom(model, prompt, 16384), keys,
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
    const drafts = (s?: EngineStatus) => [s?.decode?.guesses ?? 0, s?.decode?.kept ?? 0];
    const [drafted0, kept0] = drafts(statsAtStart), [drafted1, kept1] = drafts(model.engine.status);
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
            statsAtStart = model.engine.status;
            started = onStart().catch(e => {
                startError = e;
                stop.abort();
            });
        } else if (phase === 'measure' && seconds >= MEASURE.seconds && tokens >= MEASURE.tokens) {
            stop.abort();
        }
    }
}

/** Gets the sampling for benchmark requests: configured defaults over the model card, without thinking. */
function getSampling(model: LoadedModel): SamplingRequest {
    return model.getDefaultSampling(false);
}

/** Gets the percent of the model's weights in the GPUs' memory: their experts and every dense weight (the paged
 *  engines keep the dense weights in the GPUs). The report's expert category also includes drafter experts;
 *  exact main-model residency needs a separate engine counter. */
function getVramPct(report: MemoryReport): number {
    const total = getNumber(report.settings.weights_mib) ?? 0;
    const experts = getNumber(report.settings.expert_weights_mib) ?? 0;
    const gpuExperts = getGpus(report).reduce((sum, m) => sum + (m.uses.experts ?? 0), 0) / 2 ** 20;
    return total > 0 ? Math.round(1000 * (total - experts + gpuExperts) / total) / 10 : 0;
}

/** Reads the speeds the engine measured at its start from its latest start's lines in its log. */
async function readTransferSpeeds(entry: ModelConfigEntry, logs: string): Promise<TransferSpeeds> {
    const start = await readLatestStartLog(entry, logs);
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

/** Finds the model's name: its family's id in the download catalog (`DeepSeek-V4.1-Flash-1214`; 1017 keeps the
 *  plain `DeepSeek-V4.1-Flash` of the results recorded before 1214), or else a guess from the model
 *  configuration's family. */
async function findModelName(entry: ModelConfigEntry): Promise<string> {
    const model = await findModel(entry);
    const family = model && 'file' in model ? findModelFamily(await readCatalog(CATALOG), model.file, model.arch,
        await readModelName(model.file).catch(() => undefined)) : undefined;
    const config = entry.config;
    return family?.id ?? (getFamily(config) === 'deepseek41' ? 'DeepSeek-V4.1-Flash'
        : getFamily(config) === 'nemochonk' ? 'Mistral-5-Nano'
        : config.arch === 'qwen35moe' ? 'Qwen3.6-35B-A3B'
        : findSizedModel(config) === 'qwen4' ? 'Qwen4-35B-A3B' : 'Qwen3.8-Flash-Next');
}

/** Finds the quant: its name from the model's file name (or a Strata-era model configuration's pack folder name),
 *  without the model's name, GGUF quant names in capitals; and its bits per weight from the model's files, if they
 *  can be read. A model configuration that names a folder gets its model file's name. `convertedTo8Bit`: the engine
 *  turned the file's 16-bit matrices into 8-bit ones, which the quant's name and bits per weight then say, so that
 *  results with and without that stay apart. */
async function findQuant(entry: ModelConfigEntry, convertedTo8Bit: boolean)
    : Promise<Pick<EntryInputs, 'quant' | 'bitsPerWeight'>> {
    const pack = getArg(entry.config.args, '--pack');
    const model = await findModel(entry);
    const file = model && 'file' in model ? model.file : undefined;
    const source = file ?? entry.config.model ?? (typeof pack === 'string' ? pack : undefined);
    const name = source ? getModelBaseName(source).replace(/^.*?(?=(?:UD-)?I?Q\d|BF16|F16)/i, '') : '?';
    const quant = name.replace(/^(qwen3\.[68](?:-flash-next|-35b-a3b)?|deepseek-v4\.1-flash)-/i, '');
    // (only the headers: readGgufModel refuses types it has no block size for, such as Gyro's TQ1_0)
    const bitsPerWeight = file && await Promise.all(getShardPaths(file).map(readGguf))
        .then(files => getBitsPerWeight(files, convertedTo8Bit), () => undefined);
    return { quant: (/^(i?q\d|bf16|f16)/i.test(quant) ? quant.toUpperCase() : quant)
            + (convertedTo8Bit ? ' → 8-bit' : ''),
        ...bitsPerWeight && { bitsPerWeight: Number(bitsPerWeight.toFixed(3)) } };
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
        ramTotalGiB: getGiB(os.totalmem()),
        ramAlloc: getGiB((getNumber(report.settings['ram-mib']) ?? 0) * 2 ** 20),
        gpus: getGpus(report).map(m => ({
            name: m.name ?? m.id, vramGiB: getGiB(m.total ?? 0),
            ...m.shared ? { sharedGiB: getGiB(m.shared) } : {}, alloc: getGiB(m.setting ?? 0),
        })),
    };
}

/** Gets the GPUs of an engine's report, in its order. */
function getGpus(report: MemoryReport): MemoryInfo[] {
    return report.memories.filter(m => m.id.startsWith('gpu'));
}

/** Gets the settings a benchmark of `config` ran with, from the model configuration and the requests' `sampling`. */
function getSettings(config: ModelConfig, standard: boolean, sampling: Record<string, string | number>)
    : BenchmarkSettings {
    const recorded = splitArgs(config.args ?? []).filter(([flag]) => !MODEL_FILE_FLAGS.includes(flag)
        && !BENCHMARK_FLAGS.some(([f]) => f === flag) && flag !== '--gpu-mib' && flag !== '--ram-mib');
    return {
        standard, sampling, prompts: 'sp', longPromptTokens: LONG_PROMPT_TOKENS,
        args: recorded.map(([flag, values]) => [flag, ...values.map(v => isPathFlag(flag) ? path.basename(v) : v)]
            .join(' ')),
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

/** Converts the OS or driver's byte count to GiB, without rounding. */
function getGiB(bytes: number): number {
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

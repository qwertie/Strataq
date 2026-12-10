/**
 *  A/B-compares engine builds or environments on one model configuration: starts the engine once per arm per round
 *  (alternating which arm goes first), sends the same greedy requests, and prints decode and prompt-reading
 *  speeds from the engine's own statistics, with each arm's median and geometric mean, and whether the arms
 *  answered the same.
 *
 *      node scripts/ab-engine.ts iq3_s A:exe=C:/a/strata-qwen4.exe B:exe=C:/b/strata-qwen4.exe [--rounds 4]
 *          [--prompt-tokens 2048,14336]
 *
 *  An arm is NAME:key=value,... where `exe` replaces the model configuration's engine program, `xargs` appends engine
 *  arguments (separated by ';'), and every other key is set in the engine's environment (an engine setting,
 *  STRATA_<NAME>, as its flag --<name>, replacing the model configuration's). One arm alone (e.g. `A:`) measures one
 *  setup. The model configuration is a name from the model configurations folder (--user-data, default: the
 *  checkout's `user-data`) or a path to a model configuration file.
 *
 *  Each start answers three short chats, whose decode speeds count, then reads a long prompt of each size that
 *  --prompt-tokens gives (default 14336 tokens, as the benchmark's), whose reading speeds count; every request gets
 *  up to 256 tokens of answer. It prints each round's summary as it ends, then the summary of all rounds and, with
 *  three rounds or more, of rounds 2..N (the first start after a build reads the files with a cold cache, and the
 *  first round is often odd), and for each request whether every start gave the same answer. It saves every start's
 *  numbers and whole answers to ab-<date>.json in the logs folder (--logs, default: ./ab-logs), beside the engine's
 *  logs. strata-qwen4 also logs the CPU pool's time per missed expert, which the summaries show.
 *
 *  Speeds move between engine starts (the adaptive expert tier, the order of starts, other programs on the GPU), so
 *  compare medians over an even number of rounds, and run it while nothing else uses the GPU. The prompts are the
 *  same in every start of this invocation, with a new marker to avoid earlier saved conversations.
 *  --save-on-shutdown is forced off so that no start reuses an earlier one's prompts.
 */
import { randomUUID } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';

import { LONG_PROMPT_TOKENS } from '../src/base/benchmarks.ts';
import { getModelConfigWithEnv, setArg, type ModelConfigEntry } from '../src/base/model-configs.ts';
import { LoadedModel } from '../src/server/model.ts';
import { ModelConfigStore } from '../src/server/model-config-store.ts';
import { getCheckoutEngineFolders, getCheckoutFolders } from '../src/server/user-folders.ts';
import {
    compareAnswers, findCpuExpertMicros, formatSummary, type RequestResult, type StartResult,
} from './ab/results.ts';
import {
    generateAnswer, getAnswerPrint, getGreedyKeys, getLongPromptOfTokens, readLatestStartLog,
} from './common/engine-runs.ts';

/** Short chat requests. */
const PROMPTS = [
    'Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.',
    'Explain in two paragraphs how a refrigerator moves heat from inside to outside.',
    'List ten practical tips for learning a new language as an adult, one sentence each.',
];
/** The most tokens of each request's answer. */
const ANSWER_TOKENS = 256;

/** One arm of the comparison: its name and its changes to the model configuration. */
interface Arm {
    name: string;
    exe?: string;
    extraArgs: string[];
    env: Record<string, string>;
}

async function main() {
    const { values: o, positionals } = parseArgs({
        allowPositionals: true,
        options: {
            rounds: { type: 'string', default: '2' },
            'prompt-tokens': { type: 'string', default: String(LONG_PROMPT_TOKENS) },
            'user-data': { type: 'string', default: getCheckoutFolders().userData },
            logs: { type: 'string', default: path.resolve('ab-logs') },
        },
    });
    const [configName, ...armSpecs] = positionals;
    const rounds = Number(o.rounds);
    const promptSizes = [...new Set(o['prompt-tokens'].split(',').map(Number))];
    if (!configName || !armSpecs.length || !Number.isSafeInteger(rounds) || rounds < 1
        || !promptSizes.every(n => Number.isSafeInteger(n) && n > 0)) {
        // The usage is this file's first comment
        console.log(readFileSync(import.meta.filename, 'utf8').split('*/')[0].replace(/^\/\*\*\n|^ \*(?: {1,2})?/gm, ''));
        process.exit(1);
    }
    const base = await new ModelConfigStore(o['user-data']).getByNameOrFile(configName);
    const arms = armSpecs.map(parseArm), armNames = arms.map(a => a.name);
    if (armNames.some(n => !n) || new Set(armNames).size !== arms.length)
        throw new Error('Each arm needs a distinct, nonempty name.');
    const starts: StartResult[] = [];
    // A shared marker keeps comparisons identical while avoiding conversations saved by earlier invocations.
    const marker = `[ab ${randomUUID()}]`;
    let requests: [name: string, prompt: string][] | undefined;
    for (let round = 1; round <= rounds; round++) {
        const order = round % 2 ? arms : [...arms].reverse();
        for (const arm of order) {
            console.log(`round ${round}, ${arm.name}: starting the engine`);
            const entry = applyArm(base, arm);
            const model = await LoadedModel.load(entry, o.logs, getCheckoutEngineFolders());
            const results: RequestResult[] = [];
            try {
                console.log(`  waited ${(await model.engine.waitForExperts()).toFixed(1)} s for the experts to load`);
                const keys = getGreedyKeys(model);
                await generateAnswer(model, `${marker} Say OK.`, 8, keys); // warm-up
                // (the marker makes each long prompt's start differ, so that none reuses a shorter one's)
                requests ??= [...PROMPTS.map((p, i): [string, string] => [`chat${i + 1}`, `${marker} ${p}`]),
                    ...promptSizes.map((n): [string, string] => [`prompt${n}`,
                        `[ab ${n}] ${marker} ${getLongPromptOfTokens(model, n, `[ab ${n}] ${marker} `)}`])];
                for (const [name, prompt] of requests) {
                    const { text, stats } = await generateAnswer(model, prompt, ANSWER_TOKENS, keys);
                    const read = stats.promptTokens - (stats.reused ?? 0);
                    const result = { name, decodeTps: stats.produced / stats.decodeMs * 1000,
                        promptTps: read / stats.promptMs * 1000, promptRead: read, answer: text };
                    results.push(result);
                    console.log(`  ${name.padEnd(11)} decode ${result.decodeTps.toFixed(2)} tok/s, prompt `
                        + `${result.promptTps.toFixed(1)} tok/s (${read} tokens read), `
                        + `answer ${getAnswerPrint(text).hash}`);
                }
            } finally {
                await model.unload();
            }
            const cpuExpertMicros = findCpuExpertMicros(await readLatestStartLog(model.entry, o.logs));
            starts.push({ arm: arm.name, round, requests: results, cpuExpertMicros });
        }
        printSummary(`round ${round}`, armNames, starts.filter(s => s.round === round));
    }
    printSummary('all rounds', armNames, starts);
    if (rounds > 2)
        printSummary('rounds 2..N', armNames, starts.filter(s => s.round > 1));
    console.log('\nanswers (hash, then the starts that gave it, by arm and round, and its beginning):');
    for (const line of compareAnswers(starts))
        console.log(`  ${line}`);
    await mkdir(o.logs, { recursive: true });
    const file = path.join(o.logs, `ab-${new Date().toISOString().replace(/[:.]/g, '-')}.json`);
    await writeFile(file, JSON.stringify({ config: configName, arms: armSpecs, requests, starts }, null, 2) + '\n');
    console.log(`\nEvery start's numbers and answers: ${file}`);
}

function printSummary(title: string, arms: readonly string[], starts: readonly StartResult[]) {
    console.log(`\n${title}:`);
    for (const line of formatSummary(arms, starts))
        console.log(`  ${line}`);
}

/** Parses `NAME:key=value,...`. */
function parseArm(spec: string): Arm {
    const [name, settings = ''] = spec.split(/:(.*)/s);
    const arm: Arm = { name, extraArgs: [], env: {} };
    for (const pair of settings.split(',').filter(Boolean)) {
        const [key, value] = pair.split(/=(.*)/s);
        if (key === 'exe')
            arm.exe = value;
        else if (key === 'xargs')
            arm.extraArgs.push(...value.split(';').filter(Boolean));
        else
            arm.env[key] = value;
    }
    return arm;
}

/** Gets the model configuration with the arm's changes and shutdown saving disabled, to keep starts independent. */
function applyArm(base: ModelConfigEntry, arm: Arm): ModelConfigEntry {
    const config = structuredClone(base.config);
    if (arm.exe)
        config.exe = path.resolve(arm.exe);
    config.args = [...config.args ?? [], ...arm.extraArgs];
    const changed = getModelConfigWithEnv(config, arm.env, true);
    return { ...base, config: { ...changed, args: setArg(changed.args, '--save-on-shutdown', 'off') } };
}

void main();

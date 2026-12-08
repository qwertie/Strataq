/**
 *  A/B-compares engine builds or environments on one model configuration: starts the engine once per arm per round
 *  (alternating which arm goes first), sends the same greedy requests, and prints decode and prompt-reading
 *  speeds from the engine's own statistics, with each arm's median and geometric mean.
 *
 *      node scripts/ab-engine.ts iq3_s A:exe=C:/a/strata-qwen4.exe B:exe=C:/b/strata-qwen4.exe [--rounds 4]
 *
 *  An arm is NAME:key=value,... where `exe` replaces the model configuration's engine program, `xargs` appends engine
 *  arguments (separated by ';'), and every other key is set in the engine's environment (an engine setting,
 *  STRATA_<NAME>, as its flag --<name>, replacing the model configuration's). The model configuration is a name from
 *  the model configurations folder (--user-data, default: the checkout's `user-data`) or a path to a model
 *  configuration file.
 *
 *  Speeds move between engine starts (the adaptive expert tier, the order of starts, other programs on the GPU), so
 *  compare medians over an even number of rounds, and run it while nothing else uses the GPU. Each start gets its own
 *  prompts (a marker at the start), so that conversations saved by an earlier start cannot be reused.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { parseArgs } from 'node:util';

import { getLongPrompt, median } from '../src/base/benchmarks.ts';
import { type DoneStats } from '../src/base/engine-types.ts';
import { getModelConfigWithEnv, type ModelConfigEntry } from '../src/base/model-configs.ts';
import { fromOpenAI } from '../src/chat/messages.ts';
import { LoadedModel } from '../src/server/model.ts';
import { ModelConfigStore } from '../src/server/model-config-store.ts';
import { getCheckoutEngineFolders, getCheckoutFolders } from '../src/server/user-folders.ts';

/** Short chat requests; each is answered in up to `ANSWER_TOKENS` tokens. */
const PROMPTS = [
    'Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.',
    'Explain in two paragraphs how a refrigerator moves heat from inside to outside.',
    'List ten practical tips for learning a new language as an adult, one sentence each.',
];
const ANSWER_TOKENS = 256;

/** One arm of the comparison: its name and its changes to the model configuration. */
interface Arm {
    name: string;
    exe?: string;
    extraArgs: string[];
    env: Record<string, string>;
}

/** Speeds of one request. */
interface Sample {
    arm: string;
    round: number;
    request: string;
    decodeTps: number;
    promptTps: number;
}

async function main() {
    const { values: o, positionals } = parseArgs({
        allowPositionals: true,
        options: {
            rounds: { type: 'string', default: '2' },
            'user-data': { type: 'string', default: getCheckoutFolders().userData },
            logs: { type: 'string', default: path.resolve('ab-logs') },
        },
    });
    const [configName, ...armSpecs] = positionals;
    if (!configName || armSpecs.length < 2) {
        // The usage is this file's first comment
        console.log(readFileSync(import.meta.filename, 'utf8').split('*/')[0].replace(/^\/\*\*\n|^ \*(?: {1,2})?/gm, ''));
        process.exit(1);
    }
    const base = await new ModelConfigStore(o['user-data']).getByNameOrFile(configName);
    const arms = armSpecs.map(parseArm);
    const samples: Sample[] = [];
    for (let round = 0; round < Number(o.rounds); round++) {
        const order = round % 2 ? [...arms].reverse() : arms;
        for (const arm of order) {
            console.log(`round ${round + 1}, ${arm.name}: starting the engine`);
            const model = await LoadedModel.load(applyArm(base, arm), o.logs, getCheckoutEngineFolders());
            try {
                console.log(`  waited ${(await model.engine.waitForExperts()).toFixed(1)} s for the experts to load`);
                const marker = `[run ${Date.now().toString(36)}]`;
                await ask(model, `${marker} Say OK.`, 8); // warm-up
                for (const [i, prompt] of [...PROMPTS, getLongPrompt()].entries()) {
                    const stats = await ask(model, `${marker} ${prompt}`, ANSWER_TOKENS);
                    const sample = { arm: arm.name, round, request: i < PROMPTS.length ? `chat${i + 1}` : 'long',
                        decodeTps: stats.produced / stats.decodeMs * 1000,
                        promptTps: stats.promptTokens / stats.promptMs * 1000 };
                    samples.push(sample);
                    console.log(`  ${sample.request.padEnd(6)} decode ${sample.decodeTps.toFixed(2)} tok/s, `
                        + `prompt ${sample.promptTps.toFixed(1)} tok/s`);
                }
            } finally {
                await model.unload();
            }
        }
    }
    console.log('\narm      decode median  decode geomean  prompt median (long)');
    for (const arm of arms) {
        const mine = samples.filter(s => s.arm === arm.name);
        const decode = mine.filter(s => s.request !== 'long').map(s => s.decodeTps);
        const prompt = mine.filter(s => s.request === 'long').map(s => s.promptTps);
        console.log(`${arm.name.padEnd(8)} ${median(decode).toFixed(2).padStart(13)}  `
            + `${geomean(decode).toFixed(2).padStart(14)}  ${median(prompt).toFixed(1).padStart(20)}`);
    }
}

/** Sends one greedy request without thinking and returns the engine's statistics of it. */
async function ask(model: LoadedModel, prompt: string, maxTokens: number): Promise<DoneStats> {
    const conversation = fromOpenAI({ messages: [{ role: 'user', content: prompt }],
        chat_template_kwargs: { enable_thinking: false } }, model.family);
    for await (const e of model.chat(conversation, { maxTokens, temperature: 0 }))
        if (e.kind === 'done')
            return e.stats;
    throw new Error('The generation ended without statistics.');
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

function applyArm(base: ModelConfigEntry, arm: Arm): ModelConfigEntry {
    const config = structuredClone(base.config);
    if (arm.exe)
        config.exe = path.resolve(arm.exe);
    config.args = [...config.args ?? [], ...arm.extraArgs];
    return { ...base, config: getModelConfigWithEnv(config, arm.env, true) };
}

function geomean(values: number[]) {
    return values.length ? Math.exp(values.reduce((sum, v) => sum + Math.log(v), 0) / values.length) : NaN;
}

void main();

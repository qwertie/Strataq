/**
 *  A/B-compares engine builds or environments on one preset: starts the engine once per arm per round
 *  (alternating which arm goes first), sends the same greedy requests, and prints decode and prompt-reading
 *  speeds from the engine's own statistics, with each arm's median and geometric mean.
 *
 *      node scripts/ab-engine.ts iq3_s A:exe=C:/builds/a/strata-q38.exe B:exe=C:/builds/b/strata-q38.exe [--rounds 4]
 *
 *  An arm is NAME:key=value,... where `exe` replaces the preset's engine program, `xargs` appends engine arguments
 *  (separated by ';'), and every other key is set in the engine's environment. The preset is a name from the
 *  presets folder (--presets, default: the repository folder) or a path to a preset file.
 *
 *  Speeds move between engine starts (the adaptive expert tier, the order of starts, other programs on the GPU), so
 *  compare medians over an even number of rounds, and run it while nothing else uses the GPU. Each start gets its own
 *  prompts (a marker at the start), so that conversations saved by an earlier start cannot be reused.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { parseArgs } from 'node:util';

import { type DoneStats } from '../src/base/engine-types.ts';
import { type PresetEntry } from '../src/base/presets.ts';
import { fromOpenAI } from '../src/chat/messages.ts';
import { LoadedModel } from '../src/server/model.ts';
import { PresetStore } from '../src/server/presets-store.ts';

/** Short chat requests; each is answered in up to `ANSWER_TOKENS` tokens. */
const PROMPTS = [
    'Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.',
    'Explain in two paragraphs how a refrigerator moves heat from inside to outside.',
    'List ten practical tips for learning a new language as an adult, one sentence each.',
];
const ANSWER_TOKENS = 256;
/** Words in the long prompt, which measures prompt reading. */
const LONG_PROMPT_WORDS = 6000;

/** One arm of the comparison: its name and its changes to the preset. */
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
            presets: { type: 'string', default: path.resolve(import.meta.dirname, '../..') },
            logs: { type: 'string', default: path.resolve('ab-logs') },
        },
    });
    const [presetName, ...armSpecs] = positionals;
    if (!presetName || armSpecs.length < 2) {
        // The usage is this file's first comment
        console.log(readFileSync(import.meta.filename, 'utf8').split('*/')[0].replace(/^\/\*\*\n|^ \*(?: {1,2})?/gm, ''));
        process.exit(1);
    }
    const base = presetName.endsWith('.json')
        ? { name: path.basename(presetName, '.json'), file: path.resolve(presetName),
            preset: JSON.parse(readFileSync(presetName, 'utf8')) }
        : await new PresetStore(o.presets).get(presetName);
    const arms = armSpecs.map(parseArm);
    const samples: Sample[] = [];
    for (let round = 0; round < Number(o.rounds); round++) {
        const order = round % 2 ? [...arms].reverse() : arms;
        for (const arm of order) {
            console.log(`round ${round + 1}, ${arm.name}: starting the engine`);
            const model = await LoadedModel.load(applyArm(base, arm), o.logs);
            try {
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

function applyArm(base: PresetEntry, arm: Arm): PresetEntry {
    const preset = structuredClone(base.preset);
    if (arm.exe)
        preset.exe = path.resolve(arm.exe);
    preset.args = [...preset.args ?? [], ...arm.extraArgs];
    preset.env = { ...preset.env, ...arm.env };
    return { ...base, preset };
}

/** Gets a long prompt of repeated plain words, the same at every call. */
function getLongPrompt() {
    const words = 'river stone market lantern copper winter garden signal harbor needle orbit velvet canyon ember '
        + 'ledger quartz meadow anchor violet thunder';
    const list = words.split(' ');
    let seed = 7;
    const body = Array.from({ length: LONG_PROMPT_WORDS }, () => list[(seed = (seed * 1103515245 + 12345) % 2 ** 31) % list.length]);
    return `Here is a list of words:\n${body.join(' ')}\n\nSummarize what kinds of words appear in the list, in five sentences.`;
}

function median(values: number[]) {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted.length ? (sorted[(sorted.length - 1) >> 1] + sorted[sorted.length >> 1]) / 2 : NaN;
}

function geomean(values: number[]) {
    return values.length ? Math.exp(values.reduce((sum, v) => sum + Math.log(v), 0) / values.length) : NaN;
}

void main();

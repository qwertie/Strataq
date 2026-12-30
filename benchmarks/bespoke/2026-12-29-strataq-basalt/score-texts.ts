/**
 *  Scores how well an engine predicts how real texts go on after long prompts, to tell whether a faster way of reading
 *  makes its answers worse. `npm run parity` says how much two engines differ, but not which is right.
 *
 *      node --experimental-transform-types score-texts.ts --config FILE --out FILE.json [--exe FILE]
 *      node --experimental-transform-types score-texts.ts --compare A.json,B.json
 *
 *  The prompt is the start of a text and a question: to go on where it is cut off, or to repeat a part of it. The
 *  engine is then made to answer with the true words, and says how likely each was to it. The score is their mean
 *  negative log probability: lower is better, 0 is certain. The texts are this repository's at a fixed commit.
 */
import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { parseArgs } from 'node:util';

import { fromOpenAI } from '../../../app/src/chat/messages.ts';
import { prepareModel } from '../../../app/src/engine/launch.ts';
import { LoadedModel } from '../../../app/src/server/model.ts';
import { ModelConfigStore } from '../../../app/src/server/model-config-store.ts';
import { getCheckoutEngineFolders } from '../../../app/src/server/user-folders.ts';

const CHECKOUT = path.resolve(import.meta.dirname, '../../..');
const TEXTS = ['docs/ENGINE_NOTES_QWEN.md', 'docs/ENGINE_NOTES_RTX_3000.md', 'docs/DEVELOPING.md',
    'docs/UPSTREAM_PORTING.md', 'engine/src/models/qwen38/paged_model.cpp', 'app/src/base/settings.ts'];
const COMMIT = '1fd56b82c';
/** Tokens of a text that a prompt holds. */
const SIZES = [1100, 4300, 7300, 12600];
/** Tokens that are scored: enough for a mean, and few enough to end before the text does. */
const CONTINUED = 200, COPIED = 150;

interface Score {
    kind: 'continue' | 'copy';
    size: number;
    text: string;
    /** The mean negative log probability of the true tokens. */
    score: number;
}

const { values: o } = parseArgs({ options: { config: { type: 'string' }, exe: { type: 'string' },
    out: { type: 'string' }, compare: { type: 'string' } } });
if (o.compare)
    compare(...o.compare.split(',') as [string, string]);
else
    await scoreEngine();
process.exit(0);

async function scoreEngine() {
    const entry = await prepareModel(await new ModelConfigStore(path.dirname(o.config!)).getByNameOrFile(o.config!),
        console.log);
    // (`model` is prepared: its files are among the arguments now)
    const config = { ...entry.config, model: undefined, log: `${o.out}.log`, ...o.exe && { exe: o.exe } };
    const model = await LoadedModel.load({ ...entry, config }, path.dirname(entry.file), getCheckoutEngineFolders());
    const scores: Score[] = [];
    try {
        await model.engine.waitForExperts();
        for (const size of SIZES) {
            for (const text of TEXTS)
                scores.push(...await scoreText(model, text, size));
        }
    } finally {
        await model.unload();
    }
    writeFileSync(o.out!, JSON.stringify(scores, null, 1));
    for (const kind of ['continue', 'copy'] as const)
        console.log(kind, getMean(scores.filter(s => s.kind === kind).map(s => s.score)).toFixed(4));
}

/** Scores both questions about the first `size` tokens of a text; none when it is too short. */
async function scoreText(model: LoadedModel, name: string, size: number): Promise<Score[]> {
    const text = execFileSync('git', ['-C', CHECKOUT, 'show', `${COMMIT}:${name}`],
        { encoding: 'utf8', maxBuffer: 1 << 26 });
    const tokens = model.tokenizer.encode(text).length;
    if (tokens < size + 1.5 * CONTINUED)
        return [];
    const cut = Math.floor(text.length * size / tokens), start = text.slice(0, cut), at = Math.floor(cut * 0.37);
    const part = start.slice(at, at + 700);
    const score = (question: string, answer: string, most: number) =>
        scoreAnswer(model, `${start}\n\n${question}`, model.tokenizer.encode(answer).slice(0, most));
    return [
        { kind: 'continue', size, text: name, score: await score('The text above is cut off. Continue it exactly where '
            + 'it ends, in the same style, without any comment.', text.slice(cut, cut + 6 * CONTINUED), CONTINUED) },
        { kind: 'copy', size, text: name, score: await score('Repeat, exactly and without anything else, the 700 '
            + `characters of the text above that begin with:\n${part.slice(0, 80)}`, part, COPIED) },
    ];
}

/** Gets the mean negative log probability of `answer`, which the engine is made to give. */
async function scoreAnswer(model: LoadedModel, content: string, answer: number[]): Promise<number> {
    const { tokens } = model.makePrompt(fromOpenAI({ messages: [{ role: 'user', content }],
        chat_template_kwargs: { enable_thinking: false } }, model.family));
    const chances: number[] = [];
    const keys = { logprobs: 1, force: answer.join(','), force_rows: 1 };
    for await (const event of model.engine.generate(tokens, { maxNew: answer.length, keys })) {
        if (event.type === 'logprob')
            chances.push(event.logprob);
    }
    if (chances.length !== answer.length)
        throw new Error(`The engine scored ${chances.length} of ${answer.length} tokens.`);
    return -getMean(chances);
}

/** Prints the mean difference of two results over the same questions, with its standard error. */
function compare(before: string, after: string) {
    const [a, b] = [before, after].map(file => JSON.parse(readFileSync(file, 'utf8')) as Score[]);
    const getKey = (s: Score) => `${s.kind} ${s.size} ${s.text}`;
    const old = new Map(a.map(s => [getKey(s), s.score]));
    const differences = b.filter(s => old.has(getKey(s))).map(s => s.score - old.get(getKey(s))!);
    const mean = getMean(differences), n = differences.length;
    const error = Math.sqrt(getMean(differences.map(d => (d - mean) ** 2)) / (n - 1));
    console.log(`${n} questions: ${mean.toFixed(4)} +- ${error.toFixed(4)} (below 0: the second predicts better)`);
}

function getMean(values: readonly number[]): number {
    return values.reduce((sum, value) => sum + value, 0) / values.length;
}

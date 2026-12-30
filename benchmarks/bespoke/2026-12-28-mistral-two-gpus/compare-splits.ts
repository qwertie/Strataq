/**
 *  Compares ways to use two GPUs for Mistral 5 Nano with the measuring code of ../2026-12-28-strataq-strata-llama,
 *  whose README has the method. README.md has the results.
 *
 *      node --experimental-transform-types compare-splits.ts OLD_ENGINE_DIR NEW_ENGINE_DIR WORK_DIR ROUNDS OUT.json
 *          [ARM...]
 */
import { execFileSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import path from 'node:path';

import { getLongPrompt, STANDARD_PROMPTS } from '../../../app/src/base/benchmarks.ts';
import { getArms, type Arm } from '../2026-12-28-strataq-strata-llama/arms.ts';
import { formatSummary, measureStart } from '../2026-12-28-strataq-strata-llama/compare.ts';

const CHECKOUT = path.resolve(import.meta.dirname, '../../..');
const [oldEngine, newEngine, work, rounds, out, ...only] = process.argv.slice(2);
const places = { models: '/var/lib/strataq/models', work: path.resolve(work), checkout: CHECKOUT, port: 8099 };
/** What each arm's engine gets besides `--layer-split auto`. */
const WAYS: Record<string, string[]> = { lent: [], split: ['--remote-experts', 'off'], cut9: ['--layer-split', '9'] };
const NAMES = Object.keys(WAYS).flatMap(way => [`old-${way}`, `new-${way}`]);

const prose = execFileSync('git', ['-C', CHECKOUT, 'show', 'dd6ecb895:docs/ENGINE_NOTES_QWEN.md'],
    { encoding: 'utf8' });
const tests = [
    ...['seasons', 'pac-man', 'sprites', 'parser'].map((name, i) => ({ name, prompt: STANDARD_PROMPTS[i],
        maxTokens: 512 })),
    { name: 'list-3000', prompt: getLongPrompt(3000), maxTokens: 16 },
    { name: 'prose', prompt: `${prose}\n\nSummarize the text above in five sentences.`, maxTokens: 16 },
];
const names = only.length ? only : NAMES, starts = [];
for (let round = 0; round < Number(rounds); round++) {
    for (let i = 0; i < names.length; i++) {
        const name = names[(i + round) % names.length];
        console.log(`\n${name}, round ${round + 1} of ${rounds}`);
        starts.push(await measureStart(makeArm(name), round, tests, places));
        writeFileSync(out, JSON.stringify({ tests: tests.map(t => t.name), starts }, null, 1));
    }
}
console.log(`\n${formatSummary(starts, tests)}`);

function makeArm(name: string): Arm {
    const [age, way] = name.split('-'), strataqEngine = path.resolve(age === 'old' ? oldEngine : newEngine);
    const arm = getArms({ ...places, strataqEngine }).find(a => a.model === 'mistral' && a.program === 'strataq')!;
    return { ...arm, program: name as Arm['program'],
        config: { ...arm.config!, args: [...arm.config!.args!, ...WAYS[way]] } };
}

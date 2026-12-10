/**
 *  The A/B speed tool's results (../ab-engine.ts): what each engine start measured, and the tables it prints of
 *  them.
 */
import { median } from '../../src/base/benchmarks.ts';
import { getAnswerPrint } from '../common/engine-runs.ts';

/** What one engine start measured. */
export interface StartResult {
    arm: string;
    /** Counts from 1. */
    round: number;
    requests: RequestResult[];
    /** The CPU pool's time per missed expert (one that the GPUs did not hold), in µs, as the engine last logged it
     *  in this start (findCpuExpertMicros); absent if it did not. */
    cpuExpertMicros?: number;
}

/** The speeds and answer of one request. */
export interface RequestResult {
    /** `chat1`, `chat2`, ... for the short chats, whose decode speeds the summaries count; `prompt<N>` for a long
     *  prompt of about N tokens (isLongPrompt), whose prompt-reading speed they count. */
    name: string;
    decodeTps: number;
    promptTps: number;
    /** Prompt tokens the engine read: the prompt's, less those it reused from a cached conversation. */
    promptRead: number;
    /** The whole answer, with the end token's text if it ended with one. */
    answer: string;
}

/** Gets the lines of a table of each of `arms`' medians over `starts`: the chats' decode speed (and its geometric
 *  mean), each long prompt's reading speed and, when the engine logged it, the CPU's time per missed expert. */
export function formatSummary(arms: readonly string[], starts: readonly StartResult[]): string[] {
    const prompts = [...new Set(starts.flatMap(s => s.requests.map(r => r.name)).filter(isLongPrompt))];
    const cpu = starts.some(s => s.cpuExpertMicros !== undefined);
    const columns = ['decode median', 'decode geomean', ...prompts.map(p => `${p} tok/s`),
        ...cpu ? ['CPU µs/expert'] : []];
    const width = Math.max(3, ...arms.map(a => a.length));
    const lines = [['arm'.padEnd(width), ...columns].join('  ')];
    for (const arm of arms) {
        const mine = starts.filter(s => s.arm === arm), requests = mine.flatMap(s => s.requests);
        const decode = requests.filter(r => !isLongPrompt(r.name)).map(r => r.decodeTps);
        const values = [median(decode).toFixed(2), geomean(decode).toFixed(2),
            ...prompts.map(p => median(requests.filter(r => r.name === p).map(r => r.promptTps)).toFixed(1)),
            ...cpu ? [median(mine.flatMap(s => s.cpuExpertMicros ?? [])).toFixed(0)] : []];
        lines.push([arm.padEnd(width), ...values.map((v, i) => v.padStart(columns[i].length))].join('  '));
    }
    return lines;
}

/** Gets lines that tell, for each request, whether every one of `starts` gave the same answer, and else which
 *  starts gave which, each answer by its AnswerPrint. */
export function compareAnswers(starts: readonly StartResult[]): string[] {
    const names = [...new Set(starts.flatMap(s => s.requests.map(r => r.name)))];
    return names.flatMap(name => {
        const groups = new Map<string, { start: string; hash: string; starts: string[] }>();
        for (const s of starts) {
            const request = s.requests.find(r => r.name === name);
            if (!request)
                continue;
            const print = getAnswerPrint(request.answer);
            const group = groups.get(request.answer) ?? { ...print, starts: [] };
            groups.set(request.answer, group);
            group.starts.push(`${s.arm} r${s.round}`);
        }
        const [only] = groups.values();
        return groups.size === 1 ? [`${name}: the same in every start: ${only.hash} ${JSON.stringify(only.start)}`]
            : [`${name}: ${groups.size} different answers:`,
                ...[...groups.values()].map(g => `    ${g.hash} (${g.starts.join(', ')}): ${JSON.stringify(g.start)}`)];
    });
}

/** Gets the CPU pool's time per missed expert, in µs, that strata-qwen4 last logged in `startLog` (the log of one
 *  engine start) as it chose its PCIe share; undefined if it did not (other engines never do). */
export function findCpuExpertMicros(startLog: string): number | undefined {
    const m = [...startLog.matchAll(/the CPU pool takes ([\d.]+) us per missed expert/g)].at(-1);
    return m && Number(m[1]);
}

/** Tells whether a request's name (RequestResult.name) is a long prompt's. */
export function isLongPrompt(name: string): boolean {
    return /^prompt\d+$/.test(name);
}

function geomean(values: readonly number[]): number {
    return values.length ? Math.exp(values.reduce((sum, v) => sum + Math.log(v), 0) / values.length) : NaN;
}

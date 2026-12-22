/**
 *  The answer-parity tool's runs on an engine (scripts/model-parity.ts): each setup places the experts that a fixed
 *  answer reaches (`place_experts`), feeds the engine that answer (teacher forcing) and records the most likely
 *  tokens at each position, the logits' hash and the experts reached (`record_experts`).
 */
import { createHash } from 'node:crypto';

import { type DoneStats } from '../../src/base/engine-types.ts';
import { type Engine, type GenerationEvent } from '../../src/engine/engine.ts';
import { type LayerCounts, type Row, type Setup } from './results.ts';

/** The engine methods the setups use (an `Engine`, or a fake in tests). */
export type ParityEngine = Pick<Engine,
    'generate' | 'getMemory' | 'changeSettings' | 'startExpertRecord' | 'stopExpertRecord' | 'placeExperts'>;

/** Experts as `layer:expert`, split by whether a GPU's pool held them. */
export interface ReachedExperts {
    gpu: Set<string>;
    cpu: Set<string>;
}

/** How a setup feeds the answer: `rows` forced tokens a step, in `conversations` copies at once. */
export interface FeedOptions {
    rows?: number;
    conversations?: number;
}

/** The most likely tokens each position lists. */
export const TOP = 20;
/** The forced tokens a step of the `noise` setup reads. */
export const NOISE_ROWS = 4;
/** The chance that a mixed setup puts a layer wholly on the side it favours. */
export const PURE_LAYERS = 0.1;
/** The mixed setups and their share of the experts on the GPU. */
const GPU_SHARE = { mix80: 0.8, mix20: 0.2, cpu: 0 };
/** The settings that make routing depend on where the experts are. */
const ROUTING_SETTINGS = ['route-prior-pct', 'expert-skip-hack', 'expert-drop-pct-hack', 'disk-skip-hack'];
/** Most runs of a setup that adds the experts its previous run reached outside its placement. */
const MAX_RUNS = 8;

/** Runs the probe and every placement setup on an idle engine whose experts are loaded, feeding it the prompt `ids`
 *  and the answer `forced`, and puts its placement and routing settings back after. Gets the setups and the experts
 *  the `gpu` setup reached, which the mixed setups divide with `seed`:
 *
 *  - `probe`: the engine's own placement
 *  - `gpu`: every expert the answer reaches on the GPU, and no other
 *  - `noise`: the same, NOISE_ROWS forced tokens a step, so only the order of the sums can change
 *  - `pair`: the same, two conversations a step (the second one's rows; the engine needs `--concurrent 2`)
 *  - `mix80`, `mix20`: that share on the GPU, chosen by `chooseGpuExperts`
 *  - `cpu`: none on the GPU */
export async function runSetups(engine: ParityEngine, ids: number[], forced: number[], seed: number)
    : Promise<{ setups: Record<string, Setup>; experts: Set<string> }> {
    const routing = await switchRoutingOff(engine);
    try {
        const setups: Record<string, Setup> = {};
        console.log("probe: the engine's own placement");
        const [probe, probed] = await runSetup(engine, ids, forced);
        setups.probe = probe;
        console.log('gpu');
        const [gpu, reached] = await runOnGpus(engine, ids, forced, union(probed.gpu, probed.cpu));
        setups.gpu = gpu;
        // The mixed setups' choice, whatever the noise runs reach
        const experts = union(reached.gpu, reached.cpu);
        console.log('noise');
        [setups.noise] = await runOnGpus(engine, ids, forced, experts, { rows: NOISE_ROWS });
        console.log('pair');
        [setups.pair] = await runOnGpus(engine, ids, forced, experts, { conversations: 2 });
        for (const [name, share] of Object.entries(GPU_SHARE)) {
            console.log(name);
            const { gpu: chosen, layers } = chooseGpuExperts(experts, share, seed);
            [setups[name]] = await runPlaced(engine, ids, forced, chosen, layers);
        }
        return { setups, experts };
    } finally {
        await engine.placeExperts();
        if (Object.keys(routing).length)
            await engine.changeSettings(routing);
    }
}

/** Sets the route prior and the expert skips to 0 where the engine has them and they are not; gets their old values,
 *  which `changeSettings` puts back. */
export async function switchRoutingOff(engine: ParityEngine): Promise<Record<string, number | string>> {
    const { settings } = await engine.getMemory();
    const routing = Object.fromEntries(ROUTING_SETTINGS.filter(k => (settings[k] ?? 0) !== 0)
        .map(k => [k, settings[k]!]));
    if (Object.keys(routing).length)
        await engine.changeSettings(Object.fromEntries(Object.keys(routing).map(k => [k, 0])));
    return routing;
}

/** Runs the answer with `experts` on the GPUs and no others, then again with the experts each run reached outside
 *  them added, until a run reaches none, the GPUs hold no more or MAX_RUNS have run; gets the last run's setup and
 *  reached experts. */
export async function runOnGpus(engine: ParityEngine, ids: number[], forced: number[], experts: Set<string>,
    feed: FeedOptions = {}): Promise<[Setup, ReachedExperts]> {
    for (let run = 1; ; run++) {
        const [setup, reached] = await runPlaced(engine, ids, forced, experts, new Set(), feed);
        if (!reached.cpu.size || setup.placed!.gpu! < setup.placed!.listed || run === MAX_RUNS)
            return [setup, reached];
        experts = union(experts, reached.cpu);
    }
}

/** Runs the answer on an engine started with `--gpu-experts-only`, `experts` in the RAM's pool and the GPUs' pools
 *  as the engine fills them, then again with the experts each run reached outside `experts` added, until the CPU
 *  computed none, the RAM's pool holds no more, a run reaches no new expert or MAX_RUNS have run; gets the last
 *  run's setup (`gpu_stream`). */
export async function runStreamed(engine: ParityEngine, ids: number[], forced: number[], experts: Set<string>)
    : Promise<Setup> {
    for (let run = 1; ; run++) {
        const placement = await engine.placeExperts({ ram: sortExperts(experts) });
        const heldAll = placement.ram === placement.ramListed;
        if (!heldAll)
            console.log(`  the RAM's pool holds ${placement.ram} of the ${placement.ramListed} experts placed in it`);
        const [setup, reached] = await runSetup(engine, ids, forced,
            { ram: placement.ram, listed: placement.ramListed });
        const all = union(reached.gpu, reached.cpu);
        if (!setup.cpu_computed || !heldAll || [...all].every(e => experts.has(e)) || run === MAX_RUNS)
            return setup;
        experts = union(experts, all);
    }
}

/** Gets the experts of `experts` that a mixed setup with `share` of them on the GPU puts there, and the layers
 *  whose every expert it puts there. With chance PURE_LAYERS a layer goes wholly to the side `share` favours (on the
 *  GPU, also its experts that `experts` lacks, so that one reached only in this setup does not break it); each other
 *  expert goes there with the chance that makes `share` the expected share. The draws hash the seed and the expert,
 *  so that they do not depend on the other experts, and `share` and 1 - share choose complementary halves. */
export function chooseGpuExperts(experts: Set<string>, share: number, seed: number)
    : { gpu: Set<string>; layers: Set<number> } {
    const favoured = Math.max(share, 1 - share);
    const p = Math.max(favoured - PURE_LAYERS, 0) / (1 - PURE_LAYERS);
    const parsed = [...experts].map(e => ({ e, layer: getLayer(e), expert: Number(e.split(':')[1]) }));
    const pure = new Set(parsed.map(x => x.layer).filter(layer => draw(seed, layer) < PURE_LAYERS));
    const major = new Set(parsed.filter(x => pure.has(x.layer) || draw(seed, x.layer, x.expert) < p).map(x => x.e));
    return share >= 0.5 ? { gpu: major, layers: pure }
        : { gpu: new Set([...experts].filter(e => !major.has(e))), layers: new Set() };
}

/** Gets a number in [0, 1) that depends only on `key`: the first 8 bytes of the SHA-256 of Python's spelling of
 *  the tuple `key`, which is what the snapshots' choices were drawn with (the Python tool made the first ones). */
export function draw(...key: number[]): number {
    const tuple = `(${key.join(', ')}${key.length === 1 ? ',' : ''})`;
    return Number(createHash('sha256').update(tuple).digest().readBigUInt64BE(0)) / 2 ** 64;
}

/** Counts the reached experts on each side, and the layers whose reached experts are all on one side. */
export function countLayers(reached: ReachedExperts): LayerCounts {
    const sides = new Map<number, Set<string>>();
    for (const side of ['gpu', 'cpu'] as const) {
        for (const e of reached[side])
            sides.set(getLayer(e), (sides.get(getLayer(e)) ?? new Set()).add(side));
    }
    const countOnly = (side: string) => [...sides.values()].filter(s => s.size === 1 && s.has(side)).length;
    return { gpu: reached.gpu.size, cpu: reached.cpu.size, layers_all_gpu: countOnly('gpu'),
        layers_all_cpu: countOnly('cpu') };
}

/** Gets the engine's greedy answer of up to `tokens` tokens to the prompt `ids`. */
export async function generateAnswer(engine: ParityEngine, ids: number[], tokens: number): Promise<number[]> {
    const answer: number[] = [];
    for await (const e of engine.generate(ids, { maxNew: tokens })) {
        if (e.type === 'token')
            answer.push(e.id);
    }
    return answer;
}

/** Converts a teacher-forced request's log-probability event into a row, refusing one without finite numbers or a
 *  logits hash. */
export function toRow(e: Extract<GenerationEvent, { type: 'logprob' }>): Row {
    if (!e.top.length || ![e.logprob, ...e.top.flat()].every(Number.isFinite))
        throw new Error('The engine reported missing or nonfinite log probabilities.');
    if (!e.hash)
        throw new Error('The engine reported no logits hash.');
    return [e.logprob, e.hash, e.top.map(([id]) => id), e.top.map(([, lp]) => lp)];
}

/** Puts `experts` and every expert of `layers` on the GPUs and no others, and runs the answer there. */
async function runPlaced(engine: ParityEngine, ids: number[], forced: number[], experts: Set<string>,
    layers: Set<number>, feed: FeedOptions = {}): Promise<[Setup, ReachedExperts]> {
    const listed = [...[...layers].sort((a, b) => a - b).map(layer => `${layer}:*`),
        ...sortExperts(experts).filter(e => !layers.has(getLayer(e)))];
    const placement = await engine.placeExperts({ gpu: listed });
    if (placement.gpu < placement.gpuListed)
        console.log(`  the GPUs hold ${placement.gpu} of the ${placement.gpuListed} experts placed on them`);
    return runSetup(engine, ids, forced, { gpu: placement.gpu, listed: placement.gpuListed }, feed);
}

/** Runs the answer with the experts as they are placed now, recording the experts it reaches; gets the setup, with
 *  the last copy's rows and decode speed, and the reached experts. `placed` is how the setup placed them. */
async function runSetup(engine: ParityEngine, ids: number[], forced: number[], placed?: Setup['placed'],
    feed: FeedOptions = {}): Promise<[Setup, ReachedExperts]> {
    await engine.startExpertRecord();
    const keys = { logprobs: TOP, force: forced.join(','), force_rows: feed.rows ?? 1 };
    const copies = await Promise.all(Array.from({ length: feed.conversations ?? 1 },
        () => runForced(engine, ids, forced.length, keys)));
    const record = await engine.stopExpertRecord();
    const reached = { gpu: new Set(record.gpu), cpu: new Set(record.cpu) };
    const { rows, stats } = copies.at(-1)!;
    const setup: Setup = { rows, tok_s: Math.round(stats.produced * 100_000 / Math.max(stats.decodeMs, 1e-9)) / 100,
        reached: countLayers(reached), cpu_computed: record.cpuComputed, ...placed && { placed } };
    console.log(`  ${rows.length} positions, ${setup.tok_s} tok/s, reached ${JSON.stringify(setup.reached)}`);
    return [setup, reached];
}

/** Runs one teacher-forced request and gets its rows and statistics. */
async function runForced(engine: ParityEngine, ids: number[], maxNew: number, keys: Record<string, string | number>)
    : Promise<{ rows: Row[]; stats: DoneStats }> {
    // A preempted request would be resubmitted with the same force= list after a longer prompt, misaligning its
    // rows; the check runs at most two requests at once on an otherwise idle engine, so none should be preempted.
    const rows: Row[] = [];
    for await (const e of engine.generate(ids, { maxNew, keys })) {
        if (e.type === 'logprob')
            rows.push(toRow(e));
        else if (e.type === 'done')
            return { rows, stats: e.stats };
    }
    throw new Error('The forced request ended without statistics.');
}

/** Sorts experts by layer, then by expert number. */
function sortExperts(experts: Iterable<string>): string[] {
    const key = (e: string) => e.split(':').map(Number);
    return [...experts].sort((a, b) => key(a)[0] - key(b)[0] || key(a)[1] - key(b)[1]);
}

function getLayer(expert: string): number {
    return Number(expert.split(':')[0]);
}

function union<T>(a: Set<T>, b: Set<T>): Set<T> {
    return new Set([...a, ...b]);
}

/**
 *  The answer-parity tool's results (scripts/model-parity.ts): their file format, which the snapshots in
 *  engine/tests/model_parity keep, and how two of them are compared and judged.
 */
import { mkdirSync, readdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { gunzipSync, gzipSync } from 'node:zlib';

import { findEngineOfProgram } from '../../src/base/engines.ts';

/** The folder of the kept snapshots, one subfolder per model pack (named by `getPackKey`). */
export const SNAPSHOTS = path.resolve(import.meta.dirname, '../../../engine/tests/model_parity');
/** Stable prefixes for parity comparisons: each saved snapshot embeds its pack key. */
const PACK_KEY_ENGINES: Readonly<Record<string, string>> = { 'strata-qwen4': 'q38', 'strata-ds41': 'ds41' };
/** How far a setup may move from its snapshot and still pass: this many times the snapshot's own cpu-vs-gpu KL. */
export const TOLERANCE = 2;

/** One forced position: the forced token's log probability, the hash of the logits, the most likely tokens' ids
 *  and their log probabilities. */
export type Row = [forcedLogprob: number, hash: string, ids: number[], logprobs: number[]];

/** How many of the experts a setup reached were on each side, and how many layers had all theirs on one side. */
export interface LayerCounts {
    gpu: number;
    cpu: number;
    layers_all_gpu: number;
    layers_all_cpu: number;
}

/** One expert placement's run in a result. */
export interface Setup {
    rows: Row[];
    /** Decode speed of the run's last conversation. */
    tok_s: number;
    reached: LayerCounts;
    /** Experts the CPU computed, each once a step (-1: an engine that does not say). */
    cpu_computed: number;
    /** How many of the experts placed in the GPUs' pools (`gpu`) or the RAM's pool (`ram`) the pool held, of the
     *  `listed`; absent from the probe, which keeps the engine's own placement. */
    placed?: { gpu?: number; ram?: number; listed: number };
}

/** A parity result or snapshot, as stored (gzipped compact JSON; the field names are the file's). */
export interface ParityResult {
    format: typeof FORMAT;
    version: 1;
    prompt: { text: string; ids: number[] };
    /** The answer every setup is fed (teacher forcing). */
    forced: number[];
    meta: {
        /** The checkout's commit, with `-dirty` when the engine's sources differ from it. */
        commit: string;
        /** Local time of the run, `YYYY-MM-DDTHH:MM:SS`; the newest snapshot is the default one. */
        date: string;
        /** Chooses the mixed setups' experts. */
        seed: number;
        pure_layers: number;
        noise_rows: number;
        /** Experts the `gpu` setup reached. */
        experts?: number;
        /** The setting (`NAME=VALUE`) of the `noise_env` setup's start. */
        noise_env?: string;
        /** The model pack's key (`getPackKey`). */
        pack: string;
        exe: string;
        exe_sha256: string;
        args: string[];
        env: Record<string, string>;
    };
    setups: Record<string, Setup>;
}

/** Agreement of two setups' rows. */
export interface RowComparison {
    /** Share of positions where the most likely token is the same. */
    top1: number;
    klMean: number;
    klMax: number;
    /** Whether both have every position and every logits hash is the same. */
    identical: boolean;
}

/** The `format` field of a result file. */
export const FORMAT = 'strata-model-parity';
/** The setups that need a start of their own, which a run may leave out. */
const OPTIONAL = new Set(['noise_env', 'gpu_stream']);
/** The setups meant to compute every expert on the GPU. */
const ALL_GPU_SETUPS = ['gpu', 'noise', 'pair', 'noise_env', 'gpu_stream'];

/** Prints each setup's agreement with `gpu` of `fresh` and with the same setup of `snapshot`, and a PASS or FAIL
 *  line; gets whether it passed. Without `exact`, a setup passes when its mean KL from the snapshot is at most
 *  TOLERANCE times the snapshot's cpu-vs-gpu mean KL; with it, only when its logits are bitwise the snapshot's. A
 *  setup whose requested placement did not fit in either run is not compared with the snapshot. */
export function report(fresh: ParityResult, snapshot?: ParityResult, exact = false): boolean {
    const { meta, setups, forced } = fresh;
    console.log(`\n${meta.pack} at ${meta.commit.slice(0, 9)}: ${forced.length} forced tokens, `
        + `${meta.experts} experts reached, seed ${meta.seed}`);
    console.log('| setup | tok/s | layers all GPU / all CPU | vs gpu: top-1, KL mean, KL max | vs snapshot |');
    console.log('|---|---:|---|---|---|');
    let ok = true, tolerance = 0, old = snapshot;
    for (const name of ALL_GPU_SETUPS) {
        const setup = setups[name];
        if (!setup || !(name === 'gpu_stream' ? setup.cpu_computed : setup.reached.cpu))
            continue;
        const { placed } = setup;
        const held = !placed || (placed.ram ?? placed.gpu) === placed.listed;
        const pool = name === 'gpu_stream' ? "RAM's pool holds" : 'GPUs hold';
        const lead = held ? 'FAIL: ' : `note: the ${pool} too few experts, so `;
        console.log(`${lead}the \`${name}\` setup used CPU experts`);
        if (held)
            ok = false;
    }
    if (old) {
        const missing = Object.keys(old.setups).filter(name => !(name in setups) && name !== 'probe').sort();
        if (missing.some(name => !OPTIONAL.has(name))) {
            console.log(`FAIL: setups missing from result: ${missing.join(', ')}`);
            ok = false;
        }
        for (const name of missing.filter(name => OPTIONAL.has(name)))
            console.log(`note: ${name} not run (--${name.replace('_', '-')})`);
        tolerance = TOLERANCE * compareRows(old.setups.cpu.rows, old.setups.gpu.rows).klMean;
        if (!areSame(old.forced.slice(0, forced.length), forced) || !areSame(old.prompt.ids, fresh.prompt.ids)
            || old.meta.pack !== meta.pack) {
            console.log('FAIL: incompatible snapshot pack or tokens');
            ok = false;
            old = undefined;
        }
    }
    for (const [name, setup] of Object.entries(setups)) {
        if (setup.rows.length !== forced.length || !setup.rows.length) {
            console.log(`FAIL: ${name} did not report every forced position`);
            ok = false;
        }
        const vsGpu = name === 'gpu' ? '-' : describe(compareRows(setup.rows, setups.gpu.rows));
        // A snapshot without gpu_stream has its `gpu`, which should give the same numbers
        const oldName = old && !(name in old.setups) && name === 'gpu_stream' ? 'gpu' : name;
        const oldSetup = old?.setups[oldName];
        const why = getIncomparability(setup), oldWhy = oldSetup && getIncomparability(oldSetup);
        let vsOld = '-';
        if (!old || name === 'probe') {
            // nothing to compare: the probe's placement is the engine's own, which the check does not control
        } else if (why) {
            vsOld = `not comparable: ${why}`;
        } else if (oldWhy) {
            vsOld = `not comparable: the snapshot's ${oldWhy}`;
        } else if (!oldSetup) {
            vsOld = 'FAIL: setup missing from snapshot';
            ok = false;
        } else {
            const oldRows = oldSetup.rows.slice(0, forced.length);
            const m = compareRows(setup.rows, oldRows);
            const passed = (m.identical || !exact && m.klMean <= tolerance) && setup.rows.length === oldRows.length;
            ok &&= passed;
            vsOld = (m.identical ? 'identical' : describe(m)) + (passed ? '' : ' FAIL')
                + (oldName === name ? '' : ` (its ${oldName})`);
        }
        const layers = setup.reached;
        console.log(`| ${name} | ${setup.tok_s} | ${layers.layers_all_gpu} / ${layers.layers_all_cpu} | ${vsGpu} | `
            + `${vsOld} |`);
    }
    if (old) {
        const rule = exact ? 'bitwise identical'
            : `mean KL at most ${tolerance.toExponential(2)}, ${TOLERANCE}x the snapshot's cpu-vs-gpu`;
        console.log(`${ok ? 'PASS' : 'FAIL'} against ${old.meta.commit.slice(0, 9)} (${rule})`);
    }
    return ok;
}

/** Compares two setups' rows at the positions both have. */
export function compareRows(a: Row[], b: Row[]): RowComparison {
    const n = Math.min(a.length, b.length);
    const kls = a.slice(0, n).map((x, i) => getKlDivergence(x, b[i]));
    const sameTop = a.slice(0, n).filter((x, i) => x[2][0] === b[i][2][0]).length;
    return {
        top1: sameTop / Math.max(n, 1), klMean: kls.reduce((s, kl) => s + kl, 0) / Math.max(n, 1),
        klMax: kls.reduce((m, kl) => Math.max(m, kl), 0),
        identical: a.length > 0 && a.length === b.length && a.every((x, i) => x[1] !== '' && x[1] === b[i][1]),
    };
}

/** Gets KL(P || Q) of two rows' next-token distributions from their listed tokens: P's tokens, each with Q's log
 *  probability where Q lists it (else Q's least listed one, which Q's own is below), and the rest of each as one
 *  bucket. An approximation: it never counts the tokens neither lists. */
export function getKlDivergence(p: Row, q: Row): number {
    const qLogprobs = new Map(q[2].map((id, i) => [id, q[3][i]]));
    const floor = Math.min(...q[3]);
    let kl = 0, pRest = 1, qRest = 1;
    p[2].forEach((id, i) => {
        const lp = p[3][i], qLp = qLogprobs.get(id) ?? floor;
        kl += Math.exp(lp) * (lp - qLp);
        pRest -= Math.exp(lp);
        qRest -= Math.exp(qLp);
    });
    pRest = Math.max(pRest, 1e-12);
    qRest = Math.max(qRest, 1e-12);
    return Math.max(kl + pRest * Math.log(pRest / qRest), 0);
}

/** Reads a gzipped result file, refusing one of another format. */
export function loadResult(file: string): ParityResult {
    const result = JSON.parse(gunzipSync(readFileSync(file)).toString('utf8'));
    if (result?.format !== FORMAT || result.version !== 1)
        throw new Error(`${file} is not a parity result of version 1.`);
    return result;
}

/** Writes `result` as compact, gzipped JSON, making its folder if needed. */
export function saveResult(result: ParityResult, file: string): void {
    mkdirSync(path.dirname(file), { recursive: true });
    writeFileSync(file, gzipSync(JSON.stringify(result), { level: 9 }));
}

/** Gets the newest snapshot of the pack `packKey` (by its date), other than the file `exclude`. */
export function findSnapshot(packKey: string, exclude?: string): ParityResult | undefined {
    const packFolder = path.join(SNAPSHOTS, packKey);
    let names: string[] = [];
    try {
        names = readdirSync(packFolder).filter(f => f.endsWith('.json.gz'));
    } catch {
        return undefined;
    }
    const skipped = exclude && realpathSync(exclude);
    return names.map(f => path.join(packFolder, f)).filter(f => realpathSync(f) !== skipped).map(loadResult)
        .reduce<ParityResult | undefined>((newest, r) => (newest && newest.meta.date >= r.meta.date ? newest : r),
            undefined);
}

/** Names the model pack of a run by its engine program (from the program's file name) and the pack folder's name,
 *  e.g. `q38-iq3_s`. */
export function getPackKey(exe: string, pack: string | undefined): string {
    const engine = findEngineOfProgram(exe);
    return `${(engine && PACK_KEY_ENGINES[engine.name]) ?? 'engine'}-${path.basename(pack ?? 'nopack')}`;
}

/** Says why a setup did not run as it asked: its GPUs held too few of the experts placed on them, or (gpu_stream)
 *  the CPU computed experts; undefined when it did. */
function getIncomparability(setup: Setup): string | undefined {
    const placed = setup.placed;
    if (placed?.gpu !== undefined && placed.gpu !== placed.listed)
        return `the GPUs held ${placed.gpu} of ${placed.listed}`;
    if (placed?.ram !== undefined && setup.cpu_computed)
        return `the CPU computed ${setup.cpu_computed} experts (the RAM held ${placed.ram} of ${placed.listed})`;
    return undefined;
}

/** Formats agreement, divergence and the logits-hash check for the printed table. */
function describe(m: RowComparison): string {
    return `${(100 * m.top1).toFixed(1)}%, ${m.klMean.toExponential(2)}, ${m.klMax.toExponential(2)}`
        + (m.identical ? ' (identical)' : '');
}

function areSame(a: readonly number[], b: readonly number[]): boolean {
    return a.length === b.length && a.every((x, i) => x === b[i]);
}

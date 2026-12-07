/**
 *  Makes Qwen3.8's drafter file (`mtp-q2_0.gguf`, which drafter-pack.ts turns into the engine's drafter folder) from
 *  Qwen's full-precision release, whose safetensors files hold the drafter's 31 `mtp.*` tensors in BF16. A port of
 *  Strata's tools/mtp_pack.py with `--experts q2_0`, whose output it reproduces byte for byte:
 *
 *  - The 512 routed experts become Q2_0 (the main model's expert format): blocks of 64 values, each value one of
 *    {-1, 0, 1, 2} times the block's F16 scale, which is the one of 17 candidates that fits the block best.
 *  - The 1-D norm weights become F32, and the other tensors stay BF16.
 */
import { readdir, stat } from 'node:fs/promises';
import path from 'node:path';

import { DRAFTER_ARCH } from './drafter-pack.ts';
import { readFileRange, writeGguf } from './gguf.ts';

/** One BF16 tensor of a safetensors file. */
export interface SafetensorsTensor {
    name: string;
    /** Dimensions, outermost first (safetensors' order, the reverse of GGUF's). */
    shape: number[];
    file: string;
    /** Where its data starts in `file`. */
    offset: number;
}

/** Finds the drafter's tensors in the safetensors files of `folder` (Qwen's release, or the files of it that hold
 *  them). Returns undefined if none of them holds a drafter tensor; throws if some are missing or not BF16. */
export async function findDrafterTensors(folder: string): Promise<SafetensorsTensor[] | undefined> {
    const files = (await readdir(folder)).filter(n => /\.safetensors$/i.test(n)).sort().map(n => path.join(folder, n));
    const tensors = (await Promise.all(files.map(readSafetensorsHeader))).flat().filter(t => t.name.startsWith('mtp.'));
    if (!tensors.length)
        return undefined;
    const names = new Set<string>();
    for (const t of tensors) {
        if (names.has(t.name))
            throw new RangeError(`The safetensors files in ${folder} repeat the drafter's ${t.name}.`);
        names.add(t.name);
    }
    const missing = DRAFTER_TENSORS.filter(name => !names.has(name));
    if (missing.length)
        throw new RangeError(`The safetensors files in ${folder} lack the drafter's ${missing.join(', ')}.`);
    return tensors.filter(t => DRAFTER_TENSORS.includes(t.name)).sort((a, b) => (a.name < b.name ? -1 : 1));
}

/** Writes the drafter GGUF file `out` from the drafter's BF16 tensors. Quantizing the experts takes minutes;
 *  `log` gets a line for each of the two expert tensors. */
export async function makeDrafterGguf(tensors: SafetensorsTensor[], out: string, log: (line: string) => void)
    : Promise<void> {
    await writeGguf(out, {
        'general.architecture': DRAFTER_ARCH,
        'strata.mtp.source': 'Qwen/Qwen3.8-Flash-Next BF16 checkpoint, mtp.* tensors',
        'strata.mtp.source_sha256': SOURCE_SHA256,
        'strata.mtp.expert_format': 'q2_0',
        'strata.mtp.expert_quantizer': 'per-block MSE scale search',
    }, tensors.map(t => {
        const typeName = t.name.includes('.experts.') ? 'Q2_0' : t.shape.length === 1 ? 'F32' : 'BF16';
        return { name: t.name, shape: t.shape.toReversed(), typeName, getData: () => typeName === 'Q2_0'
            ? quantizeExperts(t, log)
            : readBf16(t, 0, t.shape).then(data => typeName === 'F32' ? Buffer.from(getFloats(data).buffer) : data) };
    }));
}

/** The drafter's tensors in Qwen3.8's release. */
const DRAFTER_TENSORS: readonly string[] = ['mtp.fc_embedding.weight', 'mtp.fc_hidden.weight',
    'mtp.hyper_connection_mixer.hc_norm.weight', 'mtp.hyper_connection_mixer.input_mix_weight_down.weight',
    'mtp.hyper_connection_mixer.input_mix_weight_up.weight', ...['attn', 'mlp'].flatMap(part => [
        `mtp.layers.0.${part}_hyper_connection.block_inject_weight.weight`,
        `mtp.layers.0.${part}_hyper_connection.hc_norm.weight`,
        `mtp.layers.0.${part}_hyper_connection.input_mix_weight_down.weight`,
        `mtp.layers.0.${part}_hyper_connection.input_mix_weight_up.weight`]),
    'mtp.layers.0.mlp.experts.down_proj', 'mtp.layers.0.mlp.experts.gate_up_proj', 'mtp.layers.0.mlp.gate.weight',
    'mtp.layers.0.mlp.shared_expert.down_proj.weight', 'mtp.layers.0.mlp.shared_expert.gate_proj.weight',
    'mtp.layers.0.mlp.shared_expert.up_proj.weight', 'mtp.layers.0.mlp.shared_expert_gate.weight',
    'mtp.layers.0.self_attn.indexer.index_qk_proj.weight', 'mtp.layers.0.self_attn.indexer.k_layernorm.weight',
    'mtp.layers.0.self_attn.indexer.q_layernorm.weight', 'mtp.layers.0.self_attn.k_norm.weight',
    'mtp.layers.0.self_attn.k_proj.weight', 'mtp.layers.0.self_attn.o_proj.weight',
    'mtp.layers.0.self_attn.q_norm.weight', 'mtp.layers.0.self_attn.q_proj.weight',
    'mtp.layers.0.self_attn.v_proj.weight', 'mtp.pre_fc_norm_embedding.weight', 'mtp.pre_fc_norm_hidden.weight'];

/** mtp_pack.py's `strata.mtp.source_sha256`: a hash of the SHA-256 of each drafter tensor of the release Strata
 *  pinned (revision de4b8e4d43b917e7706784d8bb445c9af86a3540). This converter does not check that its input is that
 *  release; the value only keeps the output identical to mtp_pack.py's. */
const SOURCE_SHA256 = '4ef372235caf4a756be32c0c62856c251d24df3d785a0c7a9e8c7181e27a6e8c';

/** Reads the drafter entries of a safetensors header. Refuses non-BF16 or incomplete tensor data. */
async function readSafetensorsHeader(file: string): Promise<SafetensorsTensor[]> {
    const { size } = await stat(file);
    const length = Number((await readFileRange(file, 0, 8)).readBigUInt64LE());
    if (!Number.isSafeInteger(length) || length <= 0 || length > size - 8)
        throw new RangeError(`${path.basename(file)}: invalid safetensors header size.`);
    const json = await readFileRange(file, 8, length);
    const header = JSON.parse(json.toString('utf8')) as Record<string, {
        dtype: string; shape: number[]; data_offsets: [number, number];
    }>;
    return Object.entries(header).filter(([name]) => name.startsWith('mtp.')).map(([name, t]) => {
        if (t.dtype !== 'BF16')
            throw new RangeError(`${path.basename(file)}: ${name} is ${t.dtype}; BF16 was expected.`);
        const [start, end] = t.data_offsets;
        const bytes = t.shape.reduce((a, b) => a * b, 2);
        if (!t.shape.length || !t.shape.every(n => Number.isSafeInteger(n) && n > 0)
            || !Number.isSafeInteger(bytes) || !Number.isSafeInteger(start) || !Number.isSafeInteger(end)
            || start < 0 || end - start !== bytes || end > size - 8 - length)
            throw new RangeError(`${path.basename(file)}: ${name} has an invalid shape or data range.`);
        return { name, shape: t.shape, file, offset: 8 + length + start };
    });
}

/** Quantizes an expert tensor (experts outermost) to Q2_0 one expert at a time: the whole of the gate-and-up tensor
 *  would take 6.7 GB as float32. */
async function quantizeExperts(t: SafetensorsTensor, log: (line: string) => void): Promise<Buffer> {
    log(`Quantizing the drafter's ${t.name}.`);
    const [experts, ...expertShape] = t.shape;
    const parts: Buffer[] = [];
    for (let e = 0; e < experts; e++)
        parts.push(quantizeQ2(getFloats(await readBf16(t, e, expertShape))));
    return Buffer.concat(parts);
}

/** Reads the `index`th part of shape `shape` of a BF16 tensor. */
function readBf16(t: SafetensorsTensor, index: number, shape: number[]): Promise<Buffer> {
    const bytes = shape.reduce((a, b) => a * b, 2);
    return readFileRange(t.file, t.offset + index * bytes, bytes);
}

/** Gets BF16 values as float32 (exactly: BF16 is float32's upper half). */
function getFloats(bf16: Buffer): Float32Array {
    const halves = new Uint16Array(bf16.buffer, bf16.byteOffset, bf16.length / 2);
    const words = new Uint32Array(halves.length);
    for (let i = 0; i < halves.length; i++)
        words[i] = halves[i] << 16;
    return new Float32Array(words.buffer);
}

/** Quantizes values to Q2_0 blocks (an F16 scale d, then 16 bytes of 2-bit codes q + 1, four a byte, the first in
 *  the low bits) as mtp_pack.py did with numpy in float32: of the 17 scales from amax / 2 (the +2 level reaches the
 *  largest value) to amax (ggml's reference), the one with the least squared error, then each value divided by the
 *  stored scale, rounded half to even and clamped to [-1, 2]. */
function quantizeQ2(values: Float32Array): Buffer {
    const blocks = values.length / 64, out = Buffer.alloc(blocks * 18);
    const scale = new Float16Array(1), scaleBits = new Uint16Array(scale.buffer);
    const errors = new Float64Array(8);
    const add = (a: number, b: number) => Math.fround(a + b);
    for (let b = 0; b < blocks; b++) {
        const x = values.subarray(b * 64, b * 64 + 64);
        let amax = 0;
        for (let i = 0; i < 64; i++)
            amax = Math.max(amax, Math.abs(x[i]));
        let best = Infinity, bestScale = 0;
        for (let k = 0; k <= 16; k++) {
            const d = Math.fround(amax * (0.5 + k / 32)), inverse = d > 0 ? Math.fround(1 / d) : 0;
            // numpy's pairwise sum of 64 float32 values: eight running sums, then added in pairs
            errors.fill(0);
            for (let i = 0; i < 64; i++) {
                const e = Math.fround(Math.fround(getCode(x[i], inverse) * d) - x[i]);
                errors[i & 7] = add(errors[i & 7], Math.fround(e * e));
            }
            const error = add(add(add(errors[0], errors[1]), add(errors[2], errors[3])),
                add(add(errors[4], errors[5]), add(errors[6], errors[7])));
            if (error < best) {
                best = error;
                bestScale = d;
            }
        }
        scale[0] = bestScale;
        out.writeUInt16LE(scaleBits[0], b * 18);
        const inverse = scale[0] > 0 ? Math.fround(1 / scale[0]) : 0;
        for (let i = 0; i < 64; i++)
            out[b * 18 + 2 + (i >> 2)] |= (getCode(x[i], inverse) + 1) << 2 * (i & 3);
    }
    return out;
}

/** Gets a value's Q2_0 level: `value * inverse` in float32, rounded half to even (numpy's rint), clamped to [-1, 2]. */
function getCode(value: number, inverse: number): number {
    const v = Math.fround(value * inverse), r = Math.round(v);
    return Math.min(2, Math.max(-1, r - v === 0.5 && r % 2 !== 0 ? r - 1 : r));
}

/**
 *  The drafter folder the engine reads through `--mtp`: a model's multi-token-prediction (MTP) layer, made from one
 *  of two sources.
 *
 *  - Qwen3.8's drafter file. Qwen's own release has the layer, but the quantized GGUF files leave it out. Strata's
 *    tools/mtp_fetch.py took it from Qwen's release and stored it as one GGUF file (`mtp-q2_0.gguf`,
 *    general.architecture `qwen4exp-mtp`). buildDrafter is a port of Strata's tools/mtp_rt.py, whose output it
 *    reproduces byte for byte.
 *  - The MTP block that a model's own GGUF holds after its trunk (Qwen4-35B-A3B's and Qwen3.6-35B-A3B's blk.40,
 *    llama.cpp's `nextn` tensors). buildInFileDrafter gives its tensors the drafter file's names, as Strata's
 *    tools/mtp_qwen4_rt.py did for the MTP file Qwen4 was first published with. Qwen3.6's block has plain norms
 *    where Qwen4's has hyper-connections; they keep the names of Qwen's own release (`input_layernorm`, ...).
 *
 *  The folder holds:
 *
 *  - experts.bin: the routed experts, one blob each. From the drafter file, in the engine's Q2_0 blob layout: gate
 *    and up rows interleaved (2r = gate row r, 2r + 1 = up row r), then the down rows; the Q2_0 codes of all of them,
 *    then their F16 scales. From a model's MTP block, the GGUF's gate, up and down rows as stored.
 *  - experts.txt (from a model's MTP block only): `format native`, then the experts' ggml types and sizes.
 *  - dense.bin, dense.txt: every other tensor, 256-byte aligned, listed as `name kind rows cols offset bytes`. The
 *    large projections become Q8_0 (ggml's reference rounding), the norm weights F32 and the rest BF16. The drafter
 *    file's norm weights get Gemma's "+1"; a model's GGUF stores them with it.
 *  - draft_vocab.bin: the draft head's token subset, Strataq's data/draft_vocab.bin (made for Qwen3.8, whose
 *    vocabulary Qwen4-35B-A3B shares).
 */
import { copyFile, mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';

import { STRATAQ_FOLDER } from '../engine/builds.ts';
import {
    DECODABLE_TYPES, decodeValues, readFileRange, readGguf, readGgufModel, roundToBf16, type GgufModel,
    type GgufTensor,
} from './gguf.ts';
import { getTrunkLayerCount, writeExpertsBin } from './qwen38-pack.ts';

/** The architecture a drafter GGUF file declares, which tells it from a model. */
export const DRAFTER_ARCH = 'qwen4exp-mtp';

/** Writes the engine's drafter folder `out` from the drafter GGUF file `file`. Throws if the file is not one. */
export async function buildDrafter(file: string, out: string): Promise<void> {
    const gguf = await readGguf(file);
    if (gguf.metadata['general.architecture'] !== DRAFTER_ARCH)
        throw new RangeError(`${path.basename(file)} is not a Qwen3.8 drafter (${DRAFTER_ARCH}).`);
    const tensors = new Map(gguf.tensors.map(t => [t.name, t]));
    const read = (t: GgufTensor) => readFileRange(file, t.offset, t.bytes!);
    await mkdir(out, { recursive: true });

    const gateUp = tensors.get('mtp.layers.0.mlp.experts.gate_up_proj');
    const down = tensors.get('mtp.layers.0.mlp.experts.down_proj');
    if (gateUp?.typeName !== 'Q2_0' || down?.typeName !== 'Q2_0' || gateUp.bytes !== EXPERTS * BLOB / 3 * 2
        || down.bytes !== EXPERTS * BLOB / 3
        || gateUp.shape.join(',') !== [HIDDEN, 2 * EXPERT_WIDTH, EXPERTS].join(',')
        || down.shape.join(',') !== [EXPERT_WIDTH, HIDDEN, EXPERTS].join(','))
        throw new RangeError(`${path.basename(file)}: the experts are not Q2_0 tensors of Qwen3.8's shape.`);
    const [gateUpBytes, downBytes] = await Promise.all([read(gateUp), read(down)]);
    const blobs = Array.from({ length: EXPERTS }, (_, e) => getExpertBlob(
        gateUpBytes.subarray(e * BLOB / 3 * 2, (e + 1) * BLOB / 3 * 2),
        downBytes.subarray(e * BLOB / 3, (e + 1) * BLOB / 3)));
    await writeFile(path.join(out, 'experts.bin'), Buffer.concat(blobs));

    const dense = gguf.tensors.filter(t => !t.name.includes('experts.'));
    const odd = dense.find(t => t.typeName !== 'BF16' && t.typeName !== 'F32');
    if (odd)
        throw new RangeError(`The drafter's ${odd.name} is ${odd.typeName}; BF16 or F32 was expected.`);
    await writeDense(out, dense.map(t => ({ name: t.name.replace(/^mtp\./, '').replace(/^layers\.0\./, ''),
        shape: t.shape, getValues: async () => decodeValues(await read(t), t.typeName) })), true);
    await copyDraftVocab(out);
}

/** Finds the MTP block of the model whose single or first GGUF file is `firstShard`, if it has one whose tensors
 *  buildInFileDrafter can convert. */
export async function hasInFileDrafter(firstShard: string): Promise<boolean> {
    return planInFileDrafter(await readGgufModel(firstShard)) !== undefined;
}

/** Writes the engine's drafter folder `out` from the MTP block of the model whose single or first GGUF file is
 *  `firstShard`. `log` gets a line for each step. Throws if the model has no MTP block that this can convert. */
export async function buildInFileDrafter(firstShard: string, out: string, log: (line: string) => void)
    : Promise<void> {
    const model = await readGgufModel(firstShard);
    const plan = planInFileDrafter(model);
    if (!plan)
        throw new RangeError(`${path.basename(firstShard)} has no MTP block that Strataq can make a drafter of.`);
    const { layer, ehProj, dense, experts } = plan, [gate, , down] = experts;
    log(`Making the drafter from the model's MTP block (blk.${layer}).`);
    await mkdir(out, { recursive: true });
    const read = async (t: ModelTensor) =>
        decodeValues(await readFileRange(t.file.path, t.offset, t.bytes!), t.typeName);
    // eh_proj's columns: those for the token's embedding, then those for the hidden state
    const [width, rows] = ehProj.shape, half = width / 2;
    const getHalf = (first: number) => async () => {
        const values = await read(ehProj);
        return Float32Array.from({ length: rows * half }, (_, i) => values[Math.floor(i / half) * width + first
            + i % half]);
    };
    await writeDense(out, [
        { name: 'fc_embedding.weight', shape: [half, rows], getValues: getHalf(0) },
        { name: 'fc_hidden.weight', shape: [half, rows], getValues: getHalf(half) },
        ...dense.map(({ name, tensor }) => ({ name, shape: tensor.shape, getValues: () => read(tensor) })),
    ], false);

    const [embedWidth, ffWidth, count] = gate.shape;
    const blob = experts.reduce((sum, t) => sum + t.bytes! / count, 0);
    await writeExpertsBin(model, [{ layer, tensors: experts, offset: 0, blob, isNvfp4: false }], count,
        path.join(out, 'experts.bin'), () => {});
    await writeFile(path.join(out, 'experts.txt'), ['format native', `gu_type ${gate.typeId}`,
        `d_type ${down.typeId}`, `n_expert ${count}`, `n_embd ${embedWidth}`, `n_ff ${ffWidth}`, `blob_bytes ${blob}`,
        ''].join('\n'));
    await copyDraftVocab(out);
}

/** Qwen3.8's hidden width, expert width and expert count. */
const HIDDEN = 2560, EXPERT_WIDTH = 640, EXPERTS = 512;
/** Bytes of one Q2_0 block (an F16 scale and 64 two-bit codes) and of one expert's blob. */
const Q2_BLOCK = 18, BLOB = 3 * (HIDDEN * EXPERT_WIDTH / 64 * Q2_BLOCK);
/** The projections the engine reads as Q8_0, by their name in the drafter folder. */
const Q8_TENSORS = new Set(['fc_embedding.weight', 'fc_hidden.weight', 'self_attn.q_proj.weight',
    'self_attn.k_proj.weight', 'self_attn.v_proj.weight', 'self_attn.o_proj.weight',
    'self_attn.indexer.index_qk_proj.weight', 'mlp.shared_expert.gate_proj.weight', 'mlp.shared_expert.up_proj.weight',
    'mlp.shared_expert.down_proj.weight']);

/** The drafter folder's name of each tensor of a model's MTP block that the engine reads, by its name in the GGUF
 *  without `blk.N.`, but for nextn.eh_proj, which becomes fc_embedding and fc_hidden: for a block with
 *  hyper-connections (Qwen4's), then for one with plain norms (Qwen3.6's). The block's indexer is left out: the
 *  drafter's attention reads every cell. */
const IN_FILE_NAMES: readonly Readonly<Record<string, string>>[] = [getBlockNames({
    'nextn.hc_head_norm.weight': 'hyper_connection_mixer.hc_norm.weight',
    'nextn.hc_head_down.weight': 'hyper_connection_mixer.input_mix_weight_down.weight',
    'nextn.hc_head_up.weight': 'hyper_connection_mixer.input_mix_weight_up.weight',
    ...Object.fromEntries([['attn', 'attn'], ['ffn', 'mlp']].flatMap(([from, to]) => [
        [`hc_${from}_norm.weight`, `${to}_hyper_connection.hc_norm.weight`],
        [`hc_${from}_down.weight`, `${to}_hyper_connection.input_mix_weight_down.weight`],
        [`hc_${from}_up.weight`, `${to}_hyper_connection.input_mix_weight_up.weight`],
        [`hc_${from}_inject.weight`, `${to}_hyper_connection.block_inject_weight.weight`]])),
}), getBlockNames({
    'attn_norm.weight': 'input_layernorm.weight', 'post_attention_norm.weight': 'post_attention_layernorm.weight',
    'nextn.shared_head_norm.weight': 'norm.weight',
})];

/** Gets the drafter folder's names of an MTP block's tensors: its input norms, then `residual`, the names of its
 *  residual's tensors, then those of its attention and MoE. */
function getBlockNames(residual: Record<string, string>): Record<string, string> {
    return {
        'nextn.enorm.weight': 'pre_fc_norm_embedding.weight', 'nextn.hnorm.weight': 'pre_fc_norm_hidden.weight',
        ...residual,
        'attn_q.weight': 'self_attn.q_proj.weight', 'attn_k.weight': 'self_attn.k_proj.weight',
        'attn_v.weight': 'self_attn.v_proj.weight', 'attn_output.weight': 'self_attn.o_proj.weight',
        'attn_q_norm.weight': 'self_attn.q_norm.weight', 'attn_k_norm.weight': 'self_attn.k_norm.weight',
        'ffn_gate_inp.weight': 'mlp.gate.weight', 'ffn_gate_inp_shexp.weight': 'mlp.shared_expert_gate.weight',
        'ffn_gate_shexp.weight': 'mlp.shared_expert.gate_proj.weight',
        'ffn_up_shexp.weight': 'mlp.shared_expert.up_proj.weight',
        'ffn_down_shexp.weight': 'mlp.shared_expert.down_proj.weight',
    };
}

/** A tensor of dense.bin: its name in the drafter folder, its dimensions (innermost first, as GGUF lists them) and
 *  a function that reads its values. */
interface DenseTensor {
    name: string;
    shape: number[];
    getValues(): Promise<Float32Array>;
}

/** A tensor of a model, with the file that holds it. */
type ModelTensor = NonNullable<ReturnType<GgufModel['tensors']['get']>>;

/** Finds the tensors of a model's MTP block (the first block after its trunk): nextn.eh_proj, the others of the
 *  first IN_FILE_NAMES that it has all of, with their names in the drafter folder, and the gate, up and down experts.
 *  Returns undefined when required tensors are missing or incompatible with this folder format. */
function planInFileDrafter(model: GgufModel) {
    const layer = getTrunkLayerCount(model.files[0].metadata);
    const names = IN_FILE_NAMES.find(names =>
        Object.keys(names).every(name => model.tensors.has(`blk.${layer}.${name}`)));
    if (layer === undefined || !names)
        return undefined;
    const sources = ['nextn.eh_proj.weight', ...Object.keys(names),
        ...['gate', 'up', 'down'].map(role => `ffn_${role}_exps.weight`)];
    const found = sources.map(name => model.tensors.get(`blk.${layer}.${name}`));
    if (found.some(t => t === undefined))
        return undefined;
    const tensors = found.filter((t): t is ModelTensor => t !== undefined), experts = tensors.slice(-3);
    const [gate, up, down] = experts, [embedWidth, ffWidth, count] = gate.shape;
    const [projectionWidth] = tensors[0].shape;
    if (tensors.some(t => t.bytes === undefined || t.shape.some(n => !Number.isSafeInteger(n) || n <= 0))
        || tensors.slice(0, -3).some(t => !DECODABLE_TYPES.has(t.typeName))
        || gate.typeName !== up.typeName || gate.shape.length !== 3
        || up.shape.join(',') !== gate.shape.join(',')
        || down.shape.join(',') !== [ffWidth, embedWidth, count].join(',')
        || experts.some(t => !Number.isInteger(t.bytes! / count))
        || tensors[0].shape.length !== 2 || projectionWidth % 64 !== 0)
        return undefined;
    // NVFP4 experts need scale tails; this drafter plan only copies the GGUF's weight rows.
    if (experts.some(t => t.typeName === 'NVFP4'))
        return undefined;
    return { layer, ehProj: tensors[0], experts,
        dense: Object.values(names).map((name, i) => ({ name, tensor: tensors[1 + i] })) };
}

/** Writes dense.bin and dense.txt in `out` from `tensors`, in the forms the top of this file gives; `plusOne` adds
 *  Gemma's "+1" to the norm weights. */
async function writeDense(out: string, tensors: DenseTensor[], plusOne: boolean) {
    const parts: Buffer[] = [], lines: string[] = [];
    let offset = 0;
    for (const t of tensors) {
        const values = await t.getValues();
        const kind = t.name.includes('norm') ? 'f32' : Q8_TENSORS.has(t.name) ? 'q8_0' : 'bf16';
        const data = kind === 'f32' ? toBuffer(plusOne ? values.map(v => v + 1) : values)
            : kind === 'q8_0' ? quantizeQ8(values) : toBuffer(roundToBf16(values));
        // GGUF lists dimensions innermost first; the engine's rows are the outermost one
        const rows = kind !== 'f32' && t.shape.length > 1 ? t.shape.at(-1)! : 1;
        const pad = -offset & 255;
        parts.push(Buffer.alloc(pad), data);
        offset += pad;
        lines.push(`${t.name} ${kind} ${rows} ${values.length / rows} ${offset} ${data.length}`);
        offset += data.length;
    }
    await writeFile(path.join(out, 'dense.bin'), Buffer.concat(parts));
    await writeFile(path.join(out, 'dense.txt'), lines.join('\n') + '\n');
}

/** Copies the checkout's draft vocabulary into the drafter folder `out`. */
function copyDraftVocab(out: string) {
    return copyFile(path.join(STRATAQ_FOLDER, 'data', 'draft_vocab.bin'), path.join(out, 'draft_vocab.bin'));
}

/** Gets one expert's blob from its gate-and-up rows (gate rows first, then up rows) and its down rows, all Q2_0. */
function getExpertBlob(gateUp: Buffer, down: Buffer): Buffer {
    const rowBytes = HIDDEN / 64 * Q2_BLOCK;
    const interleaved = Buffer.alloc(gateUp.length);
    for (let r = 0; r < EXPERT_WIDTH; r++) {
        gateUp.copy(interleaved, 2 * r * rowBytes, r * rowBytes, (r + 1) * rowBytes);
        gateUp.copy(interleaved, (2 * r + 1) * rowBytes, (EXPERT_WIDTH + r) * rowBytes,
            (EXPERT_WIDTH + r + 1) * rowBytes);
    }
    return Buffer.concat([getBlockParts(interleaved, 2, Q2_BLOCK), getBlockParts(down, 2, Q2_BLOCK),
        getBlockParts(interleaved, 0, 2), getBlockParts(down, 0, 2)]);
}

/** Gets bytes `from` to `to` of every Q2_0 block of `rows`, in order. */
function getBlockParts(rows: Buffer, from: number, to: number): Buffer {
    const blocks = rows.length / Q2_BLOCK, out = Buffer.alloc(blocks * (to - from));
    for (let b = 0; b < blocks; b++)
        rows.copy(out, b * (to - from), b * Q2_BLOCK + from, b * Q2_BLOCK + to);
    return out;
}

/** Quantizes values to Q8_0 as ggml's quantize_row_q8_0_ref does, in float32: blocks of 32, an F16 scale
 *  amax / 127, and each value divided by it rounded half away from zero. */
function quantizeQ8(values: Float32Array): Buffer {
    const blocks = values.length / 32, out = Buffer.alloc(blocks * 34);
    const scale = new Float16Array(1);
    for (let b = 0; b < blocks; b++) {
        let amax = 0;
        for (let i = 0; i < 32; i++)
            amax = Math.max(amax, Math.abs(values[b * 32 + i]));
        const d = Math.fround(amax / 127), inverse = d > 0 ? Math.fround(1 / d) : 0;
        scale[0] = d;
        out.writeUInt16LE(new Uint16Array(scale.buffer)[0], b * 34);
        for (let i = 0; i < 32; i++) {
            const v = Math.fround(values[b * 32 + i] * inverse);
            out.writeInt8(Math.sign(v) * Math.floor(Math.fround(Math.abs(v) + 0.5)), b * 34 + 2 + i);
        }
    }
    return out;
}

/** Gets a typed array's bytes as a Buffer, without copying. */
function toBuffer(array: ArrayBufferView) {
    return Buffer.from(array.buffer, array.byteOffset, array.byteLength);
}

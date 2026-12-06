/**
 *  Qwen3.8's drafter: the multi-token-prediction (MTP) layer, which Qwen's own release has but the quantized GGUF
 *  files leave out. Strata's tools/mtp_fetch.py took it from Qwen's release and stored it as one GGUF file
 *  (`mtp-q2_0.gguf`, general.architecture `qwen4exp-mtp`); this module turns that file into the folder the engine
 *  reads through `--mtp` (a port of Strata's tools/mtp_rt.py, whose output it reproduces byte for byte):
 *
 *  - experts.bin: the 512 routed experts in the engine's blob layout: gate and up rows interleaved (2r = gate row r,
 *    2r + 1 = up row r), then the down rows; the Q2_0 codes of all of them, then their F16 scales.
 *  - dense.bin, dense.txt: every other tensor, 256-byte aligned, listed as `name kind rows cols offset bytes`. The
 *    large projections become Q8_0 (ggml's reference rounding), the norm weights F32 with Gemma's "+1" applied, and
 *    the rest stay BF16.
 *  - draft_vocab.bin: the draft head's token subset, the checkout's data/draft_vocab.bin.
 */
import { copyFile, mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';

import { CHECKOUT_FOLDER } from '../engine/builds.ts';
import { readFileRange, readGguf, type GgufTensor } from './gguf.ts';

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

    const parts: Buffer[] = [], lines: string[] = [];
    let offset = 0;
    for (const t of gguf.tensors) {
        if (t.name.includes('experts.'))
            continue;
        const name = t.name.replace(/^mtp\./, '').replace(/^layers\.0\./, '');
        const { data, kind, rows, cols } = convertDense(t, name, await read(t));
        const pad = -offset & 255;
        parts.push(Buffer.alloc(pad), data);
        offset += pad;
        lines.push(`${name} ${kind} ${rows} ${cols} ${offset} ${data.length}`);
        offset += data.length;
    }
    await writeFile(path.join(out, 'dense.bin'), Buffer.concat(parts));
    await writeFile(path.join(out, 'dense.txt'), lines.join('\n') + '\n');
    await copyFile(path.join(CHECKOUT_FOLDER, 'data', 'draft_vocab.bin'), path.join(out, 'draft_vocab.bin'));
}

/** Qwen3.8's hidden width, expert width and expert count. */
const HIDDEN = 2560, EXPERT_WIDTH = 640, EXPERTS = 512;
/** Bytes of one Q2_0 block (an F16 scale and 64 two-bit codes) and of one expert's blob. */
const Q2_BLOCK = 18, BLOB = 3 * (HIDDEN * EXPERT_WIDTH / 64 * Q2_BLOCK);
/** The projections the engine reads as Q8_0, by their name without `mtp.` and `layers.0.`. */
const Q8_TENSORS = new Set(['fc_embedding.weight', 'fc_hidden.weight', 'self_attn.q_proj.weight',
    'self_attn.k_proj.weight', 'self_attn.v_proj.weight', 'self_attn.o_proj.weight',
    'self_attn.indexer.index_qk_proj.weight', 'mlp.shared_expert.gate_proj.weight', 'mlp.shared_expert.up_proj.weight',
    'mlp.shared_expert.down_proj.weight']);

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

/** Converts one non-expert tensor to the form the engine reads (see the top of this file). */
function convertDense(t: GgufTensor, name: string, raw: Buffer) {
    if (t.typeName === 'F32') {
        const values = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
        const plusOne = values.map(v => v + 1);
        return { data: Buffer.from(plusOne.buffer), kind: 'f32', rows: 1, cols: values.length };
    }
    if (t.typeName !== 'BF16')
        throw new RangeError(`The drafter's ${t.name} is ${t.typeName}; BF16 or F32 was expected.`);
    // GGUF lists dimensions innermost first; the engine's rows are the outermost one
    const rows = t.shape.at(-1)!, cols = t.shape.slice(0, -1).reduce((a, b) => a * b, 1);
    if (!Q8_TENSORS.has(name))
        return { data: raw, kind: 'bf16', rows, cols };
    const bf16 = new Uint16Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
    const values = new Float32Array(new Uint32Array(Array.from(bf16, h => h << 16)).buffer);
    return { data: quantizeQ8(values), kind: 'q8_0', rows, cols };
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

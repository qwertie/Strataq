/// <reference lib="esnext.float16" />
/**
 *  Makes the pack the Qwen3.8 engine (strata-qwen4) reads beside a GGUF of architecture `qwen4exp`
 *  (Qwen3.8-Flash-Next, Qwen4-35B-A3B). A port of the deleted terminal/tools/iq_pack.py, run without `--base` or
 *  `--skip-experts`. The experts stay in the GGUF, so the pack holds:
 *
 *  - native_experts.txt: each layer's expert formats and where its gate, up and down tensors are in the GGUF files.
 *    Written last: a pack without it is unfinished.
 *  - index.txt: every other tensor. The quantized ones are read from the GGUF by the engine; their rows give only
 *    their shape.
 *  - dense.bin: the float tensors in the form the engine reads them (FORM), converted where the GGUF stores them
 *    otherwise.
 *  - conversions.json: every converted tensor, how, and whether exactly.
 *  - hadamard.txt: for a model whose experts are stored rotated (prism.hadamard metadata).
 *  - experts.bin: the experts for an NVFP4 model, whose per-expert scales the GGUF form has no room for.
 *  - tokenizer/: see tokenizer-export.ts.
 *
 *  Unlike iq_pack.py, it needs no `--compat-bf16`: a conversion that rounds is made whenever the engine needs one,
 *  and recorded as rounded. It converts the types gguf.ts decodes (iq_pack.py used gguf-py's dequantizers for every
 *  type). It does not resume an interrupted experts.bin, nor reuse one from an earlier run.
 */
import { mkdir, open, rename, rm, stat, writeFile, type FileHandle } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import path from 'node:path';

import {
    DECODABLE_TYPES, decodeValues, readFileRange, readGgufModel, roundToBf16, widenBf16, type GgufFile, type GgufModel,
    type GgufTensor, type GgufValue,
} from './gguf.ts';
import { formatPythonJson, type JsonLike } from './python-format.ts';
import { writeTokenizer } from './tokenizer-export.ts';

/** Makes the pack of the model whose single or first GGUF file is `firstShard` in the folder `out`. `log` gets a
 *  line for each step. Throws, before any file of the pack changes, if the model cannot be packed. */
export async function buildQwen38Pack(firstShard: string, out: string, log: (line: string) => void): Promise<void> {
    const model = getTrunk(await readGgufModel(firstShard));
    const [first] = model.files;
    if (model.files.length > 1)
        log(`model shards: ${model.files.map(f => path.basename(f.path)).join(', ')}`);
    const experts = planExperts(model);
    const { layers } = experts;
    const hadamard = makeHadamardSpec(first.metadata, layers, layers[0].tensors[0].shape[0],
        layers[0].tensors[2].shape[0]);
    let table = experts.table;
    if (hadamard !== undefined) {
        table = markHadamardFolded(table);
        log(`prism.hadamard: ${hadamard.split('\n').filter(l => l.startsWith('layer ')).length} layer(s) of `
            + `Hadamard-folded experts (block ${first.metadata['prism.hadamard.block_size']}, `
            + `${first.metadata['prism.hadamard.sign_mode']} signs): hadamard.txt, native_experts.txt v5`);
    }
    await mkdir(out, { recursive: true });
    const file = (name: string) => path.join(out, name);
    await writeDense(model, out, log);
    const tokenizer = path.join(out, 'tokenizer');
    const hasTokenizer = await Promise.all(['vocab.json', 'chat_template.jinja']
        .map(n => isFile(path.join(tokenizer, n))));
    if (!hasTokenizer.every(Boolean))
        await writeTokenizer(first.metadata, tokenizer);
    if (hadamard === undefined)
        await rm(file('hadamard.txt'), { force: true });
    else
        await publish(file('hadamard.txt'), hadamard);
    // The GGUF holds NVFP4 weights without their scales, so the engine reads such experts from experts.bin
    if (layers.some(l => l.isNvfp4))
        await writeExpertsBin(model, layers, experts.expertCount, file('experts.bin'), log);
    await publish(file('native_experts.txt'), table);
}

/** What the Models tab shows while a model's pack is made: packs.ts logs it when it starts, and writeDense adds how
 *  far it is. */
export const PREPARING_MODEL = 'Preparing the model for the engine (first load only)';

/** One layer's routed experts, and where they go in experts.bin. */
export interface ExpertLayer {
    layer: number;
    /** The layer's gate, up and down expert tensors (ROLES). */
    tensors: ModelTensor[];
    /** Where the layer's experts start in experts.bin. */
    offset: number;
    /** Size of one expert in experts.bin: its gate, up and down rows, and NVFP4_TAIL if isNvfp4. */
    blob: number;
    /** Whether gate/up or down is NVFP4, which needs the per-expert scales after each expert. */
    isNvfp4: boolean;
}

/** A tensor of a model, with the file that holds it. */
type ModelTensor = GgufTensor & { file: GgufFile };

/** The roles of a layer's expert tensors, in the order an expert's rows are stored in a blob. */
const ROLES = ['gate', 'up', 'down'] as const;
/** The float types the engine reads from dense.bin; the others are read from the GGUF. */
const FLOAT_TYPES = new Set(['BF16', 'F32', 'F16']);
/** The index kind of each float type in dense.bin. Kind 3 is F32 that the loader narrows to F16. */
const KIND: Readonly<Record<string, string>> = { BF16: '4', F16: '5', F32: '2' };
/** The 28.8 GB per-layer embedding table, which the engine reads from its GGUF. */
const NOT_IN_PACK = new Set(['per_layer_token_embd.weight']);
/** Alignment of each tensor in dense.bin. */
const ALIGN = 64;
/** Size of the {s_gate, s_up, s_down, 0} F32 scales after an NVFP4 expert in experts.bin. */
const NVFP4_TAIL = 16;
/** The quantized PLE key formats the engine reads from the GGUF itself; another quantized key is converted. */
const NATIVE_PLE_KEY = new Set(['Q2_0', 'Q8_0', 'IQ3_XXS', 'IQ4_XS']);
/** The name of this tool in the files it writes. */
const TOOL = 'app/src/packs/qwen38-pack.ts';

/** The float form the engine reads each of these tensors in (keyed by name without `blk.N.`): its residual,
 *  router, GDN, QSA and PLE kernels read the small projections as BF16, the norms as F32 and the PLE conv as F16.
 *  ISTA-DASLab's files store them so; others (Unsloth's UD-Q4_K_XL: F32 routers, Q8_0 hyper-connection
 *  projections) are converted. A tensor not named here is written as stored (floats) or read from the GGUF
 *  (quantized). */
const FORM: Readonly<Record<string, string>> = {
    'ffn_gate_inp.weight': 'BF16', 'ffn_gate_inp_shexp.weight': 'BF16',
    'hc_attn_down.weight': 'BF16', 'hc_attn_up.weight': 'BF16', 'hc_attn_inject.weight': 'BF16',
    'hc_ffn_down.weight': 'BF16', 'hc_ffn_up.weight': 'BF16', 'hc_ffn_inject.weight': 'BF16',
    'output_hc_down.weight': 'BF16', 'output_hc_up.weight': 'BF16',
    'indexer.k_proj.weight': 'BF16', 'indexer.q_proj.weight': 'BF16',
    'ssm_alpha.weight': 'BF16', 'ssm_beta.weight': 'BF16',
    'ple_key.weight': 'BF16', 'ple_value.weight': 'BF16', 'ple_conv1d.weight': 'F16',
    'attn_q_norm.weight': 'F32', 'attn_k_norm.weight': 'F32', 'hc_attn_norm.weight': 'F32',
    'hc_ffn_norm.weight': 'F32', 'output_hc_norm.weight': 'F32', 'indexer.q_norm.weight': 'F32',
    'indexer.k_norm.weight': 'F32', 'ple_norm_conv.weight': 'F32', 'ple_norm_key.weight': 'F32',
    'ple_norm_query.weight': 'F32', 'ssm_a': 'F32', 'ssm_conv1d.weight': 'F32', 'ssm_dt.bias': 'F32',
    'ssm_norm.weight': 'F32',
};

/** Gets the number of a `qwen4exp` model's trunk layers: its blocks less the MTP blocks after them
 *  (`nextn_predict_layers`; Qwen4-35B-A3B's blk.40), which the engine counts apart. `metadata` is the model's.
 *  Returns undefined if it has no block count. */
export function getTrunkLayerCount(metadata: Record<string, GgufValue>): number | undefined {
    const get = (key: string) => metadata[`${metadata['general.architecture']}.${key}`];
    const blocks = get('block_count');
    return typeof blocks === 'number' ? blocks - Number(get('nextn_predict_layers') ?? 0) : undefined;
}

/** Checks that every tensor of `model` that the engine reads from the pack in a float form (FORM) is stored in a
 *  type this file can convert to it. Throws, naming the tensors by name pattern and type, if not. Needs only the
 *  model's headers, so that pin-downloads.ts checks the packs Strataq offers for download with it. */
export function checkTensorTypes(model: GgufModel): void {
    // The tensors that cannot be converted, by type and form, and their names with `blk.*.` for `blk.N.`
    const groups = new Map<string, { type: string; form?: string; names: Set<string>; count: number }>();
    for (const t of getPackTensors(getTrunk(model))) {
        if (isReadFromGguf(t) || DECODABLE_TYPES.has(t.typeName))
            continue;
        const form = getForm(t.name), key = `${t.typeName} ${form}`;
        const group = groups.get(key) ?? { type: t.typeName, form, names: new Set<string>(), count: 0 };
        group.names.add(t.name.replace(/^blk\.\d+\./, 'blk.*.'));
        group.count++;
        groups.set(key, group);
    }
    if (!groups.size)
        return;
    const lines = [...groups.values()].map(({ type, form, names, count }) => count === 1
        ? `- 1 tensor (${[...names][0]}) is ${type}; the engine reads it as ${form}.`
        : `- ${count} tensors (${[...names].join(', ')}) are ${type}; the engine reads them as ${form}.`);
    throw new Error('Strataq checked this model file and cannot prepare it for its engine: some of its tensors are '
        + 'stored in a type that Strataq cannot convert to the form the engine reads them in.\n'
        + `${lines.join('\n')}\nStrataq converts ${[...DECODABLE_TYPES].join(', ')} tensors. Choose another pack `
        + '(quantization) of this model on the Download tab.');
}

/** Gets the tensors of `model` that the pack's index lists: all but the experts and NOT_IN_PACK. */
function getPackTensors(model: GgufModel): ModelTensor[] {
    return [...model.tensors.values()].filter(t => !isExpert(t.name) && !NOT_IN_PACK.has(t.name));
}

/** Gets `model` without the tensors of its MTP blocks (getTrunkLayerCount), which the pack leaves out. */
function getTrunk(model: GgufModel): GgufModel {
    const trunk = getTrunkLayerCount(model.files[0].metadata) ?? Infinity;
    const isTrunk = (name: string) => Number(/^blk\.(\d+)\./.exec(name)?.[1] ?? -1) < trunk;
    return { ...model, tensors: new Map([...model.tensors].filter(([name]) => isTrunk(name))) };
}

/** Plans native_experts.txt: each layer's expert formats, blob size and GGUF offsets (absolute in the file that
 *  holds each tensor). A layer whose experts are not in the first file names its file; one whose roles are in
 *  different files names a file per role (`gate,up,down`), which makes the table v4 so that an older engine refuses
 *  it. Throws if the model's experts cannot be packed. */
function planExperts(model: GgufModel) {
    const { tensors } = model, [first] = model.files;
    const layerNumbers = [...tensors.keys()].filter(isExpert).map(n => Number(n.split('.')[1]));
    if (!layerNumbers.length)
        throw new Error('The model has no expert tensors (blk.N.ffn_{gate,up,down}_exps.weight).');
    const layerCount = 1 + Math.max(...layerNumbers);
    // The routers' rows are the experts kept (pruned models have fewer than 512)
    const getExpertCount = (layer: number) => {
        const router = tensors.get(`blk.${layer}.ffn_gate_inp.weight`);
        if (!router)
            throw new Error(`Layer ${layer} has no router (blk.${layer}.ffn_gate_inp.weight).`);
        return router.shape[1];
    };
    const expertCount = getExpertCount(0);
    const layers: ExpertLayer[] = [], lines: string[] = [];
    let offset = 0;
    for (let layer = 0; layer < layerCount; layer++) {
        if (getExpertCount(layer) !== expertCount)
            throw new Error('The routers disagree on the expert count; a model pruned per layer cannot be packed.');
        const names = ROLES.map(r => `blk.${layer}.ffn_${r}_exps.weight`);
        const missing = names.filter(n => !tensors.has(n));
        if (missing.length)
            throw new Error(`Layer ${layer}: missing ${missing.join(', ')}`);
        const ts = names.map(n => tensors.get(n)!);
        if (ts.some(t => t.shape.length !== 3 || t.shape[2] !== expertCount))
            throw new Error(`Layer ${layer}: an expert tensor is not [*, *, ${expertCount}].`);
        const sizes = ts.map(t => t.bytes! / expertCount);
        if (sizes[0] !== sizes[1] || ts[0].typeName !== ts[1].typeName)
            throw new Error(`Layer ${layer}: gate and up differ in type.`);
        const isNvfp4 = ts[0].typeName === 'NVFP4' || ts[2].typeName === 'NVFP4';
        if (ts.some((t, i) => t.typeName === 'NVFP4' && !tensors.has(`blk.${layer}.ffn_${ROLES[i]}_exps.scale`)))
            throw new Error(`Layer ${layer}: NVFP4 experts without their .scale tensors.`);
        const blob = sizes[0] + sizes[1] + sizes[2] + (isNvfp4 ? NVFP4_TAIL : 0);
        const files = ts.map(t => (t.file === first ? '' : path.basename(t.file.path)));
        const column = new Set(files).size === 1 ? files[0] : files.join(',');
        const line = `${layer} ${ts[0].typeId} ${ts[2].typeId} ${offset} ${blob}`;
        // (an NVFP4 layer has no GGUF offsets: only experts.bin holds its scales)
        lines.push(isNvfp4 ? line : `${line} ${ts.map(t => t.offset).join(' ')}${column && ` ${column}`}`);
        layers.push({ layer, tensors: ts, offset, blob, isNvfp4 });
        offset += blob * expertCount;
    }
    const firstName = path.basename(first.path);
    const split = layers.filter(l => new Set(l.tensors.map(t => t.file)).size > 1).map(l => l.layer);
    const head = split.length
        ? '# strata native experts v4: layer gu_type d_type offset blob_bytes gate_off up_off down_off '
            + `[shard | gate,up,down] (n_expert ${expertCount}, total ${offset}; absolute offsets in ${firstName}, `
            + 'or in the named shard beside it - per role where the column is gate,up,down)'
        : '# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] '
            + `(n_expert ${expertCount}, total ${offset}; absolute offsets in ${firstName}, or in the named shard `
            + 'beside it)';
    return { layers, table: [head, ...lines, ''].join('\n'), expertCount };
}

/** Writes dense.bin, index.txt and conversions.json, and publishes them together after removing
 *  native_experts.txt, so that a stop part-way never leaves a finished-looking pack with a new dense.bin under an
 *  old index or the reverse. Throws before writing anything if a tensor the engine reads from the pack is stored
 *  in a form this file cannot convert. */
async function writeDense(model: GgufModel, out: string, log: (line: string) => void) {
    const file = (name: string) => path.join(out, name);
    const todo = getPackTensors(model);
    const deep = todo.find(t => t.shape.length > 2);
    if (deep)
        throw new Error(`Tensor ${deep.name} has ${deep.shape.length} dimensions; the index holds two.`);
    checkTensorTypes(model);
    // The rounding conversions are the ones iq_pack.py made only with --compat-bf16
    const isRounding = (r: Record<string, JsonLike>) => String(r.method).includes('(--compat-bf16)');
    const rows: string[][] = [], records: Record<string, JsonLike>[] = [], rounded: JsonLike[] = [];
    let served = 0, at = 0;
    const addDone = trackProgress(log, todo.filter(t => !isReadFromGguf(t)).reduce((sum, t) => sum + t.bytes!, 0));
    const dense = await open(file('dense.bin.tmp'), 'w');
    try {
        for (const t of todo) {
            const [ne0, ne1 = 0] = t.shape;
            if (isReadFromGguf(t)) {
                served++;
                rows.push([t.name, '0', '0', '0', '0', '0', '0', `${ne0}`, `${ne1}`, '8', '0', '32', ...ZEROS]);
                continue;
            }
            const form = getForm(t.name);
            let kind: string, size: number, dstBytes: number;
            if (form === undefined || form === t.typeName) {
                kind = KIND[t.typeName];
                size = dstBytes = t.bytes!;
                await copyRange(t.file.path, t.offset, size, dense);
            } else {
                const raw = await readFileRange(t.file.path, t.offset, t.bytes!);
                const converted = convertTensor(t.name, t.typeName, form, raw);
                ({ kind, dstBytes } = converted);
                size = converted.data.length;
                records.push({ name: t.name, shard: path.basename(t.file.path), src_type: t.typeName, dst_type: form,
                    ...converted.record, source_sha256: createHash('sha256').update(raw).digest('hex') });
                if (isRounding(converted.record))
                    rounded.push({ name: t.name, source_type: t.typeName, bytes: size });
                await writeAll(dense, converted.data);
            }
            rows.push([t.name, '0', kind, `${at}`, `${size}`, '0', `${dstBytes}`, `${ne0}`, `${ne1}`, '0', '0', '1',
                ...ZEROS]);
            const pad = -size & (ALIGN - 1);
            await writeAll(dense, Buffer.alloc(pad));
            at += size + pad;
            addDone(t.bytes!);
        }
    } catch (e) {
        await dense.close();
        await rm(file('dense.bin.tmp'), { force: true });
        throw e;
    }
    await dense.close();
    // Column 5 is each tensor's place in the engine's arena of converted tensors
    let pool = 0;
    for (const r of rows) {
        r[5] = `${pool}`;
        pool += Math.ceil(Number(r[6]) / ALIGN) * ALIGN;
    }
    const firstName = path.basename(model.files[0].path);
    await writeFile(file('index.txt.tmp'), [
        `# strata pack index v3 -- generated by ${TOOL} (native experts) from ${firstName}`,
        `# align ${ALIGN} pool ${pool} tensors ${rows.length}`, ...rows.map(r => r.join(' ')), ''].join('\n'));
    const needsFlag = records.some(r => isRounding(r) || !FLOAT_TYPES.has(String(r.src_type)));
    const sources = model.files.map(f => ({ name: path.basename(f.path), size: f.size }));
    await writeFile(file('conversions.json.tmp'), formatPythonJson({
        schema: 1, tool: TOOL, compat_bf16: needsFlag, source_shards: sources, tensors: records,
    }, { indent: 1, floatKeys: ['max_abs_err'] }) + '\n');
    await rm(file('native_experts.txt'), { force: true });
    for (const name of ['dense.bin', 'index.txt', 'conversions.json'])
        await rename(file(`${name}.tmp`), file(name));
    log(`index.txt: ${rows.length} tensors, ${served} read from the GGUF, arena ${(pool / 2 ** 30).toFixed(2)} GiB`);
    if (records.length) {
        const exact = records.filter(r => r.exact).length;
        const maxError = Math.max(...records.map(r => Number(r.max_abs_err)));
        log(`conversions.json: ${records.length} tensors converted to the engine's form (${exact} exact, `
            + `${records.length - exact} rounded; max |err| ${maxError.toPrecision(3)})`);
    }
    if (needsFlag)
        await writeFile(file('compat-bf16.json'), formatPythonJson({
            source: path.resolve(model.files[0].path), rounding: 'nearest-even', tensors: rounded,
        }, { indent: 2 }) + '\n');
}

/** The last seven columns of an index row, which this pack does not use. */
const ZEROS = Array<string>(7).fill('0');

/** A tensor converted to the form the engine reads it in. */
interface ConvertedTensor {
    /** Its index kind (KIND, or 3). */
    kind: string;
    /** Its bytes in dense.bin. */
    data: Buffer;
    /** Its size once the engine has loaded it. */
    dstBytes: number;
    /** How it was converted, for conversions.json. */
    record: Record<string, JsonLike>;
}

/** Converts the tensor `name`, stored as `type` in `raw`, to the float type `form`. Exact where the values allow
 *  it; else rounds to nearest-even and says so in the record. Throws for a value that is not finite or does not
 *  fit the form. */
function convertTensor(name: string, type: string, form: string, raw: Buffer): ConvertedTensor {
    const values = decodeValues(raw, type), lower = type.toLowerCase();
    if (values.some(v => !Number.isFinite(v)))
        throw new Error(`${name}: cannot convert values that are not finite to ${form}.`);
    if (form === 'BF16') {
        const bits = new Uint32Array(values.buffer, values.byteOffset, values.length);
        if (type === 'F32' && bits.every(b => (b & 0xFFFF) === 0)) {
            // (which roundToBf16 keeps as they are)
            const data = toBuffer(roundToBf16(values));
            return { kind: '4', data, dstBytes: data.length, record: {
                method: "f32->bf16: the values are BF16's (low 16 bits zero)", exact: true, max_abs_err: 0 } };
        }
        const halves = roundToBf16(values);
        const data = toBuffer(halves);
        const method = `${FLOAT_TYPES.has(type) ? lower : 'dequantize'}->bf16 round-to-nearest-even (--compat-bf16)`;
        return { kind: '4', data, dstBytes: data.length,
            record: { method, ...compareValues(widenBf16(halves), values) } };
    }
    if (form === 'F16') {
        const halves = new Float16Array(values);
        if (halves.some(v => !Number.isFinite(v)))
            throw new Error(`${name}: a value is beyond the range of F16, which the engine reads it as.`);
        // The loader narrows F32 to F16 itself (index kind 3, 4 bytes a value in, 2 out)
        if (type === 'F32')
            return { kind: '3', data: raw, dstBytes: raw.length / 2, record: { ...compareValues(halves, values),
                method: 'f32->f16 by the loader (index kind 3, round-to-nearest-even)' } };
        const data = toBuffer(halves);
        return { kind: '5', data, dstBytes: data.length, record: { ...compareValues(halves, values),
            method: `${lower}->f16 round-to-nearest-even (--compat-bf16)` } };
    }
    const data = toBuffer(values);
    return { kind: '2', data, dstBytes: data.length, record: {
        method: `${lower}->f32 widening`, exact: true, max_abs_err: 0 } };
}

/** Gets whether converted values equal the original ones, and the largest difference. */
function compareValues(got: ArrayLike<number>, values: Float32Array) {
    let exact = true, maxError = 0;
    for (let i = 0; i < values.length; i++) {
        const error = Math.abs(got[i] - values[i]);
        exact &&= error === 0;
        maxError = Math.max(maxError, error);
    }
    return { exact, max_abs_err: maxError };
}

/** Writes experts.bin: per layer, each expert's gate, up and down rows as the GGUF stores them, then the NVFP4
 *  scales {s_gate, s_up, s_down, 0} (1.0 for a projection in another format). Written under a temporary name. Also
 *  writes a drafter's experts (drafter-pack.ts). */
export async function writeExpertsBin(model: GgufModel, layers: ExpertLayer[], expertCount: number, target: string,
    log: (line: string) => void) {
    const temp = `${target}.tmp`;
    const out = await open(temp, 'w');
    try {
        for (const { layer, tensors, blob, isNvfp4 } of layers) {
            const scales = isNvfp4 ? await readNvfp4Scales(layer, tensors, expertCount) : undefined;
            const sizes = tensors.map(t => t.bytes! / expertCount);
            // A batch of experts at a time: a layer of experts can be a GB
            const batch = Math.max(1, Math.floor((64 << 20) / blob));
            for (let e = 0; e < expertCount; e += batch) {
                const n = Math.min(batch, expertCount - e);
                const parts = await Promise.all(tensors.map((t, i) =>
                    readFileRange(t.file.path, t.offset + e * sizes[i], n * sizes[i])));
                const chunk = Buffer.alloc(n * blob);
                for (let k = 0; k < n; k++) {
                    let at = k * blob;
                    parts.forEach((part, i) => {
                        at += part.copy(chunk, at, k * sizes[i], (k + 1) * sizes[i]);
                    });
                    scales?.copy(chunk, at, (e + k) * NVFP4_TAIL, (e + k + 1) * NVFP4_TAIL);
                }
                await writeAll(out, chunk);
            }
            if (layer % 8 === 0)
                log(`  layer ${layer}  ${tensors[0].typeName}/${tensors[2].typeName} blob ${blob}`);
        }
    } finally {
        await out.close();
    }
    await rename(temp, target);
    log(`experts.bin: ${layers.length} layers`);

    /** Reads the NVFP4 scales of a layer's experts as experts.bin's tails. Throws for a scale that is not a
     *  positive number. */
    async function readNvfp4Scales(layer: number, tensors: ModelTensor[], count: number) {
        const scales = new Float32Array(count * 4);
        for (const [i, t] of tensors.entries()) {
            const values = t.typeName === 'NVFP4' ? await readScales(`blk.${layer}.ffn_${ROLES[i]}_exps.scale`)
                : new Float32Array(count).fill(1);
            values.forEach((v, e) => {
                scales[e * 4 + i] = v;
            });
        }
        if (scales.some((v, i) => i % 4 < 3 && !(Number.isFinite(v) && v > 0)))
            throw new Error(`Layer ${layer}: an NVFP4 scale is not a positive number.`);
        return toBuffer(scales);

        async function readScales(name: string) {
            const t = model.tensors.get(name);
            if (!t || t.bytes !== count * 4)
                throw new Error(`${name} is not ${count} F32 scales.`);
            return new Float32Array((await readFileRange(t.file.path, t.offset, t.bytes)).buffer);
        }
    }
}

/** Gets the text of hadamard.txt for a model whose routed experts are stored in a block-Hadamard-rotated basis
 *  (agentionai's APR files: `prism.hadamard.*` metadata), so that the engine rotates their input; undefined for
 *  a model without the metadata. Throws for anything the engine cannot apply: folded weights run on unrotated
 *  activations compute plausible garbage. `embedWidth` and `ffWidth` are the inputs of gate/up and of down. */
function makeHadamardSpec(meta: Record<string, GgufValue>, layers: ExpertLayer[], embedWidth: number,
    ffWidth: number): string | undefined {
    if (!('prism.hadamard.version' in meta))
        return undefined;
    const get = (key: string) => meta[`prism.hadamard.${key}`];
    const fail = (why: string) => new Error(`prism.hadamard: ${why}`);
    if (Number(get('version')) !== 1)
        throw fail(`unsupported prism.hadamard.version ${get('version')}`);
    const block = Number(get('block_size') ?? 0);
    if (block <= 1 || (block & (block - 1)))
        throw fail(`invalid prism.hadamard.block_size ${block}`);
    for (const [key, want] of [['transform', 'normalized-sylvester-walsh-hadamard'], ['axis', 'input-last-dimension']])
        if (get(key) !== want)
            throw fail(`unsupported prism.hadamard.${key} ${JSON.stringify(get(key))}`);
    const mode = get('sign_mode');
    if (mode !== 'identity' && mode !== 'explicit')
        throw fail(`unsupported prism.hadamard.sign_mode ${JSON.stringify(mode)}`);
    const inverse = get('inverse_weight_names');
    if (Array.isArray(inverse) && inverse.length)
        throw fail('prism.hadamard.inverse_weight_names (a rotated token embedding) is not supported by this '
            + `engine: ${inverse.slice(0, 4).join(', ')}`);
    const names = get('weight_names');
    if (!Array.isArray(names) || !names.length)
        throw fail('prism.hadamard.weight_names is empty');
    // Bits 1, 2 and 4: whether the layer's gate, up and down are folded
    const roles = layers.map(() => 0);
    for (const name of names) {
        const m = /^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$/.exec(String(name));
        if (!m || Number(m[1]) >= layers.length)
            throw fail(`prism.hadamard folds ${name}; this engine applies the activation rotation to the routed `
                + 'experts (blk.N.ffn_{gate,up,down}_exps) only');
        const bit = 1 << ROLES.indexOf(m[2] as typeof ROLES[number]);
        if (roles[Number(m[1])] & bit)
            throw fail(`duplicate prism.hadamard weight ${name}`);
        roles[Number(m[1])] |= bit;
    }
    for (const [l, r] of roles.entries()) {
        if (Boolean(r & 1) !== Boolean(r & 2))
            throw fail(`layer ${l}: prism.hadamard folds only one of gate/up (they share one input)`);
        const [gate, , down] = layers[l].tensors;
        // (42 is Q2_0, whose rows the engine cannot rotate)
        if ((r & 3 && gate.typeId === 42) || (r & 4 && down.typeId === 42))
            throw fail(`layer ${l}: a Hadamard-folded Q2_0 expert (the engine's Q2_0 rows cannot rotate)`);
    }
    const lines = [`# strata hadamard v1: prism.hadamard (normalized-sylvester-walsh-hadamard, input-last-dimension, `
        + `sign_mode ${mode}), written by ${TOOL}`, `block ${block}`];
    const widths = new Set([...roles.some(r => r & 3) ? [embedWidth] : [],
        ...roles.some(r => r & 4) ? [ffWidth] : []]);
    if ([...widths].some(w => w % block))
        throw fail(`prism.hadamard block ${block} does not divide the expert widths ${[...widths].join(', ')}`);
    if (mode === 'explicit') {
        const signWidths = (get('sign_widths') as GgufValue[] | undefined ?? []).map(Number);
        const signs = (get('sign_values') as GgufValue[] | undefined ?? []).map(Number);
        if (!signWidths.length || signWidths.reduce((a, b) => a + b, 0) !== signs.length
            || signWidths.some(w => w <= 0 || w % block) || new Set(signWidths).size !== signWidths.length)
            throw fail('prism.hadamard sign_widths / sign_values are inconsistent');
        if (signs.some(v => v !== 1 && v !== -1))
            throw fail('prism.hadamard sign values must be +1/-1');
        const table = new Map<number, number[]>();
        let at = 0;
        for (const w of signWidths)
            table.set(w, signs.slice(at, (at += w)));
        const missing = [...widths].filter(w => !table.has(w));
        if (missing.length)
            throw fail(`prism.hadamard has no sign vector for width(s) ${missing.join(', ')}`);
        for (const w of [...table.keys()].sort((a, b) => a - b))
            lines.push(`signs ${w} ${table.get(w)!.join(' ')}`);
    }
    for (const [l, r] of roles.entries()) {
        if (r)
            lines.push(`layer ${l} ${r & 1} ${(r >> 1) & 1} ${(r >> 2) & 1}`);
    }
    return lines.join('\n') + '\n';
}

/** Gets native_experts.txt (v3 or v4) marked v5: Hadamard-folded experts, with hadamard.txt beside it, which an
 *  engine that cannot rotate them refuses. */
function markHadamardFolded(table: string): string {
    const end = table.indexOf('\n');
    const m = /^# strata native experts v(3|4):/.exec(table);
    if (!m)
        throw new Error('prism.hadamard: only a native_experts.txt v3 or v4 can be marked v5.');
    return `# strata native experts v5:${table.slice(m[0].length, end)} - v5: Hadamard-folded experts, see `
        + `hadamard.txt${table.slice(end)}`;
}

/** Gets whether the tensor is a layer's routed experts. */
function isExpert(name: string) {
    return name.startsWith('blk.') && name.endsWith('_exps.weight');
}

/** Gets the float form the engine reads a tensor in from the pack (FORM), if it reads it from the pack. */
function getForm(name: string): string | undefined {
    return FORM[name.replace(/^blk\.\d+\./, '')];
}

/** Gets whether the engine reads a non-expert tensor from the GGUF itself: a quantized tensor that it does not
 *  read as a float, or a PLE key in a format the engine reads natively. */
function isReadFromGguf(t: GgufTensor) {
    return !FLOAT_TYPES.has(t.typeName) && (getForm(t.name) === undefined
        || (t.name === 'blk.1.ple_key.weight' && NATIVE_PLE_KEY.has(t.typeName)));
}

/** Gets a function that counts the bytes of the model's tensors done, of `total`, and logs how far making the pack
 *  is, at most once a second and when all are done. */
function trackProgress(log: (line: string) => void, total: number): (bytes: number) => void {
    let done = 0, loggedAt = 0;
    return bytes => {
        done += bytes;
        if (Date.now() - loggedAt < 1000 && done < total)
            return;
        loggedAt = Date.now();
        log(`${PREPARING_MODEL}: ${(done / 1e9).toFixed(1)} of ${(total / 1e9).toFixed(1)} GB`);
    };
}

/** Copies `length` bytes of `file` from `offset` to the end of `out`, a piece at a time. */
async function copyRange(file: string, offset: number, length: number, out: FileHandle) {
    const piece = 16 << 20;
    for (let done = 0; done < length; done += piece)
        await writeAll(out, await readFileRange(file, offset + done, Math.min(piece, length - done)));
}

/** Writes all of `data` to `out` at its current position. */
async function writeAll(out: FileHandle, data: Uint8Array) {
    for (let done = 0; done < data.length;)
        done += (await out.write(data, done)).bytesWritten;
}

/** Gets a typed array's bytes as a Buffer, without copying. */
function toBuffer(array: ArrayBufferView) {
    return Buffer.from(array.buffer, array.byteOffset, array.byteLength);
}

/** Writes `text` to `file` under a temporary name, then renames it, so that the file is whole or absent. */
async function publish(file: string, text: string) {
    await writeFile(`${file}.tmp`, text);
    await rename(`${file}.tmp`, file);
}

/** Gets whether `file` exists and is a file. */
async function isFile(file: string) {
    return stat(file).then(s => s.isFile(), () => false);
}

/**
 *  Makes the pack the DeepSeek engine (strata-ds41) reads beside a DeepSeek-V4.1 GGUF (architecture `deepseek41`),
 *  without copying any weights. A port of the deleted terminal/tools/dsv41/pack_gguf.py (from Project Maya, MIT;
 *  see third_party/project-maya) for the ways setup ran it: ISTA-DASLab's sets with their shared Engram table file
 *  and Unsloth's DSpark drafter, the older ISTA-DAS layout with Unsloth's metadata file, Unsloth's own sets, and the
 *  picture reader (mmproj). The pack holds:
 *
 *  - ds4.txt: the model's geometry under config.json's names (the GGUF's deepseek41.* keys translated).
 *  - tensors.txt: `file <i> <name>` lines, then `t <name> <dtype> <file> <offset> <bytes> <dims...>`, every tensor
 *    under the checkpoint's names with its dims outermost first.
 *  - engram.bin: the Engram's hash tables, from the GGUF's metadata.
 *  - tokenizer/: see tokenizer-export.ts.
 *
 *  pack_gguf.py's developer options are left out: --tq-experts, --tq-layers, --dense-override, --override-experts
 *  (-roles, -layers), --skip-tensors, --vision and --drafter (and the ../vision and ../dspark/dspark.json folders
 *  it took by default), --config-json, and the ../Engram folder it searched for a quant without the Engram tables.
 */
import { mkdir, readdir, realpath, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';

import {
    BLOCK_GEOMETRY, getShardPaths, readFileRange, readGguf, type GgufFile, type GgufTensor, type GgufValue,
} from './gguf.ts';
import { formatPythonFloat } from './python-format.ts';
import { writeTokenizer } from './tokenizer-export.ts';

/** The GGUF files a DeepSeek pack is made from. */
export interface DeepSeekFiles {
    /** The model's files, all in one folder. */
    shards: string[];
    /** The Engram tables' file, for a set whose own files leave them out: ISTA-DASLab's sets share one, which is
     *  the last file of their split but is not named as one, and Unsloth's low-bit sets end in it. */
    engram?: string;
    /** A GGUF whose metadata holds the Engram's hash parameters, for an older ISTA-DAS layout that leaves them out
     *  (Unsloth's first UD-Q8_K_XL file, of which only the header is read). */
    engramMeta?: string;
    /** Unsloth's DSpark drafter (architecture dflash), which the engine drafts tokens with. */
    dspark?: string;
    /** The picture reader's weights (clip, projector deepseek41v). */
    mmproj?: string;
}

/** Finds the files of the DeepSeek model in `fileOrFolder` (one of its GGUF files, or the folder of the one model
 *  in it) and its companion files beside them, in the folder above or in a `*-shared` folder there (where setup
 *  put the files the sets share). Throws naming what is missing. */
export async function findDeepSeekFiles(fileOrFolder: string): Promise<DeepSeekFiles> {
    const names = getShardPaths(await findModelFile(fileOrFolder));
    const folder = path.dirname(names[0]), last = names.at(-1)!;
    const there = await Promise.all(names.map(isFile));
    const missing = names.filter((_, i) => !there[i]);
    if (missing.length > 1 || (missing.length && missing[0] !== last))
        throw new Error(`Some of the model's files are missing (is the download finished?): ${missing.join(', ')}`);
    const folders = await getCompanionFolders(folder);
    let shards = names, engram: string | undefined;
    if (missing.length) {
        shards = names.slice(0, -1);
        engram = await findCompanion(folders, n => /engram/i.test(n), g => isEngramTable(g, names.length));
        if (!engram)
            throw new Error(`The model's last file, the Engram table that ISTA-DASLab's sets share `
                + `(${ISTA_ENGRAM}), is not in ${folder} or the folder above it.`);
    } else if (names.length > 1 && isEngramTable(await readGguf(last), names.length)) {
        shards = names.slice(0, -1);
        engram = last;
    }
    const files: DeepSeekFiles = { shards, engram };
    const headers = await Promise.all(shards.map(readGguf));
    const hasHashParameters = headers.some(g => g.tensors.some(t => t.name === 'engram_token_map.weight')
        || Object.keys(g.metadata).some(k => k.endsWith('.engram.token_map')));
    if (!hasHashParameters) {
        files.engramMeta = await findCompanion(folders, n => n === ENGRAM_META);
        if (!files.engramMeta)
            throw new Error("The model's files leave out the Engram's hash parameters (an older layout of the "
                + `ISTA-DAS sets). They are read from Unsloth's ${ENGRAM_META}, which is not in ${folder} or the `
                + 'folder above it.');
    }
    files.dspark = await findCompanion(folders, n => /^dspark-.*\.gguf$/i.test(n),
        g => g.metadata['general.architecture'] === 'dflash');
    files.mmproj = await findCompanion(folders, n => /^mmproj.*\.gguf$/i.test(n),
        g => g.metadata['clip.projector_type'] === 'deepseek41v');
    return files;
}

/** Makes the pack of the DeepSeek model in `files` in the folder `out`. `log` gets a line for each step. */
export async function buildDeepSeekPack(files: DeepSeekFiles, out: string, log: (line: string) => void):
    Promise<void> {
    const modelFolder = path.dirname(files.shards[0]);
    if (files.shards.some(f => path.dirname(f) !== modelFolder))
        throw new Error("The model's files must be in one folder.");
    const model = await realpath(modelFolder);
    const sources = (await Promise.all(files.shards.map(readGguf)))
        .map(file => ({ file, tensors: [...file.tensors] }));
    const main = sources.find(s => s.file.metadata['general.architecture'] === 'deepseek41');
    if (!main)
        throw new Error(`${model}: not a DeepSeek-V4.1 GGUF (architecture `
            + `${sources[0].file.metadata['general.architecture']})`);
    const kv = new Metadata(main.file);
    const arch = String(kv.values['general.architecture']);
    const split = Number(kv.values['split.count'] ?? 1);
    const here = files.shards.length + (await isEngramLastShard(files, split) ? 1 : 0);
    if (split !== here)
        throw new Error(`${model}: ${here} of the model's ${split} files are here.`);
    if (files.engramMeta)
        kv.addEngramKeys(await readGguf(files.engramMeta));
    convertPleKeys(kv);
    for (const s of sources)
        splitPle(s, kv);
    const have = new Set(sources.flatMap(s => s.tensors.map(t => t.name)));
    await readIntTensors(sources, kv);
    // The Engram tables from their own file fill in the ones the model's files leave out
    const engramSources: Source[] = [];
    if (files.engram) {
        const file = await readGguf(await realpath(files.engram));
        const short = file.tensors.find(t => t.bytes !== undefined && t.offset + t.bytes > file.size);
        if (short)
            throw new Error(`${files.engram}: not whole (${short.name} ends after the end of the file).`);
        kv.addEngramKeys(file);
        convertPleKeys(kv);
        const source = { file, tensors: [...file.tensors] };
        splitPle(source, kv);
        source.tensors = source.tensors.filter(t => /^blk\.\d+\.engram_/.test(t.name) && !have.has(t.name)
            && (t.name.endsWith('engram_embd.weight') || !hasPart(Number(t.name.split('.')[1]),
                t.name.endsWith('engram_kv.weight') ? 'engram_kv' : 'engram_gate', have)));
        if (source.tensors.length)
            engramSources.push(source);
    }
    for (const il of getNumbers(kv.get('engram.layers') ?? [])) {
        for (const part of ENGRAM_PARTS) {
            const name = `blk.${il}.${part}.weight`;
            if (!hasPart(il, part, have) && !engramSources.some(s => s.tensors.some(t => t.name === name)))
                throw new Error(`${name}: missing, neither in the model's files nor in an Engram table file.`);
        }
    }
    const relative = (file: string) => getRelativePath(model, file);
    const fileNames = [...files.shards.map(f => path.basename(f)),
        ...await Promise.all(engramSources.map(s => relative(s.file.path)))];
    const groups = Number(kv.get('attention.output_group_count'));
    const tensors: PackTensor[] = [], unknown: string[] = [], skipped: string[] = [];
    for (const [fi, s] of [...sources, ...engramSources].entries()) {
        for (const t of s.tensors) {
            if (INTEGER_TYPES.has(t.typeName)) {
                skipped.push(`${t.name} (${t.typeName})`);
                continue;
            }
            const bytes = getTensorBytes(s.file, t);
            const m = /^blk\.(\d+)\.(.+)$/.exec(t.name);
            const ck = m && m[2] in LAYER ? `layers.${m[1]}.${LAYER[m[2]]}` : GLOBAL[t.name];
            if (ck === undefined)
                unknown.push(t.name);
            else
                addTensor(tensors, ck, t, fi, bytes, groups, s.file);
        }
    }
    if (unknown.length)
        throw new Error(`Tensors the pack does not map (${unknown.length}): ${unknown.slice(0, 12).join(', ')}`);
    if (skipped.length)
        log(`not weights, left out (${skipped.length}): ${skipped.slice(0, 8).join(', ')}`);
    if (engramSources.length)
        log(`Engram tables from ${files.engram}`);
    if (files.dspark) {
        fileNames.push(await relative(files.dspark));
        // (setup stated the drafter's constants for exactly the sets with a separate Engram file)
        await addDrafter(files.dspark, fileNames.length - 1, kv, tensors, groups, files.engram !== undefined, log);
    }
    let vision: [string, string][] = [];
    if (files.mmproj) {
        fileNames.push(await relative(files.mmproj));
        vision = await addVisionTower(files.mmproj, fileNames.length - 1, kv, tensors, log);
    }
    const vocab = tensors.find(t => t.name === 'embed.weight')?.shape[0];
    if (vocab === undefined)
        throw new Error('The model has no token embedding (token_embd.weight).');

    await mkdir(out, { recursive: true });
    const geometry = getGeometry(kv, vocab).filter(([, v]) => v !== undefined).map(([k, v]) => `${k} ${v}`);
    await writeFile(path.join(out, 'ds4.txt'), [...geometry, ...vision.map(([k, v]) => `${k} ${v}`), 'format gguf',
        `model_dir ${model}`, ''].join('\n'));
    await writeFile(path.join(out, 'tensors.txt'), [...fileNames.map((n, i) => `file ${i} ${n}`),
        ...tensors.map(t => `t ${t.name} ${t.type} ${t.file} ${t.offset} ${t.bytes} ${t.shape.join(' ')}`), '']
        .join('\n'));
    const engram = await writeEngram(path.join(out, 'engram.bin'), kv, vocab);
    await writeTokenizer(kv.values, path.join(out, 'tokenizer'));
    const byType = new Map<string, number>();
    for (const t of tensors)
        byType.set(t.type, (byType.get(t.type) ?? 0) + t.bytes);
    log(`${path.basename(model)}: ${tensors.length} tensors in ${fileNames.length} files (`
        + [...byType].sort().map(([k, v]) => `${k} ${(v / 1e9).toFixed(1)} GB`).join(', ')
        + `), Engram ${engram.layers} layers x ${engram.columns} hash columns -> ${out}`);
}

/** One GGUF file the pack reads tensors from, with the tensors it takes from it. */
interface Source {
    file: GgufFile;
    tensors: GgufTensor[];
}

/** One line of tensors.txt. */
interface PackTensor {
    /** The checkpoint's name. */
    name: string;
    type: string;
    /** The index of its file in tensors.txt's file list. */
    file: number;
    /** Where it starts in its file. */
    offset: number;
    bytes: number;
    /** Its dims, outermost first. */
    shape: number[];
}

/** The model's metadata, gathered from several of its GGUF files. */
class Metadata {
    /** The values by key. */
    readonly values: Record<string, GgufValue>;
    /** The keys whose values Python read as floats, which ds4.txt prints as `16.0`. */
    private readonly floats: Set<string>;
    private readonly arch: string;

    constructor(file: GgufFile) {
        this.values = { ...file.metadata };
        this.floats = new Set(file.floatKeys);
        this.arch = String(file.metadata['general.architecture']);
    }

    /** Gets the value of the architecture's key `key` (`deepseek41.<key>`). */
    get(key: string): GgufValue | undefined {
        return this.values[`${this.arch}.${key}`];
    }

    /** Gets the value of the architecture's key `key` or of its alias (ALIASES), formatted for ds4.txt. */
    format(key: string): string | undefined {
        for (const k of [key, ...ALIASES[key] ?? []].map(k => `${this.arch}.${k}`)) {
            if (this.values[k] !== undefined)
                return formatValue(this.values[k], this.floats.has(k));
        }
        return undefined;
    }

    /** Sets the architecture's key `key` (`deepseek41.<key>`). */
    set(key: string, value: GgufValue) {
        this.values[`${this.arch}.${key}`] = value;
    }

    /** Sets the full key `key` unless it has a value. */
    setDefault(key: string, value: GgufValue, isFloat = false) {
        if (key in this.values)
            return;
        this.values[key] = value;
        if (isFloat)
            this.floats.add(key);
    }

    /** Adds the Engram's keys of another file of the model, except those that have a value. */
    addEngramKeys(file: GgufFile) {
        for (const [k, v] of Object.entries(file.metadata)) {
            if (k.includes('.engram.') || k.includes('.ple.') || k.endsWith('.embedding_length_per_layer_input'))
                this.setDefault(k, v, file.floatKeys.has(k));
        }
    }
}

/** The tensor types the engine reads, by ggml's names. */
const PACK_TYPES = new Set(['F32', 'F16', 'Q8_0', 'BF16', 'MXFP4', 'MXFP8', 'Q2_K', 'Q3_K', 'Q4_K', 'Q5_K', 'Q6_K',
    'IQ2_XXS', 'IQ2_XS', 'IQ3_XXS', 'IQ4_NL', 'IQ3_S', 'IQ2_S', 'IQ4_XS', 'IQ1_S', 'IQ1_M', 'TQK6', 'TQK7', 'TQK5X',
    'TQK4X', 'TQK5T', 'TQK4T']);
/** The types of metadata carried as tensors, such as the ISTA-DAS sets' engram_token_map, which are not weights. */
const INTEGER_TYPES = new Set(['I8', 'I16', 'I32', 'I64', 'F64']);
/** The Engram tables' file of ISTA-DASLab's sets. */
const ISTA_ENGRAM = 'DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf';
/** Unsloth's file whose metadata holds the Engram's hash parameters that the older ISTA-DAS layout leaves out. */
const ENGRAM_META = 'DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf';
/** The DSpark drafter's noise token, which the ISTA-DAS sets do not state (a pack with 0 drafts deep less often). */
const DSPARK_NOISE_TOKEN = 128799;
/** The rank of the DSpark drafter's markov head, which the ISTA-DAS sets do not state. */
const DSPARK_MARKOV_RANK = 256;
/** The parts of an Engram layer, by their names in Unsloth's files. */
const ENGRAM_PARTS = ['engram_embd', 'engram_kv', 'engram_gate'];

/** Each layer tensor's checkpoint name (under `layers.N.`) by its GGUF name (without `blk.N.`). */
const LAYER: Readonly<Record<string, string>> = {
    'attn_norm.weight': 'attn_norm.weight',
    'attn_sinks.weight': 'attn.attn_sink',
    'attn_q_a.weight': 'attn.wq_a.weight',
    'attn_q_a_norm.weight': 'attn.q_norm.weight',
    'attn_q_b.weight': 'attn.wq_b.weight',
    'attn_kv.weight': 'attn.wkv.weight',
    'attn_kv_a_norm.weight': 'attn.kv_norm.weight',
    'attn_output_a.weight': 'attn.wo_a.slice', // one entry a group (the engine's slices)
    'attn_output_b.weight': 'attn.wo_b.weight',
    'attn_compressor_kv.weight': 'attn.compressor.wkv.weight',
    'attn_compressor_gate.weight': 'attn.compressor.wgate.weight',
    'attn_compressor_norm.weight': 'attn.compressor.norm.weight',
    'indexer.attn_q_b.weight': 'attn.indexer.wq_b.weight',
    'indexer.attn_k.weight': 'attn.indexer.wk.weight',
    'indexer.k_norm.weight': 'attn.indexer.k_norm.weight',
    'indexer.proj.weight': 'attn.indexer.weights_proj.weight',
    'hc_attn_fn.weight': 'hc_attn_fn',
    'hc_attn_base.weight': 'hc_attn_base',
    'hc_attn_scale.weight': 'hc_attn_scale',
    'hc_ffn_fn.weight': 'hc_ffn_fn',
    'hc_ffn_base.weight': 'hc_ffn_base',
    'hc_ffn_scale.weight': 'hc_ffn_scale',
    'ffn_norm.weight': 'ffn_norm.weight',
    'ffn_gate_inp.weight': 'ffn.gate.weight',
    'exp_probs_b.bias': 'ffn.gate.bias',
    'exp_probs_b_vl.bias': 'ffn.gate.bias_vl',
    'ffn_gate_shexp.weight': 'ffn.shared_experts.w1.weight',
    'ffn_up_shexp.weight': 'ffn.shared_experts.w3.weight',
    'ffn_down_shexp.weight': 'ffn.shared_experts.w2.weight',
    'ffn_gate_exps.weight': 'ffn.experts.w1', // [n_exp][ff][dim]: one entry an expert
    'ffn_up_exps.weight': 'ffn.experts.w3',
    'ffn_down_exps.weight': 'ffn.experts.w2', // [n_exp][dim][ff]
    'engram_embd.weight': 'engram.embed.weight',
    'engram_kv.weight': 'engram.wkv.weight',
    'engram_gate.weight': 'engram.gate.weight', // q_weight * k_weight, folded by the converter
    // The ISTA-DAS sets keep q and k apart (the engine multiplies them at load) and the projection as engram_wkv
    'engram_wkv.weight': 'engram.wkv.weight',
    'engram_q.weight': 'engram.q_weight',
    'engram_k.weight': 'engram.k_weight',
};
/** The checkpoint names of the tensors outside the layers. */
const GLOBAL: Readonly<Record<string, string>> = {
    'token_embd.weight': 'embed.weight', 'output_norm.weight': 'norm.weight', 'output.weight': 'head.weight',
};
/** Other keys of the same quantities (llama.cpp's and Unsloth's spelling → the ISTA-DAS sets', which use the
 *  engine's own names). */
const ALIASES: Readonly<Record<string, readonly string[]>> = {
    'attention.kv_source_layers': ['kv_source_layer_ids'],
    'attention.indexer.source_layers': ['index_source_layer_ids'],
    'attention.indexer.candidate_source_layer': ['attention.candidate_source_layer_id'],
    'attention.indexer.candidate_top_k_blocks': ['attention.candidate_topk_blocks'],
    'attention.indexer.candidate_block_size': ['attention.candidate_block_size'],
    'dspark.target_layers': ['dspark_target_layer_ids'],
    'dspark.block_size': ['dspark_block_size'],
    'dspark.noise_token_id': ['dspark_noise_token_id'],
    'dspark.markov_rank': ['dspark_markov_rank'],
    'dspark.expert_count': ['dspark_n_routed_experts'],
    'dspark.expert_used_count': ['dspark_num_experts_per_tok'],
    'engram.layers': ['engram_layer_ids'],
};

/** Gets ds4.txt's geometry lines as [config.json's name, value], undefined for a value the GGUF does not have. */
function getGeometry(kv: Metadata, vocab: number): [string, string | undefined][] {
    const g = (key: string, otherwise?: string) => kv.format(key) ?? otherwise;
    const clamp = kv.get('swiglu_clamp_exp');
    if (Array.isArray(clamp) && clamp.some(c => Math.abs(Number(c) - Number(clamp[0])) > 1e-6))
        throw new Error(`swiglu_clamp_exp differs between layers (${clamp.slice(0, 8).join(', ')}): the engine `
            + 'takes one swiglu_limit');
    return [
        ['vocab_size', `${vocab}`],
        ['hidden_size', g('embedding_length')],
        ['num_hidden_layers', g('block_count')],
        ['num_attention_heads', g('attention.head_count')],
        ['head_dim', g('attention.key_length')],
        ['qk_rope_head_dim', g('rope.dimension_count')],
        ['q_lora_rank', g('attention.q_lora_rank')],
        ['o_lora_rank', g('attention.output_lora_rank')],
        ['o_groups', g('attention.output_group_count')],
        ['n_routed_experts', g('expert_count')],
        ['num_experts_per_tok', g('expert_used_count')],
        ['moe_intermediate_size', g('expert_feed_forward_length')],
        ['sliding_window', g('attention.sliding_window')],
        ['hc_mult', g('hyper_connection.count')],
        ['hc_sinkhorn_iters', g('hyper_connection.sinkhorn_iterations')],
        ['hc_eps', g('hyper_connection.epsilon')],
        ['index_n_heads', g('attention.indexer.head_count')],
        ['index_head_dim', g('attention.indexer.key_length')],
        ['index_topk', g('attention.indexer.top_k')],
        ['candidate_source_layer_id', g('attention.indexer.candidate_source_layer')],
        ['candidate_topk_blocks', g('attention.indexer.candidate_top_k_blocks')],
        ['candidate_block_size', g('attention.indexer.candidate_block_size')],
        ['rope_scaling.original_max_position_embeddings', g('rope.scaling.original_context_length')],
        ['rope_scaling.factor', g('rope.scaling.factor')],
        ['rope_scaling.beta_fast', g('rope.scaling.yarn_beta_fast')],
        ['rope_scaling.beta_slow', g('rope.scaling.yarn_beta_slow')],
        ['eos_token_id', `${kv.values['tokenizer.ggml.eos_token_id'] ?? 1}`],
        ['rms_norm_eps', g('attention.layer_norm_rms_epsilon')],
        ['routed_scaling_factor', g('expert_weights_scale')],
        ['swiglu_limit', g('swiglu_clamp_exp')?.split(',')[0] || '0.0'],
        ['rope_theta', g('rope.freq_base')],
        ['compress_rope_theta', g('attention.compress_rope_freq_base')],
        ['compress_ratios', g('attention.compress_ratios', '')],
        ['kv_source_layer_ids', g('attention.kv_source_layers', '')],
        ['index_source_layer_ids', g('attention.indexer.source_layers', '')],
        ['engram_layer_ids', g('engram.layers', '')],
        ['max_position_embeddings', g('context_length')],
        ['dspark_block_size', g('dspark.block_size', '0')],
        ['dspark_noise_token_id', g('dspark.noise_token_id', '0')],
        ['dspark_markov_rank', g('dspark.markov_rank', '0')],
        ['dspark_n_routed_experts', g('dspark.expert_count', '0')],
        ['dspark_num_experts_per_tok', g('dspark.expert_used_count', '0')],
        ['dspark_target_layer_ids', g('dspark.target_layers', '')],
    ];
}

/** Adds the DSpark drafter's tensors to `tensors` (its blocks become mtp.N, its head tensors take the checkpoint's
 *  names) and the geometry the model's files may leave out to `kv`. `useSetConstants`: whether to state the noise
 *  token and markov rank that the ISTA-DAS sets leave out. */
async function addDrafter(file: string, fi: number, kv: Metadata, tensors: PackTensor[], groups: number,
    useSetConstants: boolean, log: (line: string) => void) {
    const g = await readGguf(file);
    if (g.metadata['general.architecture'] !== 'dflash')
        throw new Error(`${file}: not a DSpark (dflash) GGUF`);
    const arch = String(kv.values['general.architecture']);
    for (const key of ['block_size', 'expert_count', 'expert_used_count', 'target_layers']) {
        const v = g.metadata[`dflash.${key}`];
        if (v !== undefined)
            kv.setDefault(`${arch}.dspark.${key}`, v, g.floatKeys.has(`dflash.${key}`));
    }
    if (useSetConstants) {
        kv.setDefault(`${arch}.dspark.noise_token_id`, DSPARK_NOISE_TOKEN);
        kv.setDefault(`${arch}.dspark.markov_rank`, DSPARK_MARKOV_RANK);
    }
    const markov = g.tensors.find(t => t.name.includes('markov') && t.shape.length === 2);
    if (markov)
        kv.setDefault(`${arch}.dspark.markov_rank`, markov.shape[0]);
    const last = Number(g.metadata['dflash.block_count']) - 1;
    const head: Readonly<Record<string, string>> = {
        'fc.weight': 'mtp.0.main_proj.weight', 'enc.output_norm.weight': 'mtp.0.main_norm.weight',
        'output_norm.weight': `mtp.${last}.norm.weight`,
        'conf_proj.weight': `mtp.${last}.confidence_head.proj.weight`,
        'markov_w1.weight': `mtp.${last}.markov_head.embed.weight`,
        'markov_w2.weight': `mtp.${last}.markov_head.head.weight`,
    };
    const bad: string[] = [];
    for (const t of g.tensors) {
        const bytes = getTensorBytes(g, t);
        const m = /^blk\.(\d+)\.(.+)$/.exec(t.name);
        const ck = m && m[2] in LAYER ? `mtp.${m[1]}.${LAYER[m[2]]}` : head[t.name];
        if (ck === undefined)
            bad.push(t.name);
        else
            addTensor(tensors, ck, t, fi, bytes, groups, g);
    }
    if (bad.length)
        throw new Error(`DSpark GGUF tensors the pack does not map (${bad.length}): ${bad.slice(0, 12).join(', ')}`);
    log(`DSpark drafter from ${path.basename(file)}: ${last + 1} blocks`);
}

/** Adds the picture reader's tensors to `tensors` under the checkpoint's names (vision.*, aligner.*) and gets its
 *  geometry lines for ds4.txt. */
async function addVisionTower(file: string, fi: number, kv: Metadata, tensors: PackTensor[],
    log: (line: string) => void): Promise<[string, string][]> {
    const g = await readGguf(file);
    if (g.metadata['clip.projector_type'] !== 'deepseek41v')
        throw new Error(`${file}: not a DeepSeek-V4.1 picture reader (projector `
            + `${g.metadata['clip.projector_type']})`);
    const fixed: Readonly<Record<string, string>> = {
        'v.patch_embd.weight': 'vision.patch_embed.proj.weight', 'v.patch_embd.bias': 'vision.patch_embed.proj.bias',
        'v.post_ln.weight': 'vision.norm.weight', 'mm.1.weight': 'aligner.w1.weight', 'mm.1.bias': 'aligner.w1.bias',
        'mm.2.weight': 'aligner.w2.weight', 'mm.2.bias': 'aligner.w2.bias', 'v.token_embd.img_start': 'image_start',
        'v.image_newline': 'image_newline', 'v.token_embd.img_end': 'image_end',
    };
    const block: Readonly<Record<string, string>> = {
        'ln1.weight': 'norm1.weight', 'ln2.weight': 'norm2.weight', 'attn_qkv.weight': 'attn.wqkv.weight',
        'attn_qkv.bias': 'attn.wqkv.bias', 'attn_out.weight': 'attn.wo.weight', 'attn_out.bias': 'attn.wo.bias',
        'ffn_gate.weight': 'mlp.gate.weight', 'ffn_up.weight': 'mlp.up.weight', 'ffn_down.weight': 'mlp.w2.weight',
    };
    const bad: string[] = [];
    for (const t of g.tensors) {
        const bytes = getTensorBytes(g, t);
        const m = /^v\.blk\.(\d+)\.(.+)$/.exec(t.name);
        const ck = m && m[2] in block ? `vision.blocks.${m[1]}.${block[m[2]]}` : fixed[t.name];
        if (ck === undefined) {
            bad.push(t.name);
            continue;
        }
        const shape = t.shape.toReversed();
        // (the patch convolution [out][3][14][14] is read as [out][3 * 14 * 14], the same bytes)
        if (t.name === 'v.patch_embd.weight')
            shape.splice(1, shape.length - 1, shape.slice(1).reduce((a, b) => a * b, 1));
        tensors.push({ name: ck, type: t.typeName, file: fi, offset: t.offset, bytes, shape });
    }
    if (bad.length)
        throw new Error(`mmproj tensors the pack does not map (${bad.length}): ${bad.slice(0, 12).join(', ')}`);
    const imageToken = (kv.values['tokenizer.ggml.tokens'] as GgufValue[] | undefined ?? [])
        .indexOf('<｜deepseek_image｜>');
    if (imageToken < 0)
        throw new Error('The vocabulary has no <｜deepseek_image｜> token.');
    const v = (key: string) => {
        const k = `clip.vision.${key}`;
        return g.metadata[k] === undefined ? undefined : formatValue(g.metadata[k], g.floatKeys.has(k));
    };
    const lines: [string, string | undefined][] = [
        ['vision.num_hidden_layers', v('block_count')], ['vision.hidden_size', v('embedding_length')],
        ['vision.num_attention_heads', v('attention.head_count')],
        ['vision.intermediate_size', v('feed_forward_length')], ['vision.patch_size', v('patch_size')],
        ['vision.downsample_ratio', v('projector.scale_factor')], ['vision.rope_theta', '10000'],
        ['vision.max_image_tokens', '1024'], ['vision.min_pixels', v('image_min_pixels')],
        ['image_token_id', `${imageToken}`],
    ];
    log(`vision tower from ${path.basename(file)}: ${v('block_count')} blocks, image token ${imageToken}`);
    return lines.filter((l): l is [string, string] => l[1] !== undefined);
}

/** Adds a tensor to `tensors` under the checkpoint name `ck`, split the way the engine reads it: the grouped
 *  output projection (`*.attn.wo_a.slice`) one entry a group, the routed experts one entry an expert. */
function addTensor(tensors: PackTensor[], ck: string, t: GgufTensor, file: number, bytes: number, groups: number,
    g: GgufFile) {
    let shape = t.shape.toReversed();
    const add = (name: string, offset: number, size: number, dims: number[]) =>
        tensors.push({ name, type: t.typeName, file, offset, bytes: size, shape: dims });
    if (ck.endsWith('.attn.wo_a.slice')) {
        // [groups * o_lora][in], or [groups][o_lora][in] in the ISTA-DAS sets: group i is rows i * o_lora on
        if (shape.length === 3 && shape[0] === groups)
            shape = [shape[0] * shape[1], shape[2]];
        if (shape.length !== 2 || shape[0] % groups)
            throw new Error(`${path.basename(g.path)}: ${t.name} [${shape}] does not split in ${groups} groups`);
        for (let i = 0; i < groups; i++)
            add(`${ck}.${i}.weight`, t.offset + i * bytes / groups, bytes / groups, [shape[0] / groups, shape[1]]);
    } else if (ck.includes('.ffn.experts.')) {
        // [experts][out][in] → layers.N.ffn.experts.E.w1.weight
        const [prefix, role] = [ck.slice(0, ck.lastIndexOf('.')), ck.slice(ck.lastIndexOf('.') + 1)];
        for (let i = 0; i < shape[0]; i++)
            add(`${prefix}.${i}.${role}.weight`, t.offset + i * bytes / shape[0], bytes / shape[0], shape.slice(1));
    } else {
        add(ck, t.offset, bytes, shape);
    }
}

/** Gets the size of a tensor of a type the engine reads; throws for another type or rows of partial blocks. */
function getTensorBytes(g: GgufFile, t: GgufTensor): number {
    if (!PACK_TYPES.has(t.typeName) || t.bytes === undefined)
        throw new Error(`${path.basename(g.path)}: ${t.name} has ggml type ${t.typeId}, which the engine does not `
            + 'read');
    if (t.offset + t.bytes > g.size)
        throw new Error(`${path.basename(g.path)}: ${t.name} ends after the end of the file.`);
    if (t.shape[0] % BLOCK_GEOMETRY[t.typeName][0])
        throw new Error(`${path.basename(g.path)}: ${t.name} rows of ${t.shape[0]} are not whole `
            + `${t.typeName} blocks`);
    return t.bytes;
}

/** Converts llama.cpp's names of the Engram metadata (Unsloth's files from 2026-10-19 on: ple.*, the hash heads'
 *  offsets counted across the layers' tables) to the engram.* keys (each layer's offsets from its own table),
 *  unless the engram.* keys are there. */
function convertPleKeys(kv: Metadata) {
    const layers = kv.get('ple.layers');
    if (isNonEmpty(kv.get('engram.layers')) || !isNonEmpty(layers))
        return;
    const ngram = Number(kv.get('ple.ngram_size')), heads = Number(kv.get('ple.heads_per_ngram'));
    const offsets = getNumbers(kv.get('ple.head_offsets')), sizes = getNumbers(kv.get('ple.head_vocab_sizes'));
    const columns = (ngram - 1) * heads, layerCount = getNumbers(layers).length;
    if (offsets.length !== layerCount * columns || sizes.length !== offsets.length)
        throw new Error(`ple: ${offsets.length} head offsets, ${sizes.length} sizes for ${layerCount} layers x `
            + `${columns} columns`);
    const own: number[] = [], rows: number[] = [];
    for (let i = 0; i < layerCount; i++) {
        const o = offsets.slice(i * columns, (i + 1) * columns), s = sizes.slice(i * columns, (i + 1) * columns);
        own.push(...o.map(x => x - o[0]));
        rows.push(o.at(-1)! + s.at(-1)! - o[0]);
    }
    const values: [string, GgufValue | undefined][] = [['layers', layers], ['max_ngram_size', ngram],
        ['head_count', heads], ['head_dim', kv.get('embedding_length_per_layer_input')],
        ['multipliers', kv.get('ple.layer_multipliers')], ['primes', sizes], ['offsets', own],
        ['num_embeddings', rows]];
    for (const [k, v] of values) {
        if (v !== undefined)
            kv.set(`engram.${k}`, v);
    }
}

/** Splits llama.cpp's one Engram tensor (per_layer_token_embd: every Engram layer's table, one after another)
 *  into each layer's blk.N.engram_embd, the same bytes read in place. */
function splitPle(source: Source, kv: Metadata) {
    const ple = source.tensors.find(t => t.name === 'per_layer_token_embd.weight');
    if (!ple)
        return;
    const layers = getNumbers(kv.get('engram.layers') ?? []), rows = getNumbers(kv.get('engram.num_embeddings') ?? []);
    if (ple.shape.length !== 2 || !PACK_TYPES.has(ple.typeName) || ple.bytes === undefined
        || rows.length !== layers.length || rows.reduce((a, b) => a + b, 0) !== ple.shape[1])
        throw new Error(`${path.basename(source.file.path)}: ${ple.name} [${ple.shape}] does not split in the `
            + `Engram layers ${layers} of ${rows} rows`);
    const rowBytes = ple.bytes / ple.shape[1];
    let start = 0;
    const parts = layers.map((il, i) => {
        const part = { ...ple, name: `blk.${il}.engram_embd.weight`, shape: [ple.shape[0], rows[i]],
            offset: ple.offset + start * rowBytes, bytes: rows[i] * rowBytes };
        start += rows[i];
        return part;
    });
    source.tensors = [...source.tensors.filter(t => t !== ple), ...parts];
}

/** Reads the Engram's hash parameters that the ISTA-DAS sets carry as integer tensors instead of metadata
 *  (engram_token_map I32, engram_primes / _offsets / _multipliers I64) into the engram.* keys that are not set,
 *  and copies their spelling of the Engram's other keys to the dotted ones. */
async function readIntTensors(sources: Source[], kv: Metadata) {
    const wanted: Readonly<Record<string, [string, 4 | 8]>> = {
        'engram_token_map.weight': ['token_map', 4], 'engram_primes.weight': ['primes', 8],
        'engram_offsets.weight': ['offsets', 8], 'engram_multipliers.weight': ['multipliers', 8],
    };
    for (const { file, tensors } of sources) {
        for (const t of tensors) {
            const want = wanted[t.name];
            if (!want || kv.get(`engram.${want[0]}`) !== undefined)
                continue;
            const count = t.shape.reduce((a, b) => a * b, 1);
            const { buffer } = await readFileRange(file.path, t.offset, count * want[1]);
            const values = want[1] === 4 ? [...new Int32Array(buffer)]
                : [...new BigInt64Array(buffer)].map(toSafeNumber);
            kv.set(`engram.${want[0]}`, values);
        }
    }
    const spellings = [['engram.layers', 'engram.layer_ids'], ['engram.max_ngram_size', 'engram_max_ngram_size'],
        ['engram.head_count', 'engram_n_heads'], ['engram.head_dim', 'engram_head_dim'],
        ['engram.pad_token_id', 'engram_pad_token_id'], ['engram.head_dim', 'engram.key_length'],
        ['engram.pad_token_id', 'engram.pad_id']];
    for (const [dotted, theirs] of spellings) {
        const value = kv.get(theirs);
        if (kv.get(dotted) === undefined && value !== undefined)
            kv.set(dotted, value);
    }
}

/** Writes engram.bin: "DSE1", the vocabulary size, layer count, n-gram size, heads, head width and pad token as
 *  int32, the token map (int32, one a token), then the multipliers, primes and offsets (int64). Writes nothing for
 *  a model without Engram layers. Gets the layer and hash column counts. */
async function writeEngram(file: string, kv: Metadata, vocab: number) {
    const layers = getNumbers(kv.get('engram.layers') ?? []);
    if (!layers.length)
        return { layers: 0, columns: 0 };
    const ngram = Number(kv.get('engram.max_ngram_size')), heads = Number(kv.get('engram.head_count'));
    const [tokenMap, multipliers, primes, offsets] = ['token_map', 'multipliers', 'primes', 'offsets']
        .map(k => getNumbers(kv.get(`engram.${k}`)));
    const columns = (ngram - 1) * heads, n = layers.length;
    if (multipliers.length !== n * ngram || primes.length !== n * columns || offsets.length !== n * columns)
        throw new Error(`engram: ${multipliers.length} multipliers, ${primes.length} primes, ${offsets.length} `
            + `offsets for ${n} layers x ${columns} columns (ngram ${ngram})`);
    const pad = tokenMap[Number(kv.get('engram.pad_token_id'))];
    if (pad === undefined)
        throw new Error('engram: the pad token is not in the token map.');
    const header = Buffer.alloc(28);
    header.write('DSE1', 'latin1');
    [vocab, n, ngram, heads, Number(kv.get('engram.head_dim')), pad]
        .forEach((v, i) => header.writeInt32LE(v, 4 + i * 4));
    const map = new Int32Array(vocab);
    map.set(tokenMap.slice(0, vocab));
    const longs = BigInt64Array.from([...multipliers, ...primes, ...offsets], BigInt);
    await writeFile(file, Buffer.concat([header, Buffer.from(map.buffer), Buffer.from(longs.buffer)]));
    return { layers: n, columns };
}

/** Gets whether the model's files end in the Engram table file `files.engram`, which is not among `files.shards`
 *  (ISTA-DASLab's six-file sets declare six files and publish five, the sixth being the Engram file all their sets
 *  share; Unsloth's low-bit sets end in theirs). */
async function isEngramLastShard(files: DeepSeekFiles, split: number) {
    if (!files.engram || files.shards.length !== split - 1)
        return false;
    const engram = await realpath(files.engram);
    if ((await Promise.all(files.shards.map(f => realpath(f)))).includes(engram))
        return false;
    return isEngramTable(await readGguf(engram), split);
}

/** Gets whether a GGUF is an Engram table file: architecture `engram` (the first release) or `*-engram` (the
 *  four-file ISTA-DAS layout), an `*.engram.source` key (the six-file layout's), or the last file of a split of
 *  `split` files that holds only per_layer_token_embd. */
function isEngramTable(g: GgufFile, split: number) {
    const arch = String(g.metadata['general.architecture'] ?? '');
    return arch === 'engram' || arch.endsWith('-engram')
        || Object.keys(g.metadata).some(k => k.endsWith('.engram.source'))
        || (!arch && g.metadata['split.count'] === split && g.metadata['split.no'] === split - 1
            && g.tensors.length === 1 && g.tensors[0].name === 'per_layer_token_embd.weight');
}

/** Gets whether the model's files hold Engram layer `il`'s part `part` (in Unsloth's or the ISTA-DAS sets' form). */
function hasPart(il: number, part: string, names: ReadonlySet<string>) {
    if (names.has(`blk.${il}.${part}.weight`))
        return true;
    if (part === 'engram_kv')
        return names.has(`blk.${il}.engram_wkv.weight`);
    return part === 'engram_gate' && names.has(`blk.${il}.engram_q.weight`) && names.has(`blk.${il}.engram_k.weight`);
}

/** Finds the model in `fileOrFolder`: the file itself, or the first file of the one DeepSeek model in the folder. */
async function findModelFile(fileOrFolder: string) {
    if (await isFile(fileOrFolder))
        return fileOrFolder;
    const names = (await readdir(fileOrFolder)).filter(n => /\.gguf$/i.test(n)
        && (!/-\d{5}-of-\d{5}\.gguf$/i.test(n) || /-00001-of-\d{5}\.gguf$/i.test(n))).sort();
    const models: string[] = [];
    for (const n of names) {
        const g = await readGguf(path.join(fileOrFolder, n)).catch(() => undefined);
        if (g?.metadata['general.architecture'] === 'deepseek41')
            models.push(path.join(fileOrFolder, n));
    }
    if (models.length !== 1)
        throw new Error(models.length ? `${fileOrFolder} holds several DeepSeek models: ${models.join(', ')}`
            : `${fileOrFolder} holds no DeepSeek-V4.1 GGUF.`);
    return models[0];
}

/** Gets the folders a model's companion files may be in: the model's own, the one above it, and the `*-shared`
 *  folders beside the model's (setup downloaded the files the sets share to one). */
async function getCompanionFolders(folder: string) {
    const parent = path.dirname(folder);
    const shared = (await readdir(parent, { withFileTypes: true }).catch(() => []))
        .filter(e => e.isDirectory() && e.name.endsWith('-shared')).map(e => path.join(parent, e.name)).sort();
    return [folder, parent, ...shared];
}

/** Finds the first file, in `folders` order and by name, whose name passes `isNamed` and whose header passes
 *  `test`. */
async function findCompanion(folders: string[], isNamed: (name: string) => boolean,
    test: (g: GgufFile) => boolean = () => true) {
    for (const folder of folders) {
        for (const n of (await readdir(folder).catch(() => [])).filter(isNamed).sort()) {
            const file = path.join(folder, n);
            if (await readGguf(file).then(test, () => false))
                return file;
        }
    }
    return undefined;
}

/** Gets the path of `file` from the folder `model`, with `/` between folders, as tensors.txt names files. */
async function getRelativePath(model: string, file: string) {
    const relative = path.relative(model, await realpath(file));
    if (path.isAbsolute(relative))
        throw new Error(`${file} must be on the same drive as the model's files.`);
    return relative.replaceAll('\\', '/');
}

/** Formats a metadata value for ds4.txt as Python printed it: floats as `16.0`, lists joined with commas, true and
 *  false as 1 and 0. */
function formatValue(value: GgufValue, isFloat: boolean): string {
    if (Array.isArray(value))
        return value.map(v => formatValue(v, isFloat)).join(',');
    if (typeof value === 'number' && isFloat)
        return formatPythonFloat(value);
    return typeof value === 'boolean' ? `${Number(value)}` : `${value}`;
}

/** Gets a metadata value that is a list of numbers; throws if it is not one. */
function getNumbers(value: GgufValue | undefined): number[] {
    if (!Array.isArray(value) || value.some(v => typeof v !== 'number'))
        throw new Error(`Expected a list of numbers in the model's Engram metadata, but found ${value}`);
    return value as number[];
}

/** Gets whether a metadata value is a list with items. */
function isNonEmpty(value: GgufValue | undefined) {
    return Array.isArray(value) && value.length > 0;
}

/** Converts a 64-bit integer to a number; throws if it does not fit one exactly. */
function toSafeNumber(value: bigint) {
    if (value > BigInt(Number.MAX_SAFE_INTEGER) || value < BigInt(Number.MIN_SAFE_INTEGER))
        throw new Error(`The Engram value ${value} is too big to read.`);
    return Number(value);
}

/** Gets whether `file` exists and is a file. */
async function isFile(file: string) {
    return stat(file).then(s => s.isFile(), () => false);
}

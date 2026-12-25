import { t } from './translation.ts';

/**
 *  The ggml types each engine program runs a model's weights in, as the engines' own checks define them, so that
 *  Strataq offers, configures and loads only models their engine can run. The engines run their weights in the
 *  types the files store them in; a type without kernels is refused when the engine starts. Change these tables
 *  together with the engine code they copy:
 *
 *  - strata-qwen4 runs its routed experts on the GPU kernels of
 *    engine/src/common/kernels/cuda/iq_kernels.cu, which CUDA and HIP builds compile alike: native_expert_supported()
 *    takes a layer whose gate and up type is in the macro list *_GU_FMTS and whose down type is in
 *    *_D_FMTS (both *_EXPERT_FMTS now, as the release builds have it, with the Q6K_EXPERTS option on:
 *    engine/CMakeLists.txt), each row a whole number of blocks.
 *    engine/src/models/qwen38/model.cpp (load_expert_layout) checks every layer with it. Its drafter (the MTP block
 *    after the trunk) is checked too, but one it cannot run is only switched off, so the table applies to the trunk.
 *  - Its dense projections and output head are read from the GGUF by native_mmvq_supported()'s types
 *    (engine/src/common/kernels/cuda/native_mmvq.cu), as its native head (engine/src/models/qwen38/native_head.cpp)
 *    does; it reads float ones from the pack the app makes.
 *  - strata-nemochonk takes the same expert types but NVFP4, and in its other matrices those but MXFP4, or BF16, which
 *    it converts as it loads (place_matrix in engine/src/models/common/dense_weights.cpp).
 *  - strata-glimmer has no experts, and takes the same types in its matrices (with the same place_matrix).
 *  - strata-ds41 has no entry yet. It reads GGUF experts of the types gg_type_of() lists
 *    (engine/src/models/deepseekv41/ds4_model_impl.hpp), and runs a layer whose types have no GPU kernels on its CPU
 *    lane (ds4_load.cu); its catalog packs are all of those types. (A DeepSeek model's files are not one split model
 *    that readGgufModel reads, which a check would need first.)
 */
/** *_EXPERT_FMTS, with the values in a block of each type. */
const EXPERT_TYPES: Readonly<Record<string, number>> = {
    IQ2_XXS: 256, IQ2_XS: 256, IQ3_XXS: 256, IQ1_S: 256, IQ4_NL: 32, IQ3_S: 256, IQ2_S: 256, IQ4_XS: 256,
    IQ1_M: 256, Q4_0: 32, Q4_1: 32, Q5_0: 32, Q5_1: 32, Q8_0: 32, MXFP4: 32, NVFP4: 64, Q2_0: 64, Q2_K: 256,
    Q3_K: 256, Q4_K: 256, Q5_K: 256, Q6_K: 256, TQ2_T: 128, TQK6: 128, TQK7: 128, TQP5: 128, TQP6: 128, TQP7: 128,
};
/** strata-qwen4's types. */
const QWEN4_ENGINE_TYPES: EngineTypes = {
    expertGateUp: EXPERT_TYPES, // *_GU_FMTS
    expertDown: EXPERT_TYPES, // *_D_FMTS
    // native_dense.cpp's eligible() and the output head: native_mmvq_supported()'s types, and float ones from the pack
    denseName: new RegExp(String.raw`^(blk\.\d+\.(attn_(qkv|gate|q|k|v|output)|ssm_out|ffn_(gate|up|down)_shexp`
        + String.raw`|nextn\.eh_proj)|output)\.weight$`),
    dense: new Set(['Q4_0', 'Q5_0', 'Q5_1', 'Q8_0', 'Q3_K', 'Q4_K', 'Q5_K', 'Q6_K', 'IQ4_NL', 'IQ4_XS', 'Q2_0',
        'IQ2_XXS', 'IQ2_XS', 'IQ3_XXS', 'IQ3_S', 'IQ2_S', 'IQ1_M', 'F32', 'F16', 'BF16']),
};

/** strata-nemochonk's types. */
const { NVFP4: _, ...NEMOCHONK_EXPERT_TYPES } = EXPERT_TYPES;
const NEMOCHONK_ENGINE_TYPES: EngineTypes = {
    expertGateUp: NEMOCHONK_EXPERT_TYPES,
    expertDown: NEMOCHONK_EXPERT_TYPES,
    denseName: new RegExp(String.raw`^(blk\.\d+\.(attn_(q|k|v|gate|output)|ssm_(alpha|beta)|indexer\.attn_(q_b|k)`
        + String.raw`|ffn_(up|down)(_shexp)?|ffn_latent_(up|down))|output)\.weight$`),
    dense: new Set([...Object.keys(NEMOCHONK_EXPERT_TYPES).filter(type => type !== 'MXFP4'), 'BF16']),
};

/** strata-glimmer's types. */
const GLIMMER_ENGINE_TYPES: EngineTypes = {
    expertGateUp: {},
    expertDown: {},
    denseName: /^(blk\.\d+\.(attn_(q|k|v|gate|output)|ffn_(gate|up|down))|output)\.weight$/,
    dense: NEMOCHONK_ENGINE_TYPES.dense,
};

/** The types each model family's engine runs, by the `arch` of its model configurations. */
const ENGINE_TYPES: Readonly<Record<string, EngineTypes>> = {
    qwen4exp: QWEN4_ENGINE_TYPES, qwen35moe: QWEN4_ENGINE_TYPES, nemochonk: NEMOCHONK_ENGINE_TYPES,
    'muse-glimmer': GLIMMER_ENGINE_TYPES,
};

/** The types an engine runs a model's weights in. */
interface EngineTypes {
    /** The types of the routed experts' gate and up matrices, with the values in one block of each. */
    expertGateUp: Readonly<Record<string, number>>;
    /** The types of the routed experts' down matrices, with the values in one block of each. */
    expertDown: Readonly<Record<string, number>>;
    /** Matches the names of the matrices besides the experts that the engine reads from the GGUF. */
    denseName: RegExp;
    /** The types of those matrices. */
    dense: ReadonlySet<string>;
}

/** Tells whether the engine of models of `arch` refuses some types (has an entry in ENGINE_TYPES). */
export function hasTypeLimits(arch: string): boolean {
    return arch in ENGINE_TYPES;
}

/** What findUnsupportedTypes needs of a tensor: its name, ggml type name and shape (innermost first). */
export interface TensorHeader {
    name: string;
    typeName: string;
    shape: readonly number[];
}

/** Gets the types of the tensors of a model of `arch` that its engine cannot run, by name and in the order found;
 *  none if it can run them all, or its engine has no entry here. `tensors` are the model's; those of blocks
 *  `trunkLayers` and above (an MTP block, which the engine only switches off if it cannot run it) are left out. */
export function findUnsupportedTypes(arch: string, tensors: Iterable<TensorHeader>, trunkLayers = Infinity)
    : string[] {
    const types = ENGINE_TYPES[arch];
    if (!types)
        return [];
    const found = new Set<string>();
    for (const { name, typeName, shape } of tensors) {
        if (Number(/^blk\.(\d+)\./.exec(name)?.[1] ?? -1) >= trunkLayers)
            continue;
        const role = /^blk\.\d+\.ffn_(gate|up|down)_exps\.weight$/.exec(name)?.[1];
        const block = role === 'down' ? types.expertDown[typeName] : role ? types.expertGateUp[typeName] : undefined;
        if (role ? block === undefined || shape[0] % block !== 0
            : types.denseName.test(name) && !types.dense.has(typeName))
            found.add(typeName);
    }
    return [...found];
}

/** Gets the message that says a model's weights are stored in `types` (findUnsupportedTypes), which its engine
 *  cannot run, in the page's language (in English on the server). */
export function describeUnsupportedTypes(types: readonly string[]): string {
    return t('This model file stores some of its weights as {types}, which Strataq\'s engine cannot run yet. '
        + 'Choose another pack (quantization) of this model on the Get models page.',
    { types: types.join(', ') }, 'models.unsupported-types');
}

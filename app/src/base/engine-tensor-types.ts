import { t } from './translation.ts';

/**
 *  The ggml types each engine program runs a model's weights in, as the engines' own checks define them, so that
 *  Strataq offers, configures and loads only models their engine can run. The engines run their weights in the
 *  types the files store them in; a type without kernels is refused when the engine starts. Change these tables
 *  together with the engine code they copy:
 *
 *  - strata-qwen4 and strata-q36 run their routed experts on the GPU kernels of
 *    engine/src/common/kernels/cuda/iq_kernels.cu, which CUDA and HIP builds compile alike: native_expert_supported()
 *    takes a layer whose gate and up type is in the macro list *_GU_FMTS and whose down type is in
 *    *_D_FMTS (both *_EXPERT_FMTS now, as the release builds have it, with the Q6K_EXPERTS option on:
 *    engine/CMakeLists.txt), each row a whole number of blocks.
 *    engine/src/models/qwen38/model.cpp (load_expert_layout) and engine/src/models/qwen36/q36_engine.cu check every
 *    layer with it. strata-qwen4's drafter (the MTP block after the trunk) is checked too, but one it cannot run is
 *    only switched off, so its table applies to the trunk; strata-q36 always loads its MTP block (q36_engine.cu).
 *  - Their dense projections and output head are read from the GGUF by native_mmvq_supported()'s types
 *    (engine/src/common/kernels/cuda/native_mmvq.cu): strata-q36 refuses another type, float ones included, and
 *    strata-qwen4's native head (engine/src/models/qwen38/native_head.cpp) too; strata-qwen4 reads float ones from
 *    the pack the app makes.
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
const QWEN36_ENGINE_TYPES: EngineTypes = {
    expertGateUp: EXPERT_TYPES, // *_GU_FMTS
    expertDown: EXPERT_TYPES, // *_D_FMTS
    // native_mmvq_supported()
    dense: new Set(['Q4_0', 'Q5_0', 'Q5_1', 'Q8_0', 'Q3_K', 'Q4_K', 'Q5_K', 'Q6_K', 'IQ4_NL', 'IQ4_XS', 'Q2_0',
        'IQ2_XXS', 'IQ2_XS', 'IQ3_XXS', 'IQ3_S', 'IQ2_S', 'IQ1_M']),
    isDrafterOptional: false,
};
/** strata-qwen4: the same kernels, float projections from the pack, and a drafter it can switch off. */
const QWEN4_ENGINE_TYPES: EngineTypes = {
    ...QWEN36_ENGINE_TYPES,
    dense: new Set([...QWEN36_ENGINE_TYPES.dense, 'F32', 'F16', 'BF16']),
    isDrafterOptional: true,
};

/** The types each model family's engine runs, by the `arch` of its model configurations. strata-qwen4 runs Qwen3.6
 *  too; strata-q36, which runs it only when a model configuration names it, has QWEN36_ENGINE_TYPES' limits. */
const ENGINE_TYPES: Readonly<Record<string, EngineTypes>> = {
    qwen4exp: QWEN4_ENGINE_TYPES, qwen35moe: QWEN4_ENGINE_TYPES,
};

/** The types an engine runs a model's weights in. */
interface EngineTypes {
    /** The types of the routed experts' gate and up matrices, with the values in one block of each. */
    expertGateUp: Readonly<Record<string, number>>;
    /** The types of the routed experts' down matrices, with the values in one block of each. */
    expertDown: Readonly<Record<string, number>>;
    /** The types of the projections the engine reads from the GGUF (DENSE_NAME). */
    dense: ReadonlySet<string>;
    /** Whether the engine runs without the model's MTP block (its drafter) when it cannot run that block's types,
     *  which are then not checked. */
    isDrafterOptional: boolean;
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

/** The names of the projections the engines read from the GGUF besides the experts: native_dense.cpp's
 *  eligible() and q36_engine.cu's mat(), and the output head. */
const DENSE_NAME =
    /^(blk\.\d+\.(attn_(qkv|gate|q|k|v|output)|ssm_out|ffn_(gate|up|down)_shexp|nextn\.eh_proj)|output)\.weight$/;

/** Gets the types of the tensors of a model of `arch` that its engine cannot run, by name and in the order found;
 *  none if it can run them all, or its engine has no entry here. `tensors` are the model's; those of blocks
 *  `trunkLayers` and above (an MTP block) are left out if the engine can do without them (isDrafterOptional). */
export function findUnsupportedTypes(arch: string, tensors: Iterable<TensorHeader>, trunkLayers = Infinity)
    : string[] {
    const types = ENGINE_TYPES[arch];
    if (!types)
        return [];
    const found = new Set<string>();
    for (const { name, typeName, shape } of tensors) {
        if (types.isDrafterOptional && Number(/^blk\.(\d+)\./.exec(name)?.[1] ?? -1) >= trunkLayers)
            continue;
        const role = /^blk\.\d+\.ffn_(gate|up|down)_exps\.weight$/.exec(name)?.[1];
        const block = role === 'down' ? types.expertDown[typeName] : role ? types.expertGateUp[typeName] : undefined;
        if (role ? block === undefined || shape[0] % block !== 0
            : DENSE_NAME.test(name) && !types.dense.has(typeName))
            found.add(typeName);
    }
    return [...found];
}

/** Gets the message that says a model's weights are stored in `types` (findUnsupportedTypes), which its engine
 *  cannot run, in the page's language (in English on the server). */
export function describeUnsupportedTypes(types: readonly string[]): string {
    return t('This model file stores some of its weights as {types}, which Strataq\'s engine cannot run yet. '
        + 'Choose another pack (quantization) of this model on the Download tab.',
    { types: types.join(', ') }, 'models.unsupported-types');
}

import { findEngineOfProgram, getEngine } from './engines.ts';
import { getFamily, type ModelConfig } from './model-configs.ts';

/** A model whose conversation memory Strataq may know. Unlike `ModelFamily`, it tells Qwen3.6 from Qwen3.8, and
 *  Qwen4-35B-A3B from Qwen3.8, which run on one engine at different sizes. `qwen36-own` is Qwen3.6 on its own engine
 *  (strata-q36), which stores conversations differently. */
export type SizedModel = 'qwen38' | 'qwen4' | 'deepseek41' | 'qwen36' | 'qwen36-own';

/** Short names of the models, as the Models tab shows them. */
export const MODEL_NAMES: Readonly<Record<SizedModel, string>> = {
    qwen38: 'Qwen3.8', qwen4: 'Qwen4', deepseek41: 'DeepSeek V4.1', qwen36: 'Qwen3.6', 'qwen36-own': 'Qwen3.6',
};

/** How much memory one model's conversations take, for one way of storing their context. A missing figure is
 *  unknown. */
export interface ConversationSizes {
    model: SizedModel;
    /** The `--kv` choice these figures are for; absent for an engine that offers no choice. */
    kv?: string;
    /** Bytes that each token a conversation holds takes from the memory shared by experts and conversations (the
     *  paged engines' page pool), including page padding. 0 for an engine without such a pool. */
    perToken?: number;
    /** Bytes the engine sets aside when it loads, for each token of "Max context per conversation"
     *  (`--max-context`), however long the conversations get. */
    perMaxToken?: number;
    /** Bytes that each conversation takes before it holds any token (state that does not grow): from the pool on
     *  the paged engines, set aside at load on Qwen3.6. */
    perConversation?: number;
}

/**
 *  The measured conversation sizes of every model. Measured on an AMD Ryzen AI Max+ 395 (Radeon 8060S, one GPU)
 *  at commit 3fc2863f6, by starting each engine (no request) with `--max-context` 32768 and 131072 and otherwise
 *  equal settings, and reading GET_MEMORY_USE:
 *  - Paged engines (Qwen3.8, Qwen4, DeepSeek V4.1, Qwen3.6 on strata-qwen4): `perToken` and `perConversation` are
 *    the `token_bytes` and `conversation_bytes` it reports at 32768 (at 131072 they are under 1% smaller, from page
 *    padding);
 *    `perMaxToken` is the growth of all its memory blocks between the two starts, divided by 98304 tokens.
 *  - Qwen3.6 on strata-q36 reports no blocks and has no pool: its conversation memory, set aside at load, grew by
 *    45056 bytes a token (11 attention layers, its MTP block's included, × K and V × 2 heads × 256 × 4-byte
 *    floats), and the GPU's free memory fell by 51200 bytes a token, the rest being its attention working buffers.
 *    `perConversation` is the conversation memory less 32768 × 45056: the recurrent state of its 30 other layers.
 *  Qwen3.8: pack iq3_s, `--vision`, `--mtp`, `--prefill 16384`, `--spec 4`, 16 conversation slots; the figure at the
 *  maximum was the same with int8 and q4_0 and is assumed for fp16 and k8v4; without `--vision` it was 283.
 *  DeepSeek V4.1: pack deepseek-v4.1-flash-ist-das-2.00bpw, `--dspark auto`, 8 conversation slots.
 *  Qwen3.6 (strata-q36): Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf, one conversation slot (`--batch` unset); each further
 *  slot sets aside its own conversation memory.
 *  Qwen4-35B-A3B: Qwen4-35B-A3B-UD-Q4_K_S, measured at 55811f9d9, its drafter loaded (`--drafter auto`), no
 *  `--vision`, 16 conversation slots and no `--gpu-mib`, so the pool grew with `--max-context` (the default of
 *  `--tokens-max`): `perMaxToken` is the growth of the blocks outside the pool, the same with every `--kv`.
 *  Qwen3.6 on strata-qwen4: the same file, measured at bdadc1087 on 2026-12-15, no drafter, no
 *  `--vision`, the default conversation slots and no `--gpu-mib`; `perMaxToken` is the growth of its working
 *  buffers ("other": the verifier's and the model's), which the pool holds; only `--kv fp16` was measured.
 */
export const CONVERSATION_SIZES: readonly ConversationSizes[] = [
    { model: 'qwen38', kv: 'fp16', perToken: 28640, perMaxToken: 295, perConversation: 117683200 },
    { model: 'qwen38', kv: 'int8', perToken: 15437, perMaxToken: 295, perConversation: 117683200 },
    { model: 'qwen38', kv: 'k8v4', perToken: 12587, perMaxToken: 295, perConversation: 117683200 },
    { model: 'qwen38', kv: 'q4_0', perToken: 9252, perMaxToken: 295, perConversation: 117683200 },
    { model: 'qwen4', kv: 'fp16', perToken: 24068, perMaxToken: 281, perConversation: 65863680 },
    { model: 'qwen4', kv: 'int8', perToken: 13112, perMaxToken: 281, perConversation: 65863680 },
    { model: 'qwen4', kv: 'k8v4', perToken: 10672, perMaxToken: 281, perConversation: 65863680 },
    { model: 'qwen4', kv: 'q4_0', perToken: 7832, perMaxToken: 281, perConversation: 65863680 },
    { model: 'deepseek41', perToken: 936, perMaxToken: 72, perConversation: 10874880 },
    { model: 'qwen36', kv: 'fp16', perToken: 20480, perMaxToken: 2588, perConversation: 65863680 },
    { model: 'qwen36-own', perToken: 0, perMaxToken: 51200, perConversation: 65871872 },
];

/** Gets the model a model configuration runs, from its `arch` or its engine program's name, and for the Qwen3.8
 *  engine, from the name of its model file or folder; undefined if they do not tell. */
export function findSizedModel(config: ModelConfig): SizedModel | undefined {
    const arch = config.arch ?? (config.exe ? findEngineOfProgram(config.exe)?.arch : undefined);
    if (arch === 'deepseek41' || !arch && getFamily(config) === 'deepseek41')
        return 'deepseek41';
    if (arch === 'qwen35moe' || !arch && /q36|qwen3\.?6/i.test(config.exe ?? ''))
        return getEngine(config).name === 'strata-q36' ? 'qwen36-own' : 'qwen36';
    if (arch === 'qwen4exp' || !arch && /q38|qwen3\.?8/i.test(config.exe ?? '')) {
        const name = config.model?.replace(/[\\/]+$/, '').split(/[\\/]/).at(-1) ?? '';
        return /qwen-?4(?!\d)/i.test(name) ? 'qwen4' : 'qwen38';
    }
    return undefined;
}

/** Gets the conversation sizes of `model`, or of every model when it is undefined. */
export function getConversationSizes(model?: SizedModel): readonly ConversationSizes[] {
    return model ? CONVERSATION_SIZES.filter(s => s.model === model) : CONVERSATION_SIZES;
}

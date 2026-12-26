import { describe, expect, it } from 'vitest';

import { describeUnsupportedTypes, findUnsupportedTypes } from '../src/base/engine-tensor-types.ts';

describe('findUnsupportedTypes', () => {
    /** A layer's expert tensors of Qwen4-35B-A3B's shape (2048 x 512, 256 experts). */
    const experts = (layer: number, gateUp: string, down: string) => [
        { name: `blk.${layer}.ffn_gate_exps.weight`, typeName: gateUp, shape: [2048, 512, 256] },
        { name: `blk.${layer}.ffn_up_exps.weight`, typeName: gateUp, shape: [2048, 512, 256] },
        { name: `blk.${layer}.ffn_down_exps.weight`, typeName: down, shape: [512, 2048, 256] },
    ];

    const tensor = (name: string, typeName: string) => ({ name, typeName, shape: [2048, 2048] });

    it("runs the expert types of Unsloth's Qwen4 UD packs, and names those the Qwen engines cannot run", () => {
        const model = [...experts(0, 'IQ2_XXS', 'IQ2_XS'), ...experts(1, 'IQ1_S', 'IQ3_S'),
            ...experts(2, 'Q2_K', 'Q3_K'), ...experts(3, 'MXFP4', 'Q4_K')];
        expect(findUnsupportedTypes('qwen4exp', model)).toEqual([]);
        const unsupported = [...model, ...experts(4, 'TQ1_0', 'IQ2_S'), ...experts(5, 'Q4_K', 'TQ2_0')];
        expect(findUnsupportedTypes('qwen4exp', unsupported)).toEqual(['TQ1_0', 'TQ2_0']);
        // layer 5 is the MTP block of a model of five trunk layers: its drafter is only switched off
        expect(findUnsupportedTypes('qwen4exp', unsupported, 5)).toEqual(['TQ1_0']);
    });

    it('checks the trunk of a Qwen3.6 model, whose MTP block strata-qwen4 only switches off, as Qwen3.8\'s', () => {
        const model = [...experts(0, 'Q4_K', 'Q5_K'), ...experts(1, 'IQ2_XXS', 'TQ2_0')];
        expect(findUnsupportedTypes('qwen35moe', model, 1)).toEqual([]);
        expect(findUnsupportedTypes('qwen35moe', model, 2)).toEqual(['TQ2_0']);
    });

    it('refuses a down type whose block does not divide the expert width (Qwen3.8: 640)', () => {
        const flashNext = (down: string) =>
            [{ name: 'blk.0.ffn_down_exps.weight', typeName: down, shape: [640, 2560, 512] }];
        expect(findUnsupportedTypes('qwen4exp', flashNext('IQ4_XS'))).toEqual(['IQ4_XS']);
        expect(findUnsupportedTypes('qwen4exp', flashNext('IQ2_XS'))).toEqual(['IQ2_XS']);
        expect(findUnsupportedTypes('qwen4exp', flashNext('IQ4_NL'))).toEqual([]);
    });

    it('checks the projections the engines read from the GGUF, but not other tensors', () => {
        const model = [tensor('blk.0.attn_qkv.weight', 'Q4_1'), tensor('output.weight', 'TQ1_0'),
            tensor('blk.0.ffn_up_shexp.weight', 'BF16'), tensor('blk.0.nextn.eh_proj.weight', 'F16'),
            tensor('blk.0.ssm_alpha.weight', 'Q4_1'), tensor('token_embd.weight', 'Q2_K')];
        // strata-qwen4 reads float projections from the pack
        expect(findUnsupportedTypes('qwen4exp', model)).toEqual(['Q4_1', 'TQ1_0']);
        expect(findUnsupportedTypes('qwen35moe', model)).toEqual(['Q4_1', 'TQ1_0']);
    });

    it("knows the types of Mistral 5 Nano's engine", () => {
        const dense = ['attn_q', 'ssm_alpha', 'indexer.attn_q_b', 'ffn_up', 'ffn_down_shexp', 'ffn_latent_up'];
        const model = (type: string) => dense.map(name => tensor(`blk.0.${name}.weight`, type));
        expect(findUnsupportedTypes('nemochonk', [...model('BF16'), ...model('Q8_0'), ...experts(0, 'MXFP4', 'MXFP4'),
            tensor('blk.0.ffn_gate_inp.weight', 'F32')])).toEqual([]);
        for (const type of ['MXFP4', 'NVFP4', 'F16'])
            expect(findUnsupportedTypes('nemochonk', model(type))).toEqual([type]);
        expect(findUnsupportedTypes('nemochonk', experts(0, 'NVFP4', 'Q4_0'))).toEqual(['NVFP4']);
    });

    it("knows the types of Muse Glimmer's engine", () => {
        const model = (type: string) =>
            ['attn_gate', 'ffn_gate', 'ffn_down'].map(name => tensor(`blk.0.${name}.weight`, type));
        expect(findUnsupportedTypes('muse-glimmer', [...model('Q4_K'), tensor('output.weight', 'BF16'),
            tensor('blk.0.post_ffw_norm.weight', 'F32')])).toEqual([]);
        for (const type of ['MXFP4', 'F16'])
            expect(findUnsupportedTypes('muse-glimmer', model(type))).toEqual([type]);
    });

    it('limits no type of an engine without a table (DeepSeek)', () => {
        expect(findUnsupportedTypes('deepseek41', experts(0, 'IQ1_S', 'Q2_K'))).toEqual([]);
    });

    it('says which types and what to do', () => {
        expect(describeUnsupportedTypes(['IQ2_XS', 'Q4_K'])).toBe('This model file stores some of its weights as '
            + 'IQ2_XS, Q4_K, which Strataq\'s engine cannot run yet. Choose another pack (quantization) of this model '
            + 'on the Get models page.');
    });
});

import { describe, expect, it } from 'vitest';

import { formatBytesPrecisely } from '../src/base/format.ts';
import { CONVERSATION_SIZES, findSizedModel, getConversationSizes } from '../src/base/model-sizes.ts';
import { findSetting } from '../src/base/settings.ts';

describe('conversation sizes', () => {
    it('tell the model from the arch or the engine program', () => {
        expect(findSizedModel({ exe: './build/strata-qwen4.exe' })).toBe('qwen38');
        expect(findSizedModel({ exe: './q36/strata-qwen4.exe' })).toBe('qwen38');
        expect(findSizedModel({ exe: './deepseek/strata-qwen4.exe' })).toBe('qwen38');
        expect(findSizedModel({ exe: './strata-q36.exe', arch: 'qwen4exp' })).toBe('qwen38');
        expect(findSizedModel({ exe: './build/strata-q38.exe' })).toBe('qwen38');
        expect(findSizedModel({ arch: 'qwen4exp', model: 'models/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf' }))
            .toBe('qwen4');
        expect(findSizedModel({ arch: 'qwen4exp', model: 'Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf' }))
            .toBe('qwen38');
        expect(findSizedModel({ arch: 'qwen4exp', model: 'C:/Strataq-qwen4/Qwen3.8-Flash-Next.gguf' }))
            .toBe('qwen38');
        expect(findSizedModel({ arch: 'qwen4exp', model: 'C:\\models\\Qwen4-35B-A3B\\' })).toBe('qwen4');
        expect(findSizedModel({ exe: './build/strata-q36' })).toBe('qwen36');
        expect(findSizedModel({ exe: './engine/strata-dsv41.exe' })).toBe('deepseek41');
        expect(findSizedModel({ exe: './strata-qwen4.exe', arch: 'deepseek41' })).toBe('deepseek41');
        expect(findSizedModel({ exe: './my-engine', arch: 'qwen35moe' })).toBe('qwen36');
        expect(findSizedModel({ exe: './strata-q36.exe', arch: 'qwen35moe' })).toBe('qwen36');
        expect(findSizedModel({ arch: 'nemochonk' })).toBe('nemochonk');
        expect(findSizedModel({ exe: './build/strata-nemochonk.exe' })).toBe('nemochonk');
        expect(findSizedModel({ arch: 'muse-glimmer' })).toBe('glimmer');
        expect(findSizedModel({})).toBeUndefined();
    });

    it('list one model\'s rows, or every row without a model', () => {
        expect(getConversationSizes()).toBe(CONVERSATION_SIZES);
        expect(getConversationSizes('qwen38').map(s => s.kv)).toEqual(['fp16', 'int8', 'k8v4', 'q4_0']);
        expect(getConversationSizes('deepseek41')).toHaveLength(1);
        expect(getConversationSizes('qwen4').map(s => s.kv)).toEqual(['fp16', 'int8', 'k8v4', 'q4_0']);
        expect(getConversationSizes('qwen36').map(s => s.kv)).toEqual(['fp16']);
    });

    it('fill the max-context help table', () => {
        const table = findSetting('--max-context')!.helpTable!;
        expect(table().rows).toHaveLength(CONVERSATION_SIZES.length);
        expect(table('deepseek41').rows).toEqual([['DeepSeek V4.1', '(no choice)', '70.3 KiB', '914 KiB', '10.4 MiB']]);
        expect(table('qwen38').rows.every(r => r.length === table().head.length)).toBe(true);
    });
});

describe('formatBytesPrecisely', () => {
    it('uses the largest unit the size fills', () => {
        expect([undefined, 0, 1023, 15437, 117683200, 3 * 2 ** 30].map(formatBytesPrecisely))
            .toEqual(['–', '0 B', '1023 B', '15.1 KiB', '112 MiB', '3.0 GiB']);
    });
});

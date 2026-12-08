import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

import { Tokenizer } from '../src/chat/tokenizer.ts';

/** Ids the reference (Python) tokenizer produced for a corpus of tricky strings, per pre-tokenizer. The packs'
 *  vocabularies are too big for the repository, so each case runs only where its pack folder exists. */
const golden = JSON.parse(readFileSync(new URL('./fixtures/tokenizer-golden.json', import.meta.url), 'utf8')) as
    Record<string, { folder: string; cases: { text: string; special: boolean; ids: number[] }[] }>;

describe('Tokenizer', () => {
    it("takes a piece that is a token as that token under qwen4's rule (llama.cpp's ignore_merges)", () => {
        const tokens = ['a', 'b', 'c', 'ab', 'abc'];
        expect(new Tokenizer(tokens, ['a b'], [], 'qwen35').encode('abc')).toEqual([3, 2]);
        expect(new Tokenizer(tokens, ['a b'], [], 'qwen4').encode('abc')).toEqual([4]);
    });
});

describe.each(Object.entries(golden))('Tokenizer (%s)', (_, { folder, cases }) => {
    it.skipIf(!existsSync(folder))('matches the reference ids and round-trips', async () => {
        const tok = await Tokenizer.load(folder);
        for (const c of cases) {
            expect(tok.encode(c.text, c.special), JSON.stringify(c.text)).toEqual(c.ids);
            expect(tok.decode(c.ids)).toBe(c.text);
        }
    }, 60_000);
});

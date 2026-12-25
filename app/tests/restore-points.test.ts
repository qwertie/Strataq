import { describe, expect, it } from 'vitest';

import { findTurnOpeners, getRestorePointKeys, type TurnOpeners } from '../src/chat/restore-points.ts';
import { Tokenizer } from '../src/chat/tokenizer.ts';

const USER = [900], SYSTEM = [901], TEXT = 7;
const OPENERS: TurnOpeners = { user: USER, system: SYSTEM };

describe('getRestorePointKeys', () => {
    it('asks for the shared start, the last user turn and the tail', () => {
        const ids = makeIds(2000, USER, 1500, 5, USER, 3000);
        expect(getRestorePointKeys(ids, OPENERS, 512))
            .toEqual({ shared: 2000, marks: '3506', tail: ids.length - 512 });
    });

    it("leaves out points before token 1024, and asks for none without the user turn's opener", () => {
        expect(getRestorePointKeys(makeIds(300, USER, 100, USER, 100), OPENERS, 512)).toEqual({});
        expect(getRestorePointKeys(makeIds(1500, USER, 1500, USER, 3000), { user: [], system: [] }, 512))
            .toEqual({});
    });

    it('takes a system turn after the first user turn as the last turn', () => {
        const ids = makeIds(1500, USER, 1500, SYSTEM, 40);
        expect(getRestorePointKeys(ids, OPENERS, 0)).toEqual({ shared: 1500, marks: '3001' });
        expect(ids[3001]).toBe(SYSTEM[0]);
    });

    it('puts the tail only inside a last turn longer than the tail', () => {
        const ids = makeIds(1200, USER, 4000);
        expect(getRestorePointKeys(ids, OPENERS, 0)).toEqual({ shared: 1200 });
        expect(getRestorePointKeys(ids, OPENERS, 300)).toEqual({ shared: 1200, tail: ids.length - 300 });
        expect(getRestorePointKeys(makeIds(1200, USER, 100), OPENERS, 512)).toEqual({ shared: 1200 });
    });

    it("matches openers of several tokens (Qwen's <|im_start|> and the role)", () => {
        const user = [500, 1], system = [500, 2], assistant = [500, 3];
        const ids = makeIds(1500, user, 1500, assistant, 300, user, 200, system, 40, assistant);
        const keys = getRestorePointKeys(ids, { user, system }, 0);
        const mark = ids.length - 2 - 40 - 2;
        expect(keys).toEqual({ shared: 1500, marks: String(mark) });
        expect(ids.slice(mark, mark + 2)).toEqual(system);
    });
});

describe('findTurnOpeners', () => {
    it("finds each family's openers, and none in a vocabulary without them", () => {
        const tokens = ['<|im_start|>', 'user', 'system', '<｜User｜>', '<｜System｜>'];
        const tok = new Tokenizer(tokens, [], [3, 1, 1, 3, 3], 'qwen4');
        expect(findTurnOpeners(tok, 'qwen')).toEqual({ user: [0, 1], system: [0, 2] });
        expect(findTurnOpeners(tok, 'deepseek41')).toEqual({ user: [3], system: [4] });
        const mistral = new Tokenizer(['[INST]', '[SYSTEM_PROMPT]'], [], [3, 3], 'tekken-num3');
        expect(findTurnOpeners(mistral, 'nemochonk')).toEqual({ user: [0], system: [1] });
        const glimmer = new Tokenizer(['<|start|>', 'user', 'system'], [], [3, 1, 1], 'inkling2');
        expect(findTurnOpeners(glimmer, 'glimmer')).toEqual({ user: [0, 1], system: [0, 2] });
        const plain = new Tokenizer(['user', 'system'], [], [], 'qwen4');
        expect(findTurnOpeners(plain, 'qwen')).toEqual({ user: [], system: [] });
    });
});

/** Makes prompt ids from parts: a number is that many text tokens, an array is those ids. */
function makeIds(...parts: (number | number[])[]): number[] {
    const ids: number[] = [];
    for (const part of parts) {
        if (Array.isArray(part))
            ids.push(...part);
        else
            ids.push(...Array<number>(part).fill(TEXT));
    }
    return ids;
}

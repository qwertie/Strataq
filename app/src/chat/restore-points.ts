import { type ModelFamily } from '../base/model-configs.ts';
import { type Tokenizer } from './tokenizer.ts';

/**
 *  Where a request asks the engine to keep restore points (docs/contracts/protocol.md). A restore point is the
 *  engine's state at one position of the prompt. When a later prompt matches this one only up to that point, the
 *  engine goes back there instead of reading the prompt again from an earlier point, or from the start. The engine
 *  keeps some points on its own (the end of the last prompt, and for Qwen the end of the system prompt and of the
 *  chat's history); these keys ask for the places a later prompt is likely to leave this one. Every client gets them,
 *  the Chat page and the OpenAI and Anthropic APIs alike, since the server places them from the prompt's tokens.
 *
 *  The engine decides how many points to retain and which to evict
 *  (engine/include/strata/common/state/restore_points.hpp). Rewinding to an older turn reads from the nearest
 *  retained point before it.
 */

/** The tokens that open a turn in a family's chat template. */
export interface TurnOpeners {
    /** A user turn; tool results are in user turns too. Empty if the vocabulary lacks the opening token. */
    user: number[];
    /** A system turn. */
    system: number[];
}

/** Tokens before the first point: a start this short is read again in about the time a point costs. */
const LEAST_POSITION = 1024;
/** How far before the prompt's end the tail point goes. */
const TAIL_TOKENS = 512;

/** Finds the tokens that open a user turn and a system turn: DeepSeek's `<｜User｜>` and `<｜System｜>`, Mistral's
 *  `[INST]` and `[SYSTEM_PROMPT]`, Qwen's `<|im_start|>` and Glimmer's `<|start|>` with the role's name. Used by
 *  LoadedModel to place hints in the rendered prompt. */
export function findTurnOpeners(tokenizer: Tokenizer, family: ModelFamily): TurnOpeners {
    switch (family) {
        case 'deepseek41': return { user: findOpener('<｜User｜>'), system: findOpener('<｜System｜>') };
        case 'nemochonk': return { user: findOpener('[INST]'), system: findOpener('[SYSTEM_PROMPT]') };
        case 'glimmer': return { user: findOpener('<|start|>', 'user'), system: findOpener('<|start|>', 'system') };
        case 'qwen': return { user: findOpener('<|im_start|>', 'user'), system: findOpener('<|im_start|>', 'system') };
    }

    function findOpener(control: string, role = ''): number[] {
        return tokenizer.specialIds.has(control) ? tokenizer.encode(control + role, true) : [];
    }
}

/** Gets the engine's request keys that ask for restore points in the prompt `ids`:
 *  - `shared`: the start of the first user turn, which ends the system prompt and its tools. Other conversations
 *    that start the same way go back there, and the engine gives this point up last.
 *  - `marks`: the start of the last user turn (or of a system turn after the first user turn). Editing that
 *    message, or sending it again, goes back there.
 *  - `tail`: `tail` tokens before the end, inside a last turn longer than that: a new question after the same long
 *    document goes back there.
 *  No point goes before token 1024, and none is asked for without the user turn's opener. */
export function getRestorePointKeys(ids: readonly number[], openers: TurnOpeners, tail = TAIL_TOKENS):
    Record<string, number | string> {
    if (!openers.user.length)
        return {};
    // A message that holds an opener's text literally also matches (prompts are encoded with control tokens on).
    // That only puts a point where it helps less; the answer is the same.
    let first: number | undefined, last: number | undefined;
    for (let i = 0; i < ids.length; i++) {
        if (opensAt(i, openers.user)) {
            first ??= i;
            last = i;
        } else if (first !== undefined && opensAt(i, openers.system)) {
            last = i;
        }
    }
    const keys: Record<string, number | string> = {};
    if (first !== undefined && first >= LEAST_POSITION)
        keys.shared = first;
    if (last !== undefined && last >= LEAST_POSITION && last !== first)
        keys.marks = String(last);
    const tailAt = ids.length - tail;
    if (tail > 0 && tailAt >= LEAST_POSITION && (last === undefined || tailAt > last))
        keys.tail = tailAt;
    return keys;

    function opensAt(i: number, opener: number[]): boolean {
        return opener.length > 0 && opener.every((id, k) => ids[i + k] === id);
    }
}

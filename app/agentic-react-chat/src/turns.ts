import type { ChatTurn, ToolCallRecord, TurnPart } from './types.js';

// Helpers that read and update what a turn's parts hold.

/** What `getTurnText` puts between the text parts of a turn. */
const TEXT_SEPARATOR = '\n\n';

/** The text of each list of parts, which can be cached as `ChatTurn.parts` isn't changed in place. */
const texts = new WeakMap<readonly TurnPart[], string>();

/** Gets the text of a turn, without its reasoning: its text parts, separated by blank lines.
 *  Decorations and searches refer to a turn's text by offsets in this string. */
export function getTurnText(turn: Pick<ChatTurn, 'parts'>): string {
    let text = texts.get(turn.parts);
    if (text === undefined) {
        text = joinParts(turn, 'text');
        texts.set(turn.parts, text);
    }
    return text;
}

/** Gets everything that the model reasoned in a turn. */
export function getTurnReasoning(turn: Pick<ChatTurn, 'parts'>): string {
    return joinParts(turn, 'reasoning');
}

/** Gets where the text of each part starts in `getTurnText`; parts without text have the offset
 *  where text after them would start. */
export function getTextOffsets(parts: readonly TurnPart[]): number[] {
    let offset = 0;
    return parts.map(part => {
        const start = offset;
        offset += part.kind === 'text' ? part.text.length + TEXT_SEPARATOR.length : 0;
        return start;
    });
}

/** Gets the tool calls of a turn, in order. */
export function getToolCalls(turn: Pick<ChatTurn, 'parts'>): ToolCallRecord[] {
    return turn.parts.flatMap(part => (part.kind === 'tool' ? part.call : []));
}

/** Replaces tool calls with `update(call)`, reusing `parts` if none changed. */
export function mapToolCalls(
    parts: readonly TurnPart[],
    update: (call: ToolCallRecord) => ToolCallRecord,
): readonly TurnPart[] {
    let changed = false;
    const mapped = parts.map(part => {
        if (part.kind === 'tool') {
            const call = update(part.call);
            if (call !== part.call) {
                changed = true;
                return { ...part, call };
            }
        }
        return part;
    });
    return changed ? mapped : parts;
}

/** What an agent new to a conversation needs of it: the `summary` of the last compaction that has
 *  one, and the turns after it. */
export interface CompactedTurns {
    /** The user turns that the agent was replying to when it was compacted halfway; it sees them
     *  before the summary. */
    prompts: readonly ChatTurn[];
    summary?: string;
    /** The turns after the compaction, starting with the rest of its turn. If that turn starts with
     *  the compaction, the user turns it replies to come first, as they aren't in the summary. */
    turns: readonly ChatTurn[];
}

/** Gets what an agent new to a conversation needs of `turns`. */
export function getTurnsSinceSummary(turns: readonly ChatTurn[]): CompactedTurns {
    for (let i = turns.length - 1; i >= 0; i--) {
        const { parts } = turns[i];
        const index = parts.findLastIndex(part => part.kind === 'compaction' && part.summary);
        const part = parts[index];
        if (part?.kind === 'compaction') {
            const rest = [{ ...turns[i], parts: parts.slice(index + 1) }, ...turns.slice(i + 1)];
            const prompts = getLastPrompts(turns.slice(0, i));
            return index === 0
                ? { prompts: [], summary: part.summary, turns: [...prompts, ...rest] }
                : { prompts, summary: part.summary, turns: rest };
        }
    }
    return { prompts: [], turns };
}

/** Gets the user turns at the end of `turns`. */
export function getLastPrompts(turns: readonly ChatTurn[]): readonly ChatTurn[] {
    return turns.slice(turns.findLastIndex(turn => turn.role !== 'user') + 1);
}

function joinParts(turn: Pick<ChatTurn, 'parts'>, kind: 'text' | 'reasoning'): string {
    return turn.parts.flatMap(part => (part.kind === kind ? part.text : [])).join(TEXT_SEPARATOR);
}

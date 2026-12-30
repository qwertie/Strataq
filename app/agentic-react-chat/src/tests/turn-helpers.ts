import { getToolCalls, getTurnReasoning, getTurnText } from '../turns.js';
import type { ChatTurn, QuestionRecord } from '../types.js';

/** Makes a turn that consists of text (by default with the text as its id). */
export function makeTextTurn(role: ChatTurn['role'], text: string, id = text, createdAt = 0): ChatTurn {
    return { id, role, parts: [{ kind: 'text', text }], createdAt };
}

/** Gets the questions that the agent asked in a turn, in order. */
export function getQuestions(turn: ChatTurn): QuestionRecord[] {
    return turn.parts.flatMap(part => (part.kind === 'question' ? part.question : []));
}

/** Sorts out a turn by kind of part, for matching what it has without regard to the order. */
export function summarizeTurn(turn: ChatTurn) {
    const { parts, ...rest } = turn;
    return {
        ...rest,
        text: getTurnText(turn),
        reasoning: getTurnReasoning(turn),
        toolCalls: getToolCalls(turn),
        questions: getQuestions(turn),
    };
}

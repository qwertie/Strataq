import { getToolCalls, getTurnsSinceSummary, getTurnText } from '../turns.js';
import type { ChatTurn, ImageAttachment, SavedSession } from '../types.js';

const MAX_TRANSCRIPT_FIELD = 2000;

/** What a harness that keeps its own session sends for a run. */
export interface HarnessInput {
    /** Start a new session: this is its first run, or the history was rewound or retried. */
    fresh: boolean;
    /** The new user messages, preceded by a transcript of any turns the session hasn't seen. */
    text: string;
    pictures: ImageAttachment[];
}

/** Plans a run's input from `history` (ending with the new user turns) and the ids of the turns
 *  the harness's session already has, which must be a prefix of `history` to continue it. */
export function planHarnessInput(seenTurnIds: readonly string[], history: readonly ChatTurn[]): HarnessInput {
    const fresh = seenTurnIds.length === 0 || seenTurnIds.some((id, index) => history[index]?.id !== id);
    const unseen = history.slice(fresh ? 0 : seenTurnIds.length);
    const firstNew = unseen.findLastIndex(turn => turn.role !== 'user') + 1;
    const missed = unseen.slice(0, firstNew);
    const messages = unseen.slice(firstNew);
    // Retrying a failed turn sends no new message
    const newText = messages.map(getTurnText).join('\n\n') || 'Please continue.';
    const text = missed.length === 0 ? newText : [
        'Another agent handled these turns of the conversation without you. Here they are as plain text '
            + '(its reasoning and full tool output are not available):',
        `<earlier-conversation>\n${formatTranscript(missed)}\n</earlier-conversation>`,
        `The user's new message:\n\n${newText}`,
    ].join('\n\n');
    return { fresh, text, pictures: messages.flatMap(turn => turn.pictures ?? []) };
}

/** Gets the ids of the turns of `history` that a session saved before a restart has seen, or
 *  `undefined` if there is none that fits the history. */
export function findSeenTurnIds(saved: SavedSession | undefined, history: readonly ChatTurn[]): string[] | undefined {
    return saved && history[saved.turnCount - 1]?.id === saved.lastTurnId
        ? history.slice(0, saved.turnCount).map(turn => turn.id)
        : undefined;
}

function formatTranscript(history: readonly ChatTurn[]): string {
    const { prompts, summary, turns } = getTurnsSinceSummary(history);
    const start = summary ? [`Summary of the first part: ${summary}`] : [];
    return [...prompts.map(turn => `User: ${getTurnText(turn)}`), ...start, ...turns.map(turn => {
        if (turn.role === 'user') {
            const pictures = turn.pictures?.length ? ` [${turn.pictures.length} picture(s)]` : '';
            return `${turn.sender === 'harness' ? 'Harness' : 'User'}: ${getTurnText(turn)}${pictures}`;
        }
        const calls = getToolCalls(turn).map(call => (
            `[Tool ${call.name}(${truncate(JSON.stringify(call.arguments))}) returned: `
                + `${truncate(call.result?.text ?? '(no result)')}]`
                + (call.result?.note ? `\n✂ ${call.result.note}` : '')
        ));
        return [...calls, `Assistant: ${getTurnText(turn)}`].join('\n');
    })].join('\n\n');
}

function truncate(text: string): string {
    return text.length > MAX_TRANSCRIPT_FIELD ? `${text.slice(0, MAX_TRANSCRIPT_FIELD)}…` : text;
}

import type { ChatTurn, TurnPart } from '../types.js';

/** A run of reasoning blocks, tool calls and short in-between paragraphs within an assistant
 *  turn, as the half-open range `start..end` of indexes into the turn's parts. */
export interface WorkGroup {
    start: number;
    end: number;
    /** How long the work took, if the parts' timestamps tell. */
    ms?: number;
}

/** Longest one-line paragraph (exclusive) that joins a work group when it sits between two
 *  reasoning blocks or tool calls. */
const MAX_INTERLUDE_CHARS = 255;

/** Finds the complete work groups among `parts`: runs of at least two reasoning blocks or tool
 *  calls, including any one-line paragraph shorter than 255 characters between two of them. A
 *  group is complete once the turn stops `streaming`, or once the turn continues past it with
 *  something that can't join it. */
export function findWorkGroups(turn: ChatTurn, parts: readonly TurnPart[], streaming: boolean): WorkGroup[] {
    const groups: WorkGroup[] = [];
    let start = 0;
    while (start < parts.length) {
        if (!isWork(parts[start])) {
            start++;
            continue;
        }
        let end = start + 1;
        while (end < parts.length) {
            if (isWork(parts[end])) {
                end++;
            } else if (isWork(parts[end + 1]) && isInterlude(turn, parts[end])) {
                end += 2;
            } else {
                break;
            }
        }
        if (end - start >= 2 && isComplete(end)) {
            groups.push({ start, end, ms: measure(start, end) });
        }
        start = end;
    }
    return groups;

    function isComplete(end: number): boolean {
        if (!streaming) {
            return true;
        }
        // While streaming, a short last paragraph may still be an interlude
        return end < parts.length && !(end === parts.length - 1 && isInterlude(turn, parts[end]));
    }

    function measure(start: number, end: number): number | undefined {
        const from = start === 0 ? turn.createdAt : parts[start].at;
        const to = end < parts.length ? parts[end].at : turn.completedAt;
        return from !== undefined && to !== undefined ? to - from : undefined;
    }
}

/** Formats a duration like "45s", "23m 7s" or "1h 2m". */
export function formatWorkDuration(ms: number): string {
    const seconds = Math.max(1, Math.round(ms / 1000));
    const h = Math.floor(seconds / 3600);
    const m = Math.floor(seconds / 60) % 60;
    if (h > 0) {
        return `${h}h ${m}m`;
    }
    return m > 0 ? `${m}m ${seconds % 60}s` : `${seconds}s`;
}

function isWork(part: TurnPart | undefined): boolean {
    return part?.kind === 'reasoning' || part?.kind === 'toolCalls';
}

function isInterlude(turn: ChatTurn, part: TurnPart): boolean {
    if (part.kind !== 'content') {
        return false;
    }
    const text = turn.content.slice(part.start, part.end).trim();
    return text.length < MAX_INTERLUDE_CHARS && !text.includes('\n');
}

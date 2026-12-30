import { getContextTokens } from '../harnesses/tool-result-limit.js';
import { t } from '../translation.js';
import { mapToolCalls } from '../turns.js';
import type { AgentEvent, ChatTurn, ContextUsage, TurnMetrics, TurnPart } from '../types.js';

// Helpers that build up a `ChatTurn` as the agent's events arrive. The `record*` and `finish*`
// functions change the turn in place, since a turn in progress belongs to the run that fills it.

/** Records an event of an agent on its `turn` (in place). Text goes on the end of the last part if
 *  that is text of the same kind, unless `isNewStep` (the model began another response). */
export function recordAgentEvent(turn: ChatTurn, event: AgentEvent, isNewStep = false): void {
    if (event.kind === 'content' || event.kind === 'reasoning') {
        const kind = event.kind === 'content' ? 'text' : 'reasoning';
        const last = turn.parts.at(-1);
        if (!event.text) {
            return;
        }
        if (last?.kind === kind && !isNewStep) {
            turn.parts = [...turn.parts.slice(0, -1), { ...last, text: last.text + event.text }];
        } else {
            recordPart(turn, { kind, text: event.text });
        }
    } else if (event.kind === 'tool_start') {
        const { id, name, arguments: args } = event;
        recordPart(turn, { kind: 'tool', call: { id, name, arguments: args, running: true } });
    } else if (event.kind === 'tool_end') {
        turn.parts = mapToolCalls(turn.parts, call => (
            call.id === event.id ? { ...call, running: false, result: event.result } : call
        ));
    } else if (event.kind === 'tool_discard') {
        turn.parts = turn.parts.filter(part => part.kind !== 'tool' || part.call.id !== event.id);
    } else if (event.kind === 'compaction') {
        const { summary, running } = event;
        turn.parts = turn.parts.filter(part => part.kind !== 'compaction' || !part.running);
        recordPart(turn, { kind: 'compaction', summary, ...running && { running } });
    } else if (event.kind === 'metrics') {
        turn.metrics = addResponseMetrics(turn.metrics, event.metrics);
    } else if (event.kind === 'notice') {
        turn.notice = event.text;
    }
}

/** Appends `part` to `turn` (in place), stamped with the time. */
export function recordPart(turn: ChatTurn, part: TurnPart): void {
    turn.parts = [...turn.parts, { ...part, at: Date.now() }];
}

/** Ends the tool calls of a finished `turn` (in place) that never reported a result, and removes a
 *  compaction that didn't finish. */
export function finishRunningParts(turn: ChatTurn): void {
    const parts = turn.parts.filter(part => part.kind !== 'compaction' || !part.running);
    turn.parts = mapToolCalls(parts, call => (call.running
        ? { ...call, running: false, result: call.result ?? { ok: false, text: t('Ended without a result.') } }
        : call));
}

/** Copies `turns` with `turn` in place of the turn of the same id, or else at the end. */
export function getWithTurn(turns: readonly ChatTurn[], turn: ChatTurn): ChatTurn[] {
    const copy = { ...turn };
    return turns.some(item => item.id === turn.id)
        ? turns.map(item => (item.id === turn.id ? copy : item))
        : [...turns, copy];
}

/** Finds the tokens used in context after the latest turn with token counts. */
export function findContextTokens(turns: readonly ChatTurn[]): number | undefined {
    for (let i = turns.length - 1; i >= 0; i -= 1) {
        const metrics = turns[i].metrics;
        const tokens = metrics && getContextTokens(metrics);
        if (tokens !== undefined) {
            return tokens;
        }
    }
    return undefined;
}

/** Gets the context fill after `turns`. */
export function getContextUsage(turns: readonly ChatTurn[], maxContext: number | undefined): ContextUsage {
    return { usedTokens: findContextTokens(turns) ?? 0, maxTokens: maxContext };
}

let idCounter = 0;

/** Makes a unique id starting with `prefix`. */
export function makeId(prefix: string): string {
    idCounter += 1;
    const rand = Math.random().toString(36).slice(2, 8);
    return `${prefix}_${Date.now().toString(36)}_${idCounter}_${rand}`;
}

/** Adds the metrics of one model response to the totals of the turn it belongs to. */
function addResponseMetrics(turnMetrics: TurnMetrics | undefined, response: TurnMetrics): TurnMetrics {
    const contextTokens = getContextTokens(response) ?? turnMetrics?.contextTokens;
    if (!turnMetrics) {
        return { ...response, contextTokens };
    }
    const outputTokens = addIfDefined(turnMetrics.outputTokens, response.outputTokens);
    // Decode time is only known for the turn if it's known for every token
    const decodeMs = isDecodeTimed(turnMetrics) && isDecodeTimed(response)
        ? addIfDefined(turnMetrics.decodeMs, response.decodeMs)
        : undefined;
    return {
        ...response,
        outputTokens,
        promptMs: addIfDefined(turnMetrics.promptMs, response.promptMs),
        decodeMs,
        tokensPerSecond: decodeMs && outputTokens !== undefined
            ? outputTokens / (decodeMs / 1000)
            : response.tokensPerSecond,
        contextTokens,
    };
}

function isDecodeTimed(metrics: TurnMetrics): boolean {
    return metrics.outputTokens !== undefined && metrics.decodeMs !== undefined;
}

function addIfDefined(a: number | undefined, b: number | undefined): number | undefined {
    return a === undefined ? b : a + (b ?? 0);
}

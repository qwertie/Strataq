import { t } from '../i18n.js';
import type { AgentEvent, ChatTurn, ContextUsage, TurnMetrics, TurnPart } from '../types.js';

// Helpers that build up a `ChatTurn` as the agent's events arrive. The `record*` and `finish*`
// functions change the turn in place, since a turn in progress belongs to the run that fills it.

/** Records an event of an agent on its `turn` (in place). */
export function recordAgentEvent(turn: ChatTurn, event: AgentEvent): void {
    if (event.kind === 'content' || event.kind === 'reasoning') {
        const kind = event.kind === 'content' ? 'content' : 'reasoning';
        turn[kind] = (turn[kind] ?? '') + event.text;
        recordTextPart(turn, kind, event.text.length);
    } else if (event.kind === 'tool_start') {
        const { id, name, arguments: args } = event;
        turn.toolCalls = [...(turn.toolCalls ?? []), { id, name, arguments: args, running: true }];
        recordPart(turn, { kind: 'toolCalls', index: turn.toolCalls.length - 1 });
    } else if (event.kind === 'tool_end') {
        turn.toolCalls = turn.toolCalls?.map(item => (
            item.id === event.id ? { ...item, running: false, result: event.result } : item
        ));
    } else if (event.kind === 'tool_discard') {
        removeToolCall(turn, event.id);
    } else if (event.kind === 'metrics') {
        turn.metrics = addResponseMetrics(turn.metrics, event.metrics);
    } else if (event.kind === 'notice') {
        turn.notice = event.text;
    }
}

/** Appends `part` to the display order of `turn` (in place), stamped with the time. */
export function recordPart(turn: ChatTurn, part: TurnPart): void {
    turn.parts?.push({ ...part, at: Date.now() });
}

/** Ends the tool calls of a finished `turn` (in place) that never reported a result. */
export function finishRunningTools(turn: ChatTurn): void {
    turn.toolCalls = turn.toolCalls?.map(call => (call.running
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

/** Gets the tokens in context after the response that `metrics` measured, if known. */
export function getContextTokens(metrics: TurnMetrics): number | undefined {
    if (metrics.contextTokens !== undefined) {
        return metrics.contextTokens;
    }
    const hasTokens = metrics.promptTokens !== undefined || metrics.outputTokens !== undefined;
    return hasTokens ? (metrics.promptTokens ?? 0) + (metrics.outputTokens ?? 0) : undefined;
}

let idCounter = 0;

/** Makes a unique id starting with `prefix`. */
export function makeId(prefix: string): string {
    idCounter += 1;
    const rand = Math.random().toString(36).slice(2, 8);
    return `${prefix}_${Date.now().toString(36)}_${idCounter}_${rand}`;
}

function recordTextPart(turn: ChatTurn, kind: 'content' | 'reasoning', length: number): void {
    const end = turn[kind]?.length ?? 0;
    const last = turn.parts?.at(-1);
    if (last?.kind === kind) {
        last.end = end;
    } else {
        recordPart(turn, { kind, start: end - length, end });
    }
}

function removeToolCall(turn: ChatTurn, id: string): void {
    const index = turn.toolCalls?.findIndex(call => call.id === id) ?? -1;
    if (index < 0) {
        return;
    }
    turn.toolCalls = turn.toolCalls?.filter(call => call.id !== id);
    turn.parts = turn.parts
        ?.filter(part => part.kind !== 'toolCalls' || part.index !== index)
        .map(part => (part.kind === 'toolCalls' && part.index > index ? { ...part, index: part.index - 1 } : part));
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

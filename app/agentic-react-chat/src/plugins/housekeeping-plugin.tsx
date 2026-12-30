import { c, e, m } from '@loyc/hydral/react';
import { Marked } from 'marked';
import React, { type ReactNode } from 'react';

import { SettingToggle } from '../components/SettingControls.js';
import {
    findClosestInTranscript, findInText, findInTranscript, type TranscriptMatch,
} from '../core/transcript-search.js';
import { FootnoteRef } from '../output/FootnoteRef.js';
import { makeReactiveState } from '../reactivity.js';
import type { SettingsStore } from '../store/settings-store.js';
import { chooseLanguage, getLanguage, t } from '../translation.js';
import { getTextOffsets, getTurnText } from '../turns.js';
import type {
    ChatTurn, TextDecoration, ToolPlugin, TranscriptDecorationContext, TranscriptDecorator,
} from '../types.js';
import { InfoTip } from '../widgets/InfoTip.js';
import {
    makeTriggerKinds, parseHousekeepingLines, splitEllipses, type EllipsisScope, type HousekeepingLine,
    type HousekeepingQuote,
} from './housekeeping-parser.js';
import {
    HOUSEKEEPING_PROMPT_COUNTS, HOUSEKEEPING_TRIGGERS, type HousekeepingKind, type HousekeepingTriggers,
} from './housekeeping-triggers.js';

/** Options of `makeHousekeepingPlugin`. */
export interface HousekeepingOptions {
    /** The trigger words, by language (default: `HOUSEKEEPING_TRIGGERS`). */
    triggers?: Readonly<Record<string, HousekeepingTriggers>>;
}

/** The setting (in `SettingsStore`) of whether housekeeping lines can mark the user's messages. */
export const HOUSEKEEPING_USER_TURNS_SETTING = 'housekeeping.userTurns';

/** What a quote of a housekeeping line found. */
interface QuoteResult {
    /** The turn of the line, and its index among the loaded turns. */
    turn: ChatTurn;
    turnIndex: number;
    line: HousekeepingLine;
    quote: HousekeepingQuote;
    /** Identifies the quote in its turn. */
    key: string;
    /** The ranges it marks: the text it quotes, or the closest text if the user chose that. */
    matches: TranscriptMatch[];
    /** The text most like the quote, if it wasn't found. */
    closest?: TranscriptMatch;
    isClosestChosen: boolean;
}

/** What the plugin found in a conversation's loaded turns. */
interface ThreadState {
    /** Updated in place so cached decoration callbacks use the currently mounted transcript. */
    context: TranscriptDecorationContext;
    firstTurnIndex: number;
    markUserTurns: boolean;
    /** The turns read so far; the last may have grown since. */
    readTurns: { id: string; text: string }[];
    /** The housekeeping lines of each turn, and the text they were read from. */
    lines: Map<string, { text: string; lines: HousekeepingLine[] }>;
    results: Map<string, QuoteResult>;
    /** The last decorations, kept while the results they're made from stay the same. */
    output?: { results: QuoteResult[]; hasEarlierTurns: boolean; decorations: Map<string, TextDecoration[]> };
}

/** A range that a quote marks. */
interface Mark {
    result: QuoteResult;
    match: TranscriptMatch;
    /** Which of the quote's matches it is. */
    index: number;
    id: string;
}

const MAX_THREADS = 8;
/** The marker of the footnote after a mark of each kind. */
const KIND_LABELS: Readonly<Record<HousekeepingKind, string>> = {
    outdated: '−', wrong: '✗', done: '✓', confirmed: '+', open: '!', reword: '✎',
};
const SENTENCE_END_RE = /[.!?。！？](?=[\s"'”’)\]*_`]|$)/g;
/** The start of a line that ends a paragraph: a blank line, a list item, a heading, a fence or a
 *  table row. */
const PARAGRAPH_BREAK_RE = /\r?\n(?=[ \t]*(?:\r?\n|$|(?:[-*+]|\d{1,3}[.)])[ \t]|#{1,6}[ \t]|```|~~~|\|))/g;
const scopeLexer = new Marked();
const BULLET_RE = /^[ \t]*(?:[-*+•]|\d{1,3}[.)])[ \t]+/;

/** Makes a plugin that lets the agent tidy its conversation for the user: a bulleted line like
 *  `- Outdated: "The cleanup fails...."` fades the earlier text it quotes, and others mark text
 *  done, correct or still open, or reword it (see `parseHousekeepingLines` and
 *  `HOUSEKEEPING_TRIGGERS`). Its system prompt fragment teaches the agent how, with the triggers
 *  of the UI's language.
 *
 *  Each mark gets a footnote that shows its line and scrolls to it; each quote in a line gets a
 *  button that scrolls to what it marks, or, if it wasn't found, an error tip that suggests the
 *  closest text and offers to ask the agent to try again. Marks are found anew from the turns, as
 *  earlier turns load, and kept only in memory. */
export function makeHousekeepingPlugin(options: HousekeepingOptions = {}): ToolPlugin & TranscriptDecorator {
    const triggers = options.triggers ?? HOUSEKEEPING_TRIGGERS;
    const triggerKinds = makeTriggerKinds(triggers);
    const threads = new Map<string, ThreadState>();
    /** The quotes whose closest text the user chose to mark, by thread id and quote key. */
    const chosen = makeReactiveState({ closest: new Set<string>() as ReadonlySet<string> });

    return {
        id: 'housekeeping',
        tools: [],
        systemPromptFragment: () => makeHousekeepingPrompt(getLanguage(), triggers),
        decorateTranscript,
        renderSettings: (settings: SettingsStore) => (
            <SettingToggle label={t('Housekeeping can mark your messages')}
                info={t('Whether the agent can mark your messages as done, outdated and so on.')}
                checked={settings.get(HOUSEKEEPING_USER_TURNS_SETTING, true)}
                onChange={checked => settings.set(HOUSEKEEPING_USER_TURNS_SETTING, checked)} />
        ),
    };

    function decorateTranscript(ctx: TranscriptDecorationContext): ReadonlyMap<string, readonly TextDecoration[]> {
        const state = getThreadState(ctx);
        const results: QuoteResult[] = [];
        ctx.turns.forEach((turn, turnIndex) => {
            const isLast = turnIndex === ctx.turns.length - 1;
            for (const line of readLines(state, turn, ctx.isStreaming && isLast)) {
                line.quotes.forEach((quote, quoteIndex) => {
                    results.push(findQuoted(ctx, state, turn, turnIndex, line, quote, quoteIndex));
                });
            }
        });
        const output = state.output;
        if (output && output.hasEarlierTurns === ctx.hasEarlierTurns && output.results.length === results.length
            && output.results.every((result, i) => result === results[i])) {
            return output.decorations;
        }
        const decorations = makeDecorations(state.context, results);
        state.output = { results, hasEarlierTurns: ctx.hasEarlierTurns, decorations };
        return decorations;
    }

    /** Gets the state of the conversation, starting over if earlier turns changed (as after a
     *  rewind or loading earlier turns) or the setting of marking user turns did. */
    function getThreadState(ctx: TranscriptDecorationContext): ThreadState {
        const markUserTurns = ctx.settings.get(HOUSEKEEPING_USER_TURNS_SETTING, true);
        let state = threads.get(ctx.threadId);
        threads.delete(ctx.threadId);
        if (!state || state.firstTurnIndex !== ctx.firstTurnIndex || state.markUserTurns !== markUserTurns
            || !isStillRead(state.readTurns, ctx.turns)) {
            state = {
                context: { ...ctx },
                firstTurnIndex: ctx.firstTurnIndex, markUserTurns, readTurns: [], lines: new Map(), results: new Map(),
            };
        }
        Object.assign(state.context, ctx);
        state.readTurns = ctx.turns.map(turn => ({ id: turn.id, text: getTurnText(turn) }));
        threads.set(ctx.threadId, state);
        for (const id of threads.keys()) {
            if (threads.size <= MAX_THREADS) {
                break;
            }
            threads.delete(id);
        }
        return state;
    }

    /** Gets the housekeeping lines of an assistant turn: only its finished lines while it's
     *  being written. */
    function readLines(state: ThreadState, turn: ChatTurn, isWriting: boolean): HousekeepingLine[] {
        if (turn.role !== 'assistant') {
            return [];
        }
        const written = getTurnText(turn);
        const text = isWriting ? written.slice(0, written.lastIndexOf('\n') + 1) : written;
        const cached = state.lines.get(turn.id);
        if (cached?.text === text) {
            return cached.lines;
        }
        const lines = parseHousekeepingLines(text, triggerKinds);
        state.lines.set(turn.id, { text, lines });
        return lines;
    }

    /** Finds what a quote marks, or else the closest text, reusing what was found before. */
    function findQuoted(
        ctx: TranscriptDecorationContext,
        state: ThreadState,
        turn: ChatTurn,
        turnIndex: number,
        line: HousekeepingLine,
        quote: HousekeepingQuote,
        quoteIndex: number,
    ): QuoteResult {
        const key = `${turn.id}:${line.start}:${quoteIndex}`;
        const isClosestChosen = chosen.closest.has(`${ctx.threadId}:${key}`);
        const cached = state.results.get(key);
        if (cached && cached.quote.text === quote.text && cached.quote.replacement === quote.replacement
            && cached.line.kind === line.kind && cached.line.trigger === line.trigger && cached.line.end === line.end
            && cached.quote.start === quote.start && cached.quote.end === quote.end
            && cached.isClosestChosen === isClosestChosen) {
            return cached;
        }
        const turns = ctx.turns;
        const options = {
            before: { turnIndex, offset: line.start },
            // A rewording would show the user words that they didn't write
            roles: quote.replacement !== undefined || !state.markUserTurns ? ['assistant' as const] : undefined,
            isExcluded: (target: ChatTurn, start: number, end: number) => (state.lines.get(target.id)?.lines ?? [])
                .some(other => other.start < end && other.end > start),
        };
        let matches = findRegions(turns, quote.text, options);
        const closest = matches.length > 0
            ? undefined
            : findClosestInTranscript(turns, quote.text.replace(/\.{3,}|…/g, ' '), options);
        if (closest && isClosestChosen) {
            matches = [closest];
        }
        const result: QuoteResult = { turn, turnIndex, line, quote, key, matches, closest, isClosestChosen };
        state.results.set(key, result);
        return result;
    }

    /** Makes the decorations: the marks, their footnotes, and the quotes' buttons or tips. */
    function makeDecorations(ctx: TranscriptDecorationContext, results: readonly QuoteResult[]) {
        const marksByTurn = new Map<string, Mark[]>();
        for (const result of results) {
            result.matches.forEach((match, index) => {
                const id = `hk:${result.key}:${index}`;
                const marks = marksByTurn.get(match.turnId) ?? [];
                marks.push({ result, match, index, id });
                marksByTurn.set(match.turnId, marks);
            });
        }
        const decorations = new Map<string, TextDecoration[]>();
        for (const [turnId, marks] of marksByTurn) {
            decorations.set(turnId, [
                ...makeKindDecorations(marks),
                ...marks.filter(mark => mark.result.quote.replacement !== undefined).map(mark => ({
                    start: mark.match.start,
                    end: mark.match.end,
                    className: 'arc-hk-replacement',
                    replacement: renderCodeSpans(mark.result.quote.replacement ?? ''),
                })),
                ...marks.map(mark => ({
                    id: mark.id,
                    start: mark.match.start,
                    end: mark.match.end,
                    after: renderFootnote(ctx, mark),
                })),
            ]);
        }
        for (const result of results) {
            const isMissing = result.matches.length === 0;
            const first = result.matches[0];
            const quoteDecoration: TextDecoration = {
                id: getQuoteId(result),
                start: result.quote.start,
                end: result.quote.end,
                className: isMissing ? 'arc-hk-quote arc-hk-missing' : 'arc-hk-quote',
                title: isMissing ? undefined : describeReveal(result),
                after: result.closest || isMissing ? renderMissingTip(ctx, result) : undefined,
                onClick: first && (() => ctx.reveal(first.turnId, `hk:${result.key}:0`)),
            };
            decorations.set(result.turn.id, [...decorations.get(result.turn.id) ?? [], quoteDecoration]);
        }
        return decorations;
    }

    function renderMissingTip(ctx: TranscriptDecorationContext, result: QuoteResult): ReactNode {
        const closest = result.closest;
        const closestText = closest && getTurnText(ctx.turns[closest.turnIndex]).slice(closest.start, closest.end);
        const chosenKey = `${ctx.threadId}:${result.key}`;
        return (
            <InfoTip variant="error">
                <c.FlexCol className="arc-hk-tip" gap={4}>
                    <m.Span>{ctx.hasEarlierTurns ? t('Not found in the loaded turns.') : t('Not found.')}</m.Span>
                    {closestText && <m.Span>{t('Closest: "{text}"', { text: closestText })}</m.Span>}
                    {closestText && (
                        <e.CheckBox className="arc-hk-tip-option" label={t('Mark closest instead')} labelAfter
                            value={{ get: () => result.isClosestChosen, set: toggleClosest }} />
                    )}
                    <c.FlexRow className="arc-hk-tip-buttons" gap={6}>
                        <m.Button className="arc-btn" onClick={() => ctx.send(closestText
                            ? t('(Housekeeping) I couldn\'t find "{quote}" in the conversation; the closest text is '
                                + '"{closest}". Please repeat that housekeeping line, quoting exactly.',
                            { quote: result.quote.text, closest: closestText })
                            : t('(Housekeeping) I couldn\'t find "{quote}" in the conversation. Please repeat that '
                                + 'housekeeping line, quoting exactly.', { quote: result.quote.text }))}>
                            {t('Ask agent to try again')}
                        </m.Button>
                        {ctx.hasEarlierTurns && (
                            <m.Button className="arc-btn" onClick={() => void ctx.loadEarlierTurns()}>
                                {t('Load earlier turns')}
                            </m.Button>
                        )}
                    </c.FlexRow>
                </c.FlexCol>
            </InfoTip>
        );

        function toggleClosest() {
            const next = new Set(chosen.closest);
            if (!next.delete(chosenKey)) {
                next.add(chosenKey);
            }
            chosen.closest = next;
        }
    }
}

/** Makes the system prompt fragment that teaches housekeeping lines, with the triggers of
 *  `language` (and English ones too, if it isn't English). */
export function makeHousekeepingPrompt(
    language: string,
    triggers: Readonly<Record<string, HousekeepingTriggers>> = HOUSEKEEPING_TRIGGERS,
): string {
    const own = triggers[chooseLanguage([language], Object.keys(triggers)) ?? 'en'] ?? triggers.en;
    const english = triggers.en;
    return [
        'Housekeeping: you can mark earlier text (yours or the user\'s) so that the user sees what still matters.'
            + ' Write a bulleted line: a trigger, a colon, then quotes that repeat the earlier text exactly, e.g.',
        '- Outdated: "The `cleanup` fails to trigger when...." (fixed in `a1b2c3`)',
        '- Done: Pretty buttons^["I will make tasteful styled buttons"] in `file.tsx`',
        '- Waiting on you: footer colors ("Should we use the blue or purple style...")',
        '- Reword: "the baked panel lands itself" => "the panel manager shows panels marked `isLanded`"',
        `Triggers: ${describeTriggers(own)}.`,
        ...own !== english && english
            ? [`If the conversation is in English, use these instead: ${describeTriggers(english)}.`]
            : [],
        'Quote with "...", \'...\', ("...") or ^["..."]; double a quote mark to include it. Separate quotes with'
            + ' commas. A quote ending in ... reaches the end of the sentence, .... the paragraph, and ..... the'
            + ' list, table or text block; dots in the middle skip text within that scope. Text around a quote is'
            + ' shown as context. A quote that isn\'t found marks nothing.',
    ].join('\n');

    function describeTriggers(words: HousekeepingTriggers): string {
        return [
            `${list('outdated')} (fade the text)`,
            `${list('wrong')} (strike it out)`,
            `${list('done')} (mark it finished)`,
            `${list('confirmed')} (mark it correct)`,
            `${list('open')} (highlight it)`,
            `${list('reword')} (show new text after =>)`,
        ].join('; ');

        function list(kind: HousekeepingKind): string {
            return words[kind].slice(0, HOUSEKEEPING_PROMPT_COUNTS[kind]).join(', ');
        }
    }
}

/** Whether the turns read before are still there, unchanged but for the last, which may have
 *  grown. */
function isStillRead(read: readonly { id: string; text: string }[], turns: readonly ChatTurn[]): boolean {
    return read.length <= turns.length && read.every((turn, i) => turn.id === turns[i].id
        && (i === read.length - 1 ? getTurnText(turns[i]).startsWith(turn.text) : getTurnText(turns[i]) === turn.text));
}

/** Finds the ranges that `quote` marks: its text, with each ellipsis standing for text within
 *  its scope, or else the whole quote if it is in the text literally. Its first fragment is
 *  matched loosely only if no exact match of it leads to the rest. */
function findRegions(
    turns: readonly ChatTurn[],
    quote: string,
    options: Parameters<typeof findInTranscript>[2] & { before: { turnIndex: number; offset: number } },
): TranscriptMatch[] {
    const split = splitEllipses(quote);
    if (split.fragments.length > 1 || split.tail) {
        const literal = findInTranscript(turns, quote, { ...options, matching: 'exact' });
        if (literal.length > 0) {
            return literal;
        }
    }
    const exact = findInTranscript(turns, split.fragments[0], { ...options, matching: 'exact' }).flatMap(extend);
    return exact.length > 0
        ? exact
        : findInTranscript(turns, split.fragments[0], { ...options, matching: 'loose' }).flatMap(extend);

    /** Extends a match of the first fragment over the others and the tail, if they're there. */
    function extend(match: TranscriptMatch): TranscriptMatch[] {
        const turn = turns[match.turnIndex];
        const limit = match.turnIndex === options.before.turnIndex ? options.before.offset : getTurnText(turn).length;
        let end: number | undefined = match.end;
        for (let i = 1; i < split.fragments.length && end !== undefined; i++) {
            const scopeEnd = Math.min(limit, findScopeEnd(turn, end, split.gaps[i - 1]));
            end = findInText(getTurnText(turn), split.fragments[i], end, scopeEnd)?.end;
        }
        if (end === undefined) {
            return [];
        }
        end = split.tail ? Math.max(end, Math.min(limit, findScopeEnd(turn, end, split.tail))) : end;
        return options.isExcluded?.(turn, match.start, end) ? [] : [{ ...match, end }];
    }
}

/** Finds where the scope of an ellipsis at `from` in a turn's text ends: its sentence, its
 *  paragraph (or list item, table row or heading), or its block (its list, table or code block,
 *  or else its text up to the next tool call). */
function findScopeEnd(turn: ChatTurn, from: number, scope: EllipsisScope): number {
    const text = getTurnText(turn);
    const segmentEnd = findSegmentEnd(turn, from);
    const paragraphEnd = findParagraphEnd(text, from, segmentEnd);
    let end = paragraphEnd;
    if (scope === 'sentence') {
        SENTENCE_END_RE.lastIndex = from;
        const sentenceEnd = SENTENCE_END_RE.exec(text);
        end = sentenceEnd && sentenceEnd.index < paragraphEnd ? sentenceEnd.index + 1 : paragraphEnd;
    } else if (scope === 'block') {
        end = findBlockEnd(text, from, segmentEnd);
    }
    while (end > from && /\s/.test(text[end - 1])) {
        end--;
    }
    return end;
}

/** Finds the end of the text of a turn that contains `from`, which ends at a tool call. */
function findSegmentEnd(turn: ChatTurn, from: number): number {
    const offsets = getTextOffsets(turn.parts);
    const ends = turn.parts.flatMap((part, i) => (part.kind === 'text' ? offsets[i] + part.text.length : []));
    return ends.find(end => from <= end) ?? getTurnText(turn).length;
}

function findParagraphEnd(text: string, from: number, limit: number): number {
    const lineStart = text.lastIndexOf('\n', from - 1) + 1;
    if (/^[ \t]*(?:\||#)/.test(text.slice(lineStart, from + 1))) {
        const lineEnd = text.indexOf('\n', from);
        return Math.min(limit, lineEnd < 0 ? text.length : lineEnd);
    }
    PARAGRAPH_BREAK_RE.lastIndex = from;
    const next = PARAGRAPH_BREAK_RE.exec(text);
    return Math.min(limit, next ? next.index : text.length);
}

/** Finds the end of the list, table or code block that contains `from`, or else `limit`. */
function findBlockEnd(text: string, from: number, limit: number): number {
    const raw = text.slice(0, limit);
    const source = raw.replace(/\r\n?/g, '\n');
    const localFrom = text.slice(0, from).replace(/\r\n?/g, '\n').length;
    let offset = 0;
    for (const token of scopeLexer.lexer(source)) {
        offset += token.raw.length;
        if (localFrom <= offset && ['list', 'table', 'code'].includes(token.type)) {
            let end = offset;
            for (const match of raw.matchAll(/\r\n/g)) {
                if (match.index >= end) {
                    break;
                }
                end++;
            }
            return end;
        }
        if (localFrom < offset) {
            break;
        }
    }
    return limit;
}

/** Makes the decorations that show the kinds of the marks, where the later marks win. */
function makeKindDecorations(marks: readonly Mark[]): TextDecoration[] {
    const cuts = [...new Set(marks.flatMap(mark => [mark.match.start, mark.match.end]))].sort((a, b) => a - b);
    const decorations: TextDecoration[] = [];
    for (let i = 0; i + 1 < cuts.length; i++) {
        const [start, end] = [cuts[i], cuts[i + 1]];
        const winner = marks.findLast(mark => mark.match.start < end && mark.match.end > start);
        if (!winner) {
            continue;
        }
        const className = `arc-hk arc-hk-${winner.result.line.kind}`;
        const previous = decorations.at(-1);
        if (previous?.end === start && previous.className === className) {
            decorations[decorations.length - 1] = { ...previous, end };
        } else {
            decorations.push({ start, end, className, title: winner.result.line.trigger });
        }
    }
    return decorations;
}

function renderFootnote(ctx: TranscriptDecorationContext, mark: Mark): ReactNode {
    const { result, match, index } = mark;
    const lineText = getTurnText(result.turn).slice(result.line.start, result.line.end).replace(BULLET_RE, '').trim();
    const count = result.matches.length;
    const original = getTurnText(ctx.turns[match.turnIndex]).slice(match.start, match.end);
    return (
        <FootnoteRef label={KIND_LABELS[result.line.kind]}
            onClick={() => ctx.reveal(result.turn.id, getQuoteId(result))}
            renderNote={() => (
                <c.FlexCol className="arc-hk-note" gap={4}>
                    <m.Span>{lineText}</m.Span>
                    {count > 1 && <m.Span>{t('Match {n} of {count}', { n: index + 1, count })}</m.Span>}
                    {result.quote.replacement !== undefined && (
                        <m.Span>{t('Originally: "{text}"', { text: original })}</m.Span>
                    )}
                    {result.isClosestChosen && <m.Span>{t('The closest text to what was quoted')}</m.Span>}
                </c.FlexCol>
            )} />
    );
}

function describeReveal(result: QuoteResult): string {
    const label = t('Click to show the marked text');
    return result.matches.length > 1 ? t('{label} ({n} places)', { label, n: result.matches.length }) : label;
}

function getQuoteId(result: QuoteResult): string {
    return `hk-quote:${result.key}`;
}

/** Draws `text` with its `code spans`. */
function renderCodeSpans(text: string): ReactNode {
    return text.split(/(`[^`]+`)/).map((piece, i) => (
        piece.startsWith('`') && piece.endsWith('`') && piece.length > 1
            ? <m.Span key={i} class="code" className="arc-codespan">{piece.slice(1, -1)}</m.Span>
            : piece
    ));
}

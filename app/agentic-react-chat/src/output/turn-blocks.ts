import type {
    ChatTurn, HtmlFileLink, InlineHtmlBlock, QuestionRecord, ThreadAnnotations, ToolCallRecord, TurnPart,
} from '../types.js';
import type { Block } from '../widgets/BlockList.js';
import { measureTextSize, sumHiddenSizes, type HiddenSize } from './BlockGutter.js';
import { measureToolSize } from './ToolCallCard.js';
import { findWorkGroups } from './work-groups.js';

/** The fields of a kind of block that has none of its own. */
type NoFields = Record<never, never>;

/** What all blocks of a turn have. */
export interface TurnBlockBase extends Block {
    turn: ChatTurn;
    /** Index of `turn` among the turns decomposed together. */
    turnIndex: number;
}

/** The fields of each kind of `TurnBlock`, by kind. Apps add kinds of their own, e.g. for a
 *  nested conversation, by augmenting this interface:
 *
 *      declare module 'agentic-react-chat/output/turn-blocks.js' {
 *          interface TurnBlockKinds { nested: { threadId: string; children: TurnBlock[] } }
 *      }
 *
 *  A group whose expansion should be saved has an `annotationKey` (see `ThreadTranscript`). */
export interface TurnBlockKinds {
    user: NoFields;
    /** Marks where the user switched models: `from` and `to` name them. */
    handoff: { from: string; to: string };
    /** A message from the harness, e.g. that a background subagent finished. */
    'harness-notice': NoFields;
    reasoning: {
        text: string;
        /** Key of the block's `BlockAnnotation`, within the turn. */
        annotationKey: string;
        /** Whether the model is thinking it now. */
        isThinking: boolean;
    };
    markdown: {
        text: string;
        /** Prefix of the keys of its paragraphs' annotations. */
        keyPrefix: string;
        isStreaming: boolean;
    };
    tool: { call: ToolCallRecord };
    question: { question: QuestionRecord };
    'html-link': { link: HtmlFileLink };
    'inline-html': { html: InlineHtmlBlock };
    /** A "Worked for..." group of reasoning, tool calls and short paragraphs (its children). */
    work: {
        /** How long the work took, if known. */
        ms?: number;
        /** The size of what the group hides while collapsed. */
        hiddenSize: HiddenSize;
        annotationKey: string;
        children: TurnBlock[];
    };
    /** The turn's non-fatal notice (`ChatTurn.notice`). */
    notice: NoFields;
    error: { canRetry: boolean };
    /** Ends an assistant turn: its time, token counts and output plugins' extras. */
    'turn-end': NoFields;
}

/** A block of a conversation's transcript, made from a turn by `decomposeTurn` (or by an app's
 *  own decomposition, with kinds added to `TurnBlockKinds`). */
export type TurnBlock = {
    [K in keyof TurnBlockKinds]: TurnBlockBase & { kind: K } & TurnBlockKinds[K];
}[keyof TurnBlockKinds];

/** What `decomposeTurn` needs to know besides the turn. */
export interface TurnDecompositionContext {
    /** All turns being decomposed, in order. */
    turns: readonly ChatTurn[];
    /** Whether the last turn is still being written. */
    isStreaming: boolean;
    /** Whether a failed last turn can be retried. */
    canRetry: boolean;
    /** The annotations that decide which "Worked for..." groups are expanded. */
    annotations: ThreadAnnotations;
    /** Names the model of `turn`, prefixed by its harness's name if `withHarness`. */
    describeModel(turn: ChatTurn, withHarness: boolean): string;
}

/** Decomposes `turns` into the blocks of a transcript (see `decomposeTurn`). */
export function decomposeTurns(context: TurnDecompositionContext): TurnBlock[] {
    return context.turns.flatMap((turn, index) => decomposeTurn(turn, index, context));
}

/** Decomposes the turn `turns[index]` into blocks: a user's message (after a handoff divider if
 *  the model changed), a harness notice, or an assistant's parts in order (reasoning, Markdown,
 *  tool calls, questions, HTML), runs of work grouped under "Worked for...", then its notice,
 *  error and end. The first block of the turn has the class `arc-turn-start`. */
export function decomposeTurn(turn: ChatTurn, index: number, context: TurnDecompositionContext): TurnBlock[] {
    const base = { turn, turnIndex: index };
    const blocks = decomposeCore();
    if (blocks[0]) {
        blocks[0] = { ...blocks[0], className: 'arc-turn-start' };
    }
    return blocks;

    function decomposeCore(): TurnBlock[] {
        if (turn.sender === 'harness') {
            return [{ ...base, key: turn.id, kind: 'harness-notice' }];
        }
        if (turn.role === 'user') {
            const previous = context.turns.slice(0, index).findLast(item => item.role === 'user');
            const isHandoff = previous?.harness && turn.harness
                && (previous.harness !== turn.harness || previous.model !== turn.model);
            const withHarness = previous?.harness !== turn.harness;
            const user: TurnBlock = { ...base, key: turn.id, kind: 'user' };
            return previous && isHandoff ? [{
                ...base,
                key: `${turn.id}:handoff`,
                kind: 'handoff',
                from: context.describeModel(previous, withHarness),
                to: context.describeModel(turn, withHarness),
            }, user] : [user];
        }
        return decomposeAssistantTurn();
    }

    function decomposeAssistantTurn(): TurnBlock[] {
        const isLast = index === context.turns.length - 1;
        const isStreaming = context.isStreaming && isLast;
        const parts = turn.parts ?? getLegacyParts(turn);
        const groups = findWorkGroups(turn, parts, isStreaming);
        const blocks: TurnBlock[] = [];
        for (let i = 0; i < parts.length; i++) {
            const group = groups.find(item => item.start === i);
            if (group) {
                const indexes = Array.from({ length: group.end - group.start }, (_, j) => group.start + j);
                const children = indexes.flatMap(j => decomposePart(parts[j], j));
                const annotationKey = `work:${group.start}`;
                const isMemberExpanded = children.some(child => {
                    const memberKey = getTurnBlockAnnotationKey(child)
                        ?? (child.kind === 'markdown' ? `${child.keyPrefix}b0` : undefined);
                    return memberKey !== undefined && getAnnotation(memberKey)?.collapsed === false;
                });
                const collapsed = getAnnotation(annotationKey)?.collapsed ?? !isMemberExpanded;
                blocks.push({
                    ...base,
                    key: `${turn.id}:${annotationKey}`,
                    kind: 'work',
                    ms: group.ms,
                    hiddenSize: sumHiddenSizes(indexes.map(j => getPartSize(parts[j]))),
                    annotationKey,
                    children,
                    isExpanded: !collapsed,
                });
                i = group.end - 1;
            } else {
                blocks.push(...decomposePart(parts[i], i));
            }
        }
        if (turn.notice) {
            blocks.push({ ...base, key: `${turn.id}:notice`, kind: 'notice' });
        }
        if (turn.error) {
            blocks.push({ ...base, key: `${turn.id}:error`, kind: 'error', canRetry: context.canRetry && isLast });
        }
        blocks.push({ ...base, key: `${turn.id}:end`, kind: 'turn-end' });
        return blocks;

        function decomposePart(part: TurnPart, i: number): TurnBlock[] {
            const key = `${turn.id}:${i}`;
            if (part.kind === 'reasoning') {
                const isThinking = isStreaming && turn.content.length === 0 && i === parts.length - 1;
                const text = turn.reasoning?.slice(part.start, part.end) ?? '';
                return [{ ...base, key, kind: 'reasoning', text, annotationKey: `reasoning:${i}`, isThinking }];
            }
            if (part.kind === 'content') {
                return [{
                    ...base,
                    key,
                    kind: 'markdown',
                    text: turn.content.slice(part.start, part.end),
                    keyPrefix: turn.parts && i ? `s${i}:` : '',
                    isStreaming: isStreaming && i === parts.length - 1,
                }];
            }
            if (part.kind === 'toolCalls') {
                const call = turn.toolCalls?.[part.index];
                return call ? [{ ...base, key: `${turn.id}:tool:${call.id}`, kind: 'tool', call }] : [];
            }
            if (part.kind === 'questions') {
                const question = turn.questions?.[part.index];
                return question ? [{ ...base, key: `${turn.id}:q:${question.id}`, kind: 'question', question }] : [];
            }
            if (part.kind === 'htmlLinks') {
                const link = turn.htmlLinks?.[part.index];
                return link ? [{ ...base, key: `${turn.id}:link:${link.id}`, kind: 'html-link', link }] : [];
            }
            if (part.kind !== 'inlineHtml') {
                return [];
            }
            const html = turn.inlineHtml?.[part.index];
            return html ? [{ ...base, key: `${turn.id}:html:${html.id}`, kind: 'inline-html', html }] : [];
        }

        function getPartSize(part: TurnPart): HiddenSize {
            if (part.kind === 'reasoning' || part.kind === 'content') {
                return measureTextSize(turn[part.kind]?.slice(part.start, part.end) ?? '');
            }
            const call = part.kind === 'toolCalls' ? turn.toolCalls?.[part.index] : undefined;
            return call ? measureToolSize(call) : { chars: 0, barChars: 0 };
        }
    }

    function getAnnotation(annotationKey: string) {
        return context.annotations.blocks[`${turn.id}:${annotationKey}`];
    }
}

/** Gets the annotation key of a block made by `decomposeTurn`, if it has one of its own. */
export function getTurnBlockAnnotationKey(block: TurnBlock): string | undefined {
    if (block.kind === 'reasoning' || block.kind === 'work') {
        return block.annotationKey;
    }
    return block.kind === 'tool' ? `tool:${block.call.id}` : undefined;
}

/** The parts of a turn saved before turns recorded their order. */
function getLegacyParts(turn: ChatTurn): TurnPart[] {
    const parts: TurnPart[] = [];
    if (turn.reasoning) {
        parts.push({ kind: 'reasoning', start: 0, end: turn.reasoning.length });
    }
    for (const kind of ['toolCalls', 'questions', 'htmlLinks', 'inlineHtml'] as const) {
        turn[kind]?.forEach((_, index) => parts.push({ kind, index }));
    }
    if (turn.content) {
        parts.push({ kind: 'content', start: 0, end: turn.content.length });
    }
    return parts;
}

import { getTextOffsets } from '../turns.js';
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
        /** Where `text` starts in the turn's text (`getTurnText`). */
        textStart: number;
        /** Prefix of the keys of its paragraphs' annotations. */
        keyPrefix: string;
        isStreaming: boolean;
    };
    tool: { call: ToolCallRecord };
    question: { question: QuestionRecord };
    /** Marks where the agent's context was replaced by a summary. */
    compaction: { summary?: string; isRunning?: boolean; annotationKey: string };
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

/** Makes a function like `decomposeTurns` that reuses the blocks of each turn whose inputs
 *  haven't changed since its last call, so that e.g. while the last turn streams, the transcript
 *  doesn't rebuild the blocks of the others, and their renderers get the same blocks. A turn's
 *  inputs are the turn object, its index, whether it's last (and so streaming or retryable), the
 *  user turn before it and the model names (for handoffs), and its annotations. Turns and
 *  annotations must be replaced when changed. A custom `decompose` (default: `decomposeTurn`)
 *  must depend only on these inputs. */
export function makeTurnsDecomposer(
    decompose: typeof decomposeTurn = decomposeTurn,
): (context: TurnDecompositionContext) => TurnBlock[] {
    let cache = new Map<string, { inputs: readonly unknown[]; blocks: TurnBlock[] }>();
    let annotations: ThreadAnnotations | undefined;
    let annotationsByTurn = new Map<string, string>();
    return context => {
        if (context.annotations !== annotations) {
            annotations = context.annotations;
            annotationsByTurn = summarizeAnnotations(context.annotations);
        }
        const next = new Map<string, { inputs: readonly unknown[]; blocks: TurnBlock[] }>();
        let previousUser: ChatTurn | undefined;
        const blocks = context.turns.flatMap((turn, index) => {
            const isLast = index === context.turns.length - 1;
            const handoff = turn.role === 'user' ? describeHandoff(turn, previousUser, context) : undefined;
            const inputs = [
                turn, index, isLast && context.isStreaming, isLast && context.canRetry, isLast,
                turn.role === 'user' ? previousUser : undefined, annotationsByTurn.get(turn.id),
                handoff?.from, handoff?.to,
            ];
            const cached = cache.get(turn.id);
            const turnBlocks = cached && cached.inputs.every((input, i) => input === inputs[i])
                ? cached.blocks
                : decompose(turn, index, context);
            next.set(turn.id, { inputs, blocks: turnBlocks });
            if (turn.role === 'user') {
                previousUser = turn;
            }
            return turnBlocks;
        });
        cache = next;
        return blocks;
    };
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
            const handoff = describeHandoff(turn, previous, context);
            const user: TurnBlock = { ...base, key: turn.id, kind: 'user' };
            return handoff ? [{
                ...base,
                key: `${turn.id}:handoff`,
                kind: 'handoff',
                ...handoff,
            }, user] : [user];
        }
        return decomposeAssistantTurn();
    }

    function decomposeAssistantTurn(): TurnBlock[] {
        const isLast = index === context.turns.length - 1;
        const isStreaming = context.isStreaming && isLast;
        const { parts } = turn;
        const offsets = getTextOffsets(parts);
        const groups = findWorkGroups(turn, isStreaming);
        const blocks: TurnBlock[] = [];
        for (let i = 0; i < parts.length; i++) {
            const group = groups.find(item => item.start === i);
            if (group) {
                const indexes = Array.from({ length: group.end - group.start }, (_, j) => group.start + j);
                const children = indexes.map(j => decomposePart(parts[j], j));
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
                blocks.push(decomposePart(parts[i], i));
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

        function decomposePart(part: TurnPart, i: number): TurnBlock {
            const key = `${turn.id}:${i}`;
            const isStreamed = isStreaming && i === parts.length - 1;
            switch (part.kind) {
                case 'text': {
                    const place = { textStart: offsets[i], keyPrefix: i ? `s${i}:` : '' };
                    return { ...base, key, kind: 'markdown', text: part.text, ...place, isStreaming: isStreamed };
                }
                case 'reasoning': {
                    const annotationKey = `reasoning:${i}`;
                    return { ...base, key, kind: 'reasoning', text: part.text, annotationKey, isThinking: isStreamed };
                }
                case 'tool':
                    return { ...base, key: `${turn.id}:tool:${part.call.id}`, kind: 'tool', call: part.call };
                case 'question': {
                    const { question } = part;
                    return { ...base, key: `${turn.id}:q:${question.id}`, kind: 'question', question };
                }
                case 'html-link':
                    return { ...base, key: `${turn.id}:link:${part.link.id}`, kind: 'html-link', link: part.link };
                case 'compaction':
                    return {
                        ...base, key, kind: 'compaction', summary: part.summary, isRunning: part.running,
                        annotationKey: `compaction:${i}`,
                    };
                case 'inline-html':
                    return { ...base, key: `${turn.id}:html:${part.html.id}`, kind: 'inline-html', html: part.html };
            }
        }
    }

    function getAnnotation(annotationKey: string) {
        return context.annotations.blocks[`${turn.id}:${annotationKey}`];
    }
}

/** Gets the annotation key of a block made by `decomposeTurn`, if it has one of its own. */
export function getTurnBlockAnnotationKey(block: TurnBlock): string | undefined {
    if (block.kind === 'reasoning' || block.kind === 'work' || block.kind === 'compaction') {
        return block.annotationKey;
    }
    return block.kind === 'tool' ? `tool:${block.call.id}` : undefined;
}

/** Summarizes the annotations of each turn as a string, so that changes are easy to spot. */
function summarizeAnnotations(annotations: ThreadAnnotations): Map<string, string> {
    const summaries = new Map<string, string>();
    for (const [key, annotation] of Object.entries(annotations.blocks)) {
        const summary = `${key}=${JSON.stringify(annotation)};`;
        // A key can belong to any colon-delimited prefix, including turns not loaded yet.
        for (let colon = key.indexOf(':'); colon >= 0; colon = key.indexOf(':', colon + 1)) {
            const turnId = key.slice(0, colon);
            summaries.set(turnId, `${summaries.get(turnId) ?? ''}${summary}`);
        }
    }
    return summaries;
}

/** Names both sides of a model switch between user turns, if there is one. */
function describeHandoff(
    turn: ChatTurn,
    previous: ChatTurn | undefined,
    context: TurnDecompositionContext,
): { from: string; to: string } | undefined {
    if (previous?.harness && turn.harness
        && (previous.harness !== turn.harness || previous.model !== turn.model)) {
        const withHarness = previous.harness !== turn.harness;
        return {
            from: context.describeModel(previous, withHarness),
            to: context.describeModel(turn, withHarness),
        };
    }
    return undefined;
}

function getPartSize(part: TurnPart): HiddenSize {
    if (part.kind === 'reasoning' || part.kind === 'text') {
        return measureTextSize(part.text);
    }
    return part.kind === 'tool' ? measureToolSize(part.call) : { chars: 0, barChars: 0 };
}

import React, { useMemo, useRef, type ReactNode } from 'react';

import { useChatConfig } from '../config.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { t } from '../i18n.js';
import { makeRepeatDetector } from '../output/repeat-detector.js';
import { decomposeTurns, type TurnBlock } from '../output/turn-blocks.js';
import { makeTurnPlugins, type PriorTurnEntry, type TurnRenderContext } from '../output/turn-renderers.js';
import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';
import type {
    ChatTurn, MarkdownRenderers, OutputPlugin, PartStyle, TextPostProcessor, ToolCallRecord, ToolPlugin,
} from '../types.js';
import { BlockList, type BlockPlugins } from '../widgets/BlockList.js';

/** Props for `ThreadTranscript`. */
export interface ThreadTranscriptProps extends PartStyle {
    /** The conversation to show; a subagent's is read-only. */
    thread: ThreadViewModel;
    /** Draws the blocks (default: `makeTurnPlugins()`), e.g. to replace or add renderers. */
    plugins?: BlockPlugins<TurnBlock, TurnRenderContext>;
    /** Turns the conversation's turns into blocks (default: `decomposeTurns`). */
    decompose?: typeof decomposeTurns;
    emptyState?: ReactNode;
    markdownRenderers?: MarkdownRenderers;
    outputPlugins?: readonly OutputPlugin[];
    postProcessors?: readonly TextPostProcessor[];
    enableRepeatDetector?: boolean;
    onClickPath?(path: string, line?: number): void;
    onClickSymbol?(symbol: string): void;
    /** Content before the transcript, e.g. a `ChatToolbar` that pins itself to the scroll area's top. */
    header?: ReactNode;
    /** Content pinned to the bottom of the scroll area (e.g. the `Composer`), sharing the
     *  transcript's margins so a scrollbar never overlaps it. */
    footer?: ReactNode;
}

const DEFAULT_PLUGINS = makeTurnPlugins();

/** A conversation's transcript: its turns decomposed into blocks (`decomposeTurns`) and drawn by
 *  plugins (`makeTurnPlugins`) in a `BlockList`, which loads earlier turns as the user scrolls up
 *  and follows the agent's output. */
export const ThreadTranscript = reactive(function ThreadTranscript(p: ThreadTranscriptProps) {
    const thread = p.thread;
    const vm = thread.vm;
    const config = useChatConfig();
    const priorCacheRef = useRef(new Map<string, readonly PriorTurnEntry[]>());
    const repeatDetector = useMemo(() => makeRepeatDetector(), []);
    const turns = thread.turns;
    const isReadOnly = thread.isSubagent;
    const isStreaming = isReadOnly ? thread.meta?.agent?.status === 'running' : thread.isBusy;

    const postProcessors = useMemo(
        () => (p.enableRepeatDetector === false ? p.postProcessors : [repeatDetector, ...p.postProcessors ?? []]),
        [repeatDetector, p.enableRepeatDetector, p.postProcessors],
    );
    const outputPlugins = useMemo(
        () => [...config.outputPlugins ?? [], ...p.outputPlugins ?? []],
        [config.outputPlugins, p.outputPlugins],
    );
    const toolRenderers = useMemo(() => findToolRenderers(vm.plugins), [vm.plugins]);
    const priorTurns = useMemo(() => findStablePriorTurns(turns, priorCacheRef.current), [turns]);

    const blocks = (p.decompose ?? decomposeTurns)({
        turns,
        isStreaming,
        canRetry: !isReadOnly && !isStreaming,
        annotations: thread.annotations,
        describeModel,
    });
    const basePlugins = p.plugins ?? DEFAULT_PLUGINS;
    const lastIndex = turns.length - 1;
    const plugins = useMemo<BlockPlugins<TurnBlock, TurnRenderContext>>(() => ({
        ...basePlugins,
        // The last turn always renders, as it changes while the agent works
        estimateHeight: block => (block.turnIndex === lastIndex ? false : basePlugins.estimateHeight?.(block) ?? 40),
    }), [basePlugins, lastIndex]);

    const onClickPath = p.onClickPath;
    const handleClickPath = useMemo(() => onClickPath && ((raw: string) => {
        const { path, line } = parsePathWithLine(raw);
        onClickPath(path, line);
    }), [onClickPath]);
    const context: TurnRenderContext = {
        thread,
        isReadOnly,
        priorTurns,
        markdownRenderers: p.markdownRenderers,
        postProcessors,
        outputPlugins,
        toolRenderers,
        rewindIcon: config.icons.rewind,
        onClickPath: handleClickPath,
        onClickSymbol: p.onClickSymbol,
    };

    return (
        <BlockList<TurnBlock, TurnRenderContext>
            className={cx('arc-message-list', p.className)}
            style={p.style}
            blocks={blocks}
            plugins={plugins}
            context={context}
            onToggleExpanded={(block, expanded) => {
                // Groups with an annotation key keep their state in the annotations; the list
                // remembers that of others
                if (!('annotationKey' in block) || typeof block.annotationKey !== 'string') {
                    return false;
                }
                thread.setBlockAnnotation(block.turn.id, block.annotationKey, { collapsed: !expanded });
            }}
            header={p.header}
            footer={p.footer}
            emptyState={<div className="arc-empty-state">{p.emptyState ?? t('Start a conversation')}</div>}
            hasEarlier={thread.hasEarlierTurns}
            onLoadEarlier={() => thread.loadEarlierTurns()}
            loadEarlierLabel={t('Load earlier turns')}
            scrollResetKey={thread.id}
        />
    );

    /** Names the model of `turn`, prefixed by its harness's name if `withHarness`. */
    function describeModel(turn: ChatTurn, withHarness: boolean): string {
        const harness = vm.models.harnesses.find(item => item.id === turn.harness);
        const model = vm.models.findModelInfo(turn.harness ?? '', turn.model);
        const modelName = model?.name ?? turn.model;
        return withHarness || !modelName
            ? [harness?.name ?? turn.harness, modelName].filter(Boolean).join(' · ')
            : modelName;
    }
});

const PATH_LINE_RE = /^(.*?):(\d+)(?::\d+)?$/;

function parsePathWithLine(rawPath: string): { path: string; line?: number } {
    const match = PATH_LINE_RE.exec(rawPath);
    if (!match || !match[1]) {
        return { path: rawPath };
    }
    const line = Number.parseInt(match[2], 10);
    return Number.isFinite(line) ? { path: match[1], line } : { path: rawPath };
}

function findToolRenderers(plugins: readonly ToolPlugin[]): Map<string, (record: ToolCallRecord) => ReactNode> {
    const map = new Map<string, (record: ToolCallRecord) => ReactNode>();
    for (const plugin of plugins) {
        for (const tool of plugin.tools) {
            if (tool.renderCard) {
                map.set(tool.name, tool.renderCard);
            }
        }
    }
    return map;
}

/** Finds each assistant turn's earlier assistant turns, reusing the cached list of a turn whose
 *  earlier turns didn't change, so that its `MarkdownView` needn't render again. */
function findStablePriorTurns(
    turns: readonly ChatTurn[],
    cache: Map<string, readonly PriorTurnEntry[]>,
): Map<string, readonly PriorTurnEntry[]> {
    const next = new Map<string, readonly PriorTurnEntry[]>();
    const accumulated: PriorTurnEntry[] = [];
    for (let i = 0; i < turns.length; i++) {
        const turn = turns[i];
        if (turn.role !== 'assistant') {
            continue;
        }
        const previous = cache.get(turn.id);
        next.set(turn.id, previous && isSamePriorList(previous, accumulated) ? previous : [...accumulated]);
        accumulated.push({ id: turn.id, index: i, content: turn.content });
    }
    cache.clear();
    for (const [key, value] of next) {
        cache.set(key, value);
    }
    return next;
}

function isSamePriorList(a: readonly PriorTurnEntry[], b: readonly PriorTurnEntry[]): boolean {
    return a.length === b.length
        && a.every((entry, i) => entry.id === b[i].id && entry.index === b[i].index && entry.content === b[i].content);
}

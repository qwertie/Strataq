import { c } from '@loyc/hydral/react';
import React, { useEffect, useMemo, useRef, type ReactNode } from 'react';

import { Slot, useChatConfig } from '../config.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { DECORATION_AFTER_CLASS } from '../output/MarkdownView.js';
import { makeRepeatDetector } from '../output/repeat-detector.js';
import { makeTurnsDecomposer, type decomposeTurn, type TurnBlock } from '../output/turn-blocks.js';
import { makeTurnPlugins, type TurnRenderContext } from '../output/turn-renderers.js';
import { reactive } from '../reactivity.js';
import { highlightSelectionMatches } from '../selection.js';
import type { SettingsStore } from '../store/settings-store.js';
import { cx } from '../styles.js';
import { t } from '../translation.js';
import type {
    ChatTurn, MarkdownRenderers, OutputPlugin, PartStyle, TextDecoration, ThreadDamage, ToolCallRecord,
    ToolPlugin, TranscriptDecorationContext, TranscriptDecorator,
} from '../types.js';
import { BlockList, type BlockListHandle, type BlockPlugins } from '../widgets/BlockList.js';

/** Props for `ThreadTranscript`. */
export interface ThreadTranscriptProps extends PartStyle {
    /** The conversation to show; a subagent's is read-only. */
    thread: ThreadViewModel;
    /** Draws the blocks (default: `makeTurnPlugins()`), e.g. to replace or add renderers. */
    plugins?: BlockPlugins<TurnBlock, TurnRenderContext>;
    /** Turns each of the conversation's turns into blocks (default: `decomposeTurn`); the blocks
     *  of a turn are kept while it doesn't change (`makeTurnsDecomposer`). */
    decomposeTurn?: typeof decomposeTurn;
    emptyState?: ReactNode;
    markdownRenderers?: MarkdownRenderers;
    outputPlugins?: readonly OutputPlugin[];
    /** Decorate the text of the turns, besides the `ChatConfig.decorators`, the conversation's
     *  plugins that do (`ToolPlugin.decorateTranscript`) and the repeat detector. */
    decorators?: readonly TranscriptDecorator[];
    /** Whether to mark text repeated from earlier turns (`makeRepeatDetector`; default: true). */
    enableRepeatDetector?: boolean;
    /** Whether to highlight, wherever it occurs in the transcript, the text selected anywhere in
     *  the page, e.g. in the prompt (`highlightSelectionMatches`; default: true). The setting
     *  `SELECTION_HIGHLIGHT_SETTING` chooses how, or turns it off. */
    enableSelectionHighlights?: boolean;
    onClickPath?(path: string, line?: number): void;
    onClickSymbol?(symbol: string): void;
    /** Content before the transcript, e.g. a `ChatToolbar` that pins itself to the scroll area's top. */
    header?: ReactNode;
    /** Content pinned to the bottom of the scroll area (e.g. the `PromptArea`), sharing the
     *  transcript's margins so a scrollbar never overlaps it. */
    footer?: ReactNode;
    /** Shows only the turns for which it returns true (default: all), e.g. one turn at a time in a
     *  wizard. `index` is the turn's index in the conversation (`ThreadViewModel.firstTurnIndex`
     *  plus its index in `turns`). Decorators still see every loaded turn. */
    turnFilter?(turn: ChatTurn, index: number): boolean;
}

const DEFAULT_PLUGINS = makeTurnPlugins();

/** A conversation's transcript: its turns decomposed into blocks (`decomposeTurn`) and drawn by
 *  plugins (`makeTurnPlugins`) in a `BlockList`, which loads earlier turns as the user scrolls up
 *  and follows the agent's output. */
export const ThreadTranscript = reactive(function ThreadTranscript(p: ThreadTranscriptProps) {
    const thread = p.thread;
    const vm = thread.vm;
    const config = useChatConfig();
    const listRef = useRef<BlockListHandle>(null);
    // What `reveal` finds the decoration in, as decorations keep the `reveal` they were made with
    const shownRef = useRef<{ decorations: ReadonlyMap<string, readonly TextDecoration[]>; blocks: TurnBlock[] }>(
        undefined);
    const repeatDetector = useMemo(() => makeRepeatDetector(), []);
    const decomposeTurns = useMemo(() => makeTurnsDecomposer(p.decomposeTurn), [p.decomposeTurn]);
    const selectionMatching = p.enableSelectionHighlights === false ? 'off' : getSelectionHighlightMode(vm.settings);
    // Highlights only in what the list has drawn (not offscreen blocks, nor reasoning and tool
    // output in collapsed groups), so a search takes little time however long the conversation is
    useEffect(() => {
        const element = listRef.current?.getElement();
        return element && selectionMatching !== 'off'
            ? highlightSelectionMatches(element, {
                name: SELECTION_HIGHLIGHT_NAME,
                matching: selectionMatching,
                scope: '.arc-list-block',
                skip: SELECTION_SKIPPED,
            })
            : undefined;
    }, [selectionMatching]);
    const turns = thread.turns;
    const isReadOnly = thread.isSubagent;
    const isStreaming = isReadOnly ? thread.meta?.agent?.status === 'running' : thread.isBusy;

    const decorators = useMemo<readonly Pick<ToolPlugin, 'decorateTranscript'>[]>(() => [
        ...(p.enableRepeatDetector === false ? [] : [repeatDetector]),
        ...config.decorators ?? [],
        ...p.decorators ?? [],
        ...vm.plugins,
    ], [repeatDetector, p.enableRepeatDetector, config.decorators, p.decorators, vm.plugins]);
    const outputPlugins = useMemo(
        () => [...config.outputPlugins ?? [], ...p.outputPlugins ?? []],
        [config.outputPlugins, p.outputPlugins],
    );
    const toolRenderers = useMemo(() => findToolRenderers(vm.plugins), [vm.plugins]);
    const decorations = decorateTurns(decorators, {
        threadId: thread.id,
        turns,
        firstTurnIndex: thread.firstTurnIndex,
        hasEarlierTurns: thread.hasEarlierTurns,
        isStreaming,
        settings: vm.settings,
        reveal,
        loadEarlierTurns: () => thread.loadEarlierTurns(),
        send: text => void thread.send(text),
    });

    const turnFilter = p.turnFilter;
    const shownTurns = turnFilter ? turns.filter((turn, i) => turnFilter(turn, thread.firstTurnIndex + i)) : turns;
    // Streaming and retrying concern the last turn, so they don't apply to a filter that hides it
    const showsLastTurn = shownTurns.at(-1) === turns.at(-1);
    const blocks = decomposeTurns({
        turns: shownTurns,
        isStreaming: isStreaming && showsLastTurn,
        canRetry: !isReadOnly && !isStreaming && showsLastTurn,
        annotations: thread.annotations,
        describeModel,
    });
    shownRef.current = { decorations, blocks };
    const basePlugins = p.plugins ?? DEFAULT_PLUGINS;
    const lastIndex = shownTurns.length - 1;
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
        decorations,
        markdownRenderers: p.markdownRenderers,
        outputPlugins,
        toolRenderers,
        rewindIcon: config.icons.rewind,
        onClickPath: handleClickPath,
        onClickSymbol: p.onClickSymbol,
    };

    return <>
        {thread.damage && <DamageNotice damage={thread.damage} />}
        <BlockList<TurnBlock, TurnRenderContext>
            handleRef={listRef}
            className={cx('arc-thread-transcript', p.className)}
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
            header={<>{p.header}<Slot name="transcript.top" context={{ thread }} /></>}
            footer={<><Slot name="transcript.bottom" context={{ thread }} />{p.footer}</>}
            emptyState={(
                <>
                    <c.Div className="arc-empty-state">{p.emptyState ?? t('Start a conversation')}</c.Div>
                    <Slot name="transcript.empty" context={{ thread }} />
                </>
            )}
            hasEarlier={thread.hasEarlierTurns}
            onLoadEarlier={() => thread.loadEarlierTurns()}
            loadEarlierLabel={t('Load earlier turns')}
            scrollResetKey={thread.id}
        />
    </>;

    /** Scrolls to the decoration `decorationId` of turn `turnId` and flashes it. */
    function reveal(turnId: string, decorationId: string) {
        const shown = shownRef.current;
        const deco = shown?.decorations.get(turnId)?.find(item => item.id === decorationId);
        const block = shown && deco && findDecoratedBlock(shown.blocks, turnId, deco.start);
        if (block) {
            listRef.current?.scrollToBlock(block.key, element => {
                const target = Array.from(element.querySelectorAll<HTMLElement>('[data-decoration-id]'))
                    .find(item => item.dataset.decorationId === decorationId);
                if (target) {
                    target.classList.add('arc-decoration-flash');
                    setTimeout(() => target.classList.remove('arc-decoration-flash'), FLASH_MS);
                }
                return target;
            });
        }
    }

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

/** The setting (in `SettingsStore`) of how `ThreadTranscript` finds the selected text: `'loose'`
 *  (the default), `'exact'` or `'off'` (see `SelectionHighlightMode`). */
export const SELECTION_HIGHLIGHT_SETTING = 'selectionHighlight';

/** How `ThreadTranscript` finds the text selected in the page to highlight it: loosely (ignoring
 *  case, spacing and Markdown markers), exactly, or not at all. */
export type SelectionHighlightMode = 'loose' | 'exact' | 'off';

/** Gets `SELECTION_HIGHLIGHT_SETTING`. */
export function getSelectionHighlightMode(settings: SettingsStore): SelectionHighlightMode {
    const mode = settings.get(SELECTION_HIGHLIGHT_SETTING, 'loose');
    return mode === 'exact' || mode === 'off' ? mode : 'loose';
}

/** The name of the highlight of the selected text, styled by `::highlight(arc-selection-match)`. */
const SELECTION_HIGHLIGHT_NAME = 'arc-selection-match';
/** The elements to leave out of the text when searching for the selected text: buttons, footnote
 *  markers and what decorations draw after their text. */
const SELECTION_SKIPPED = `button, .arc-footnote-ref, .${DECORATION_AFTER_CLASS}`;
const PATH_LINE_RE = /^(.*?):(\d+)(?::\d+)?$/;
const FLASH_MS = 1500;
const NO_DECORATIONS = new Map<string, readonly TextDecoration[]>();

/** Tells what is wrong with a conversation's files. It's outside the list, as that opens scrolled to
 *  its end. */
function DamageNotice({ damage: { folder, problems } }: { damage: ThreadDamage }) {
    return (
        <c.Div className="arc-error arc-damage-notice" role="alert">
            <c.Div>
                {folder === undefined
                    ? t("This conversation can't be loaded:")
                    : t("Some of this conversation can't be read. What is wrong in {folder}:", { folder })}
            </c.Div>
            {problems.map(problem => <c.Div key={problem}>{`• ${problem}`}</c.Div>)}
        </c.Div>
    );
}

/** Gets the decorations of each turn from all `decorators`, in order. */
function decorateTurns(
    decorators: readonly Pick<ToolPlugin, 'decorateTranscript'>[],
    ctx: TranscriptDecorationContext,
): ReadonlyMap<string, readonly TextDecoration[]> {
    if (decorators.length === 0) {
        return NO_DECORATIONS;
    }
    const merged = new Map<string, readonly TextDecoration[]>();
    for (const decorator of decorators) {
        for (const [turnId, decorations] of decorator.decorateTranscript?.(ctx) ?? NO_DECORATIONS) {
            const earlier = merged.get(turnId);
            merged.set(turnId, earlier ? [...earlier, ...decorations] : decorations);
        }
    }
    return merged;
}

/** Finds the block that shows offset `start` of the text of turn `turnId`, in any group. */
function findDecoratedBlock(blocks: readonly TurnBlock[], turnId: string, start: number): TurnBlock | undefined {
    for (const block of blocks) {
        if (block.turn.id === turnId && (block.kind === 'user' || (block.kind === 'markdown'
            && start >= block.textStart && start < block.textStart + block.text.length))) {
            return block;
        }
        const found = block.kind === 'work' ? findDecoratedBlock(block.children, turnId, start) : undefined;
        if (found) {
            return found;
        }
    }
    return undefined;
}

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

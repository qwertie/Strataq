import { c, m } from '@loyc/hydral/react';
import type {} from '@loyc/hydral-html';
import React, { type ReactNode } from 'react';

import { Slot } from '../config.js';
import { makeHtmlPane } from '../core/panes.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { t } from '../translation.js';
import { getTurnText } from '../turns.js';
import type {
    BlockAnnotation, ChatTurn, HtmlFileLink, ImageAttachment, MarginNote, MarkdownRenderers, OutputPlugin,
    SubagentRecord, TextDecoration, ToolCallRecord,
} from '../types.js';
import type { BlockPlugins } from '../widgets/BlockList.js';
import { BlockGutter, measureTextSize } from './BlockGutter.js';
import { InlineHtmlFrame } from './InlineHtmlFrame.js';
import { MarginNotes } from './MarginNotes.js';
import { DecoratedText, MarkdownView } from './MarkdownView.js';
import { QuestionCard } from './QuestionCard.js';
import { SubagentHeader } from './SubagentHeader.js';
import { ToolCallCard } from './ToolCallCard.js';
import type { TurnBlock } from './turn-blocks.js';
import { formatWorkDuration } from './work-groups.js';

/** What the renderers of `makeTurnPlugins` draw turn blocks with. */
export interface TurnRenderContext {
    /** The conversation, whose annotations and actions (rewind, retry, answers...) blocks use. */
    thread: ThreadViewModel;
    /** Whether the conversation only shows, e.g. a subagent's: no rewinding or retrying. */
    isReadOnly: boolean;
    /** The decorations of each turn's text, by turn id (see `TranscriptDecorator`). */
    decorations: ReadonlyMap<string, readonly TextDecoration[]>;
    markdownRenderers?: MarkdownRenderers;
    outputPlugins: readonly OutputPlugin[];
    /** Custom renderers of tool cards, by tool name (`ToolDefinition.renderCard`). */
    toolRenderers: ReadonlyMap<string, (record: ToolCallRecord) => ReactNode>;
    rewindIcon: ReactNode;
    /** Opens a file path clicked in Markdown, which may end with `:line`. */
    onClickPath?(path: string): void;
    onClickSymbol?(symbol: string): void;
}

/** Makes the plugins that draw the blocks of `decomposeTurn`, each of which an app can replace or
 *  wrap. */
export function makeTurnPlugins(): BlockPlugins<TurnBlock, TurnRenderContext> {
    return {
        renderers: {
            user: (block, ctx) => <UserTurnView turn={block.turn} ctx={ctx} />,
            handoff: block => (
                <c.FlexRow className="arc-handoff" gap={8} role="separator">
                    {t('Model handoff: {from} → {to}', { from: block.from, to: block.to })}
                </c.FlexRow>
            ),
            'harness-notice': block => (
                <c.FlexRow className="arc-turn arc-harness-notice" gap={8} role="note"
                    htmlDiv={{ ['data-turn-id' as string]: block.turn.id }}>
                    <m.Span className="arc-harness-notice-label">{t('Harness')}</m.Span>
                    <m.Span className="arc-harness-notice-text">{getTurnText(block.turn)}</m.Span>
                    <m.Span className="arc-harness-notice-time">{formatTurnTimestamp(block.turn.createdAt)}</m.Span>
                </c.FlexRow>
            ),
            reasoning: (block, ctx) => {
                const { turn, annotationKey } = block;
                const thread = ctx.thread;
                const annotation = getAnnotation(ctx, turn, annotationKey);
                const collapsed = annotation?.collapsed ?? !block.isThinking;
                // Harnesses don't send reasoning to models of another harness
                const label = turn.harness !== undefined && turn.harness !== thread.harness.id
                    ? <m.Span className="arc-unseen" title={t("This isn't visible to the agent")}>{t('Reasoning')}</m.Span>
                    : t('Reasoning');
                return (
                    <BlockGutter
                        annotation={annotation}
                        collapsed={collapsed}
                        collapsedPreview={label}
                        header={block.isThinking ? t('Thinking...') : label}
                        hiddenSize={collapsed ? measureTextSize(block.text) : undefined}
                        onChangeAnnotation={patch => thread.setBlockAnnotation(turn.id, annotationKey, patch)}
                        onAddNote={() => thread.addMarginNote(turn.id, annotationKey, '')}
                        marginNotes={renderNotes(ctx, turn, annotationKey)}
                    >
                        <c.Div className="arc-reasoning">{block.text}</c.Div>
                    </BlockGutter>
                );
            },
            compaction: ({ turn, summary, isRunning, annotationKey }, ctx) => {
                const collapsed = getAnnotation(ctx, turn, annotationKey)?.collapsed ?? true;
                const label = isRunning
                    ? t('Compacting: the agent is summarizing the conversation...')
                    : t('Compacted: the agent now has only a summary of what came before');
                return summary ? (
                    <BlockGutter
                        collapsed={collapsed}
                        collapsedPreview={label}
                        header={label}
                        hiddenSize={collapsed ? measureTextSize(summary) : undefined}
                        onChangeAnnotation={patch => ctx.thread.setBlockAnnotation(turn.id, annotationKey, patch)}
                    >
                        <c.Div className="arc-reasoning">{summary}</c.Div>
                    </BlockGutter>
                ) : <c.FlexRow className="arc-handoff" gap={8} role="separator">{label}</c.FlexRow>;
            },
            markdown: (block, ctx) => {
                const thread = ctx.thread;
                const turnId = block.turn.id;
                const actions = getTurnActions(thread, turnId);
                return (
                    <MarkdownView
                        text={block.text}
                        blockKeyPrefix={block.keyPrefix}
                        streaming={block.isStreaming}
                        turnId={turnId}
                        turnIndex={block.turnIndex}
                        renderers={ctx.markdownRenderers}
                        decorations={ctx.decorations.get(turnId)}
                        decorationOffset={block.textStart}
                        annotations={thread.annotations.blocks}
                        notes={thread.annotations.notes}
                        onSetAnnotation={actions.setAnnotation}
                        onAddNote={actions.addNote}
                        onUpdateNote={actions.updateNote}
                        onDeleteNote={actions.deleteNote}
                        onCopyNoteToChat={actions.copyNote}
                        onClickPath={ctx.onClickPath}
                        onClickSymbol={ctx.onClickSymbol}
                    />
                );
            },
            tool: (block, ctx) => {
                const { turn, call } = block;
                const thread = ctx.thread;
                const annotationKey = `tool:${call.id}`;
                return (
                    <>
                        <ToolCallCard
                            record={call}
                            renderCard={ctx.toolRenderers.get(call.name)}
                            annotation={getAnnotation(ctx, turn, annotationKey)}
                            onChangeAnnotation={patch => thread.setBlockAnnotation(turn.id, annotationKey, patch)}
                            onAddNote={() => thread.addMarginNote(turn.id, annotationKey, '')}
                            marginNotes={renderNotes(ctx, turn, annotationKey)}
                        />
                        {call.agent && <SubagentChip agent={call.agent} thread={thread} />}
                    </>
                );
            },
            question: (block, ctx) => (
                <QuestionCard record={block.question}
                    onAnswer={(id, answer, options) => void ctx.thread.answerQuestion(id, answer, options)} />
            ),
            'html-link': (block, ctx) => (
                <m.Button className="arc-html-link" onClick={() => openHtmlLink(ctx, block.link)}>
                    <m.Span>{block.link.title ?? block.link.path}</m.Span>
                </m.Button>
            ),
            'inline-html': block => <InlineHtmlFrame html={block.html.html} title={block.html.title} />,
            work: (block, _ctx, row) => {
                const label = block.ms === undefined
                    ? t('Worked for awhile')
                    : t('Worked for {time}', { time: formatWorkDuration(block.ms) });
                return (
                    <BlockGutter
                        className="arc-work-group-head"
                        showStyleMenu={false}
                        collapsed={!row.isExpanded}
                        collapsedPreview={label}
                        header={label}
                        hiddenSize={row.isExpanded ? undefined : block.hiddenSize}
                        onToggleCollapse={collapsed => row.setExpanded(!collapsed)}
                    >
                        {null}
                    </BlockGutter>
                );
            },
            notice: block => (
                <c.Div className="arc-callout arc-callout-warning" role="status"
                    style={{ marginLeft: 'var(--arc-gutter-width)' }}>
                    {block.turn.notice}
                </c.Div>
            ),
            error: (block, ctx) => (
                <c.FlexRow className="arc-error arc-turn-error" gap={10} role="alert">
                    <m.Span>{block.turn.error}</m.Span>
                    {block.canRetry && !ctx.isReadOnly && !ctx.thread.isBusy && (
                        <m.Button className="arc-btn" onClick={() => void ctx.thread.retry(block.turn.id)}>
                            {t('Retry')}
                        </m.Button>
                    )}
                </c.FlexRow>
            ),
            'turn-end': (block, ctx) => <TurnEnd turn={block.turn} ctx={ctx} />,
        },
        estimateHeight: estimateTurnBlockHeight,
    };
}

/** A user message's pictures and text bubble, as shown in the transcript. */
export function UserMessageContent(p: {
    text: string;
    pictures?: readonly ImageAttachment[];
    decorations?: readonly TextDecoration[];
}) {
    return (
        <>
            {p.pictures && p.pictures.length > 0 && (
                <c.FlexRow className="arc-pictures-row" gap={8}>
                    {p.pictures.map((pic, idx) => {
                        const alt = pic.name ?? t('Attached picture {n}', { n: idx + 1 });
                        return (
                            <c.Div key={pic.name ? `${pic.name}-${idx}` : idx} className="arc-picture-thumb">
                                <c.Html fallback={<m.Span>{alt}</m.Span>}><img src={pic.url} alt={alt} /></c.Html>
                            </c.Div>
                        );
                    })}
                </c.FlexRow>
            )}
            {p.text && (
                <c.Div className="arc-user-bubble"><DecoratedText text={p.text} decorations={p.decorations} /></c.Div>
            )}
        </>
    );
}

function UserTurnView(p: { turn: ChatTurn; ctx: TurnRenderContext }) {
    const { turn, ctx } = p;
    return (
        <c.FlexCol className="arc-turn arc-turn-user" gap={6} htmlDiv={{ ['data-turn-id' as string]: turn.id }}>
            <UserMessageContent text={getTurnText(turn)} pictures={turn.pictures}
                decorations={ctx.decorations.get(turn.id)} />
            <Slot name="turn.user" context={{ turn }} />
            <c.FlexRow className="arc-user-actions" gap={6}>
                <m.Span>{formatTurnTimestamp(turn.createdAt)}</m.Span>
                {!ctx.isReadOnly && (
                    <m.Button className="arc-icon-btn" title={t('Rewind to here')}
                        aria-label={t('Rewind to here')} disabled={ctx.thread.isBusy}
                        onClick={() => void ctx.thread.rewindTo(turn.id)}>
                        {ctx.rewindIcon}
                    </m.Button>
                )}
            </c.FlexRow>
        </c.FlexCol>
    );
}

/** The end of an assistant turn: output plugins' extras, then its time and token counts. */
function TurnEnd(p: { turn: ChatTurn; ctx: TurnRenderContext }) {
    const { turn, ctx } = p;
    const tokens = turn.metrics?.outputTokens ?? turn.metrics?.promptTokens;
    const speed = turn.metrics?.tokensPerSecond;
    const pluginCtx = {
        openHtmlLink: (link: HtmlFileLink) => openHtmlLink(ctx, link),
        onAnswerQuestion: (id: string, answer: string, options?: string[]) => (
            void ctx.thread.answerQuestion(id, answer, options)
        ),
    };
    return (
        <>
            {ctx.outputPlugins.map(plugin => (
                <React.Fragment key={plugin.id}>{plugin.renderTurnExtras?.(turn, pluginCtx)}</React.Fragment>
            ))}
            <Slot name="turn.agent" context={{ turn }} />
            <c.FlexRow className="arc-turn-footer" gap={10}>
                <m.Span>{formatTurnTimestamp(turn.completedAt ?? turn.createdAt)}</m.Span>
                {tokens !== undefined && <m.Span>{t('{n} tokens', { n: tokens })}</m.Span>}
                {speed !== undefined && <m.Span>{t('{s} tok/s', { s: speed.toFixed(1) })}</m.Span>}
            </c.FlexRow>
        </>
    );
}

/** Links a tool call to the run of the subagent it started, whose conversation it opens in a pane,
 *  with a Stop button while it runs. */
function SubagentChip(p: { agent: SubagentRecord; thread: ThreadViewModel }) {
    const { agent, thread } = p;
    return (
        <c.FlexRow className={`arc-subagent arc-subagent-${agent.status}`} gap={8}
            title={t("Only the subagent's report reaches the agent")}>
            <SubagentHeader agent={agent} onStop={() => thread.stopAgent(agent.id)} />
            <m.Button className="arc-btn" onClick={() => void thread.vm.openSubagent(agent.threadId)}>
                {t('Open')}
            </m.Button>
        </c.FlexRow>
    );
}

/** Callbacks that change a turn's annotations, the same ones each time for each turn, so that
 *  memoized components such as `MarkdownView`'s blocks needn't render again. */
interface TurnActions {
    setAnnotation(blockKey: string, patch: Partial<BlockAnnotation>): void;
    addNote(blockKey: string): void;
    updateNote(noteId: string, text: string): void;
    deleteNote(noteId: string): void;
    copyNote(noteId: string): void;
}

const turnActionCache = new WeakMap<ThreadViewModel, Map<string, TurnActions>>();

function getTurnActions(thread: ThreadViewModel, turnId: string): TurnActions {
    let byTurn = turnActionCache.get(thread);
    if (!byTurn) {
        byTurn = new Map();
        turnActionCache.set(thread, byTurn);
    }
    let actions = byTurn.get(turnId);
    if (!actions) {
        actions = {
            setAnnotation: (blockKey, patch) => thread.setBlockAnnotation(turnId, blockKey, patch),
            addNote: blockKey => void thread.addMarginNote(turnId, blockKey, ''),
            updateNote: (noteId, text) => thread.updateMarginNote(noteId, text),
            deleteNote: noteId => thread.deleteMarginNote(noteId),
            copyNote: noteId => thread.copyNoteToDraft(noteId),
        };
        byTurn.set(turnId, actions);
    }
    return actions;
}

function getAnnotation(ctx: TurnRenderContext, turn: ChatTurn, annotationKey: string) {
    return ctx.thread.annotations.blocks[`${turn.id}:${annotationKey}`];
}

function renderNotes(ctx: TurnRenderContext, turn: ChatTurn, annotationKey: string): ReactNode {
    const thread = ctx.thread;
    const notes = thread.annotations.notes.filter(note => note.turnId === turn.id && note.blockKey === annotationKey);
    return notes.length > 0 && (
        <MarginNotes notes={notes} onUpdateNote={(noteId, text) => thread.updateMarginNote(noteId, text)}
            onDeleteNote={noteId => thread.deleteMarginNote(noteId)}
            onCopyToChat={(noteId: MarginNote['id']) => thread.copyNoteToDraft(noteId)} />
    );
}

function openHtmlLink(ctx: TurnRenderContext, link: HtmlFileLink) {
    ctx.thread.panes.open(makeHtmlPane(link.path, link.title ?? link.path,
        { workingFolder: link.workingFolder, linkId: link.id }));
}

/** Estimates a block's height while it's far off-screen. */
function estimateTurnBlockHeight(block: TurnBlock): number | false {
    if (block.kind === 'markdown') {
        return 24 + 22 * Math.ceil(block.text.length / 90);
    }
    if (block.kind === 'user') {
        return 48 + 22 * Math.ceil(getTurnText(block.turn).length / 70);
    }
    return block.kind === 'inline-html' ? 300 : 40;
}

function formatTurnTimestamp(ms: number): string {
    return new Date(ms).toLocaleTimeString();
}

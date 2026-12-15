import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';

import { useChatConfig } from '../config.js';
import type { ChatController } from '../core/ChatController.js';
import { t } from '../i18n.js';
import { BlockGutter, type HiddenSize, measureTextSize, sumHiddenSizes } from '../output/BlockGutter.js';
import { MarginNotes } from '../output/MarginNotes.js';
import { MarkdownView } from '../output/MarkdownView.js';
import { QuestionCard } from '../output/QuestionCard.js';
import { makeRepeatDetector } from '../output/repeat-detector.js';
import { measureToolSize, ToolCallCard } from '../output/ToolCallCard.js';
import { findWorkGroups, formatWorkDuration, type WorkGroup } from '../output/work-groups.js';
import { reactive, useWatched } from '../reactivity.js';
import { makePartProps } from '../styles.js';
import type {
    BlockAnnotation,
    ChatTurn,
    HtmlFileLink,
    ImageAttachment,
    MarginNote,
    MarkdownRenderers,
    OutputPlugin,
    SubagentRecord,
    SubagentStatus,
    TextPostProcessor,
    ToolCallRecord,
    ToolPlugin,
    TurnPart,
} from '../types.js';

/** Props for `MessageList`. */
export interface MessageListProps {
    controller: ChatController;
    emptyState?: React.ReactNode;
    markdownRenderers?: MarkdownRenderers;
    outputPlugins?: readonly OutputPlugin[];
    postProcessors?: readonly TextPostProcessor[];
    enableRepeatDetector?: boolean;
    onClickPath?(path: string, line?: number): void;
    onClickSymbol?(symbol: string): void;
    /** Content pinned to the bottom of the scroll area (e.g. the `Composer`), sharing the
     *  transcript's margins so a scrollbar never overlaps it. */
    footer?: ReactNode;
    className?: string;
    style?: React.CSSProperties;
}

type PriorTurnEntry = { id: string; index: number; content: string };
type ToolCardRenderer = (record: ToolCallRecord) => ReactNode;

const NEAR_BOTTOM_PX = 64;
const NEAR_TOP_PX = 32;
const useIsoLayoutEffect = typeof window !== 'undefined' ? useLayoutEffect : useEffect;

/** Scrollable conversation transcript with windowed history loading, auto-scroll while streaming,
 *  rewindable user turns, and rich assistant turns (reasoning, Markdown, tools, questions,
 *  and HTML previews). */
export const MessageList = reactive(function MessageList(p: MessageListProps) {
    const controller = useWatched(p.controller);
    const config = useChatConfig();

    const listRef = useRef<HTMLDivElement>(null);
    const stickToBottomRef = useRef(true);
    const loadingEarlierRef = useRef(false);
    const pendingScrollAdjustRef = useRef<{ prevScrollHeight: number; prevScrollTop: number } | undefined>(undefined);
    const priorCacheRef = useRef<Map<string, readonly PriorTurnEntry[]>>(new Map());

    const defaultRepeatDetector = useMemo(() => makeRepeatDetector(), []);

    const effectivePostProcessors = useMemo<readonly TextPostProcessor[] | undefined>(() => {
        if (p.enableRepeatDetector === false) {
            return p.postProcessors;
        }
        return p.postProcessors && p.postProcessors.length > 0
            ? [defaultRepeatDetector, ...p.postProcessors]
            : [defaultRepeatDetector];
    }, [defaultRepeatDetector, p.enableRepeatDetector, p.postProcessors]);

    const mergedOutputPlugins = useMemo<readonly OutputPlugin[]>(() => {
        const fromConfig = config.outputPlugins ?? [];
        const fromProps = p.outputPlugins ?? [];
        if (fromConfig.length === 0) {
            return fromProps;
        }
        if (fromProps.length === 0) {
            return fromConfig;
        }
        return [...fromConfig, ...fromProps];
    }, [config.outputPlugins, p.outputPlugins]);

    const toolRenderMap = useMemo(
        () => buildToolRenderMap(controller.plugins),
        [controller.plugins],
    );

    const priorTurnsByTurnId = useMemo(
        () => buildStablePriorTurns(controller.turns, priorCacheRef.current),
        [controller.turns],
    );

    const handleClickPath = useMemo(() => {
        const cb = p.onClickPath;
        if (!cb) {
            return undefined;
        }
        return (rawPath: string) => {
            const parsed = parsePathWithLine(rawPath);
            cb(parsed.path, parsed.line);
        };
    }, [p.onClickPath]);

    const handleOpenHtmlLink = useCallback(
        (link: HtmlFileLink) => {
            controller.openPanelTab({
                id: `html:${link.path}`,
                kind: 'html',
                title: link.title ?? link.path,
                path: link.path,
                workingFolder: link.workingFolder,
                data: { linkId: link.id, workspaceMode: link.workspaceMode },
            });
        },
        [controller],
    );

    const handleAnswerQuestion = useCallback(
        (questionId: string, answer: string, selectedOptions?: string[]) => {
            void controller.answerQuestion(questionId, answer, selectedOptions);
        },
        [controller],
    );

    const turns = controller.turns;
    const lastTurn = turns[turns.length - 1];
    const isActiveThreadBusy = controller.busy
        && controller.busyThreadId === controller.activeThreadId;

    useEffect(() => {
        pendingScrollAdjustRef.current = undefined;
        stickToBottomRef.current = true;
        const el = listRef.current;
        if (el) {
            el.scrollTop = el.scrollHeight;
        }
    }, [controller.activeThreadId]);

    useIsoLayoutEffect(() => {
        const pending = pendingScrollAdjustRef.current;
        const el = listRef.current;
        if (pending && el) {
            pendingScrollAdjustRef.current = undefined;
            const delta = el.scrollHeight - pending.prevScrollHeight;
            if (delta > 0) {
                el.scrollTop = pending.prevScrollTop + delta;
            }
        }
    }, [turns.length, turns[0]?.id]);

    useEffect(() => {
        const el = listRef.current;
        if (el && stickToBottomRef.current) {
            el.scrollTop = el.scrollHeight;
        }
    }, [
        turns.length,
        lastTurn?.id,
        lastTurn?.content.length,
        lastTurn?.reasoning?.length,
        lastTurn?.toolCalls?.length,
        lastTurn?.questions?.length,
        isActiveThreadBusy,
    ]);

    return (
        <div
            ref={listRef}
            {...makePartProps(p, 'arc-message-list')}
            onScroll={handleScroll}
        >
            {controller.hasEarlierTurns && (
                <button
                    type="button"
                    className="arc-btn arc-load-earlier"
                    onClick={() => void handleLoadEarlier()}
                >
                    {t('Load earlier turns')}
                </button>
            )}

            {turns.length === 0 ? (
                <div className="arc-empty-state">
                    {p.emptyState ?? t('Start a conversation')}
                </div>
            ) : (
                turns.map((turn, idx) => {
                    if (turn.role === 'user') {
                        const previous = findPreviousUserTurn(turns, idx);
                        const isHandoff = previous?.harness && turn.harness
                            && (previous.harness !== turn.harness || previous.model !== turn.model);
                        const showHarness = previous?.harness !== turn.harness;
                        return (
                            <React.Fragment key={turn.id}>
                                {isHandoff && (
                                    <div className="arc-handoff" role="separator">
                                        {t('Model handoff: {from} → {to}', {
                                            from: describeModel(previous, showHarness),
                                            to: describeModel(turn, showHarness),
                                        })}
                                    </div>
                                )}
                                <UserTurnView
                                    turn={turn}
                                    busy={controller.busy}
                                    rewindIcon={config.icons.rewind}
                                    onRewind={turnId => void controller.rewindTo(turnId)}
                                />
                            </React.Fragment>
                        );
                    }
                    const isLast = idx === turns.length - 1;
                    return (
                        <AssistantTurnView
                            key={turn.id}
                            turn={turn}
                            turnIndex={idx}
                            isStreaming={isActiveThreadBusy && isLast}
                            canRetry={!isActiveThreadBusy && isLast}
                            controller={controller}
                            priorAssistantTurns={priorTurnsByTurnId.get(turn.id) ?? EMPTY_PRIOR}
                            markdownRenderers={p.markdownRenderers}
                            postProcessors={effectivePostProcessors}
                            outputPlugins={mergedOutputPlugins}
                            toolRenderMap={toolRenderMap}
                            onOpenHtmlLink={handleOpenHtmlLink}
                            onAnswerQuestion={handleAnswerQuestion}
                            onClickPath={handleClickPath}
                            onClickSymbol={p.onClickSymbol}
                        />
                    );
                })
            )}

            {p.footer}
        </div>
    );

    /** Names the model of `turn`, prefixed by its harness's name if `withHarness`. */
    function describeModel(turn: ChatTurn, withHarness: boolean): string {
        const harness = controller.harnesses.find(item => item.id === turn.harness);
        const model = controller.models.find(item => item.harnessId === turn.harness && item.id === turn.model);
        const modelName = model?.name ?? turn.model;
        return withHarness || !modelName
            ? [harness?.name ?? turn.harness, modelName].filter(Boolean).join(' · ')
            : modelName;
    }

    function handleScroll() {
        const el = listRef.current;
        if (!el) {
            return;
        }
        const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
        stickToBottomRef.current = distanceFromBottom <= NEAR_BOTTOM_PX;
        if (controller.hasEarlierTurns && !loadingEarlierRef.current && el.scrollTop <= NEAR_TOP_PX) {
            void handleLoadEarlier();
        }
    }

    async function handleLoadEarlier() {
        if (!controller.hasEarlierTurns || loadingEarlierRef.current) {
            return;
        }
        loadingEarlierRef.current = true;
        stickToBottomRef.current = false;
        const el = listRef.current;
        const prevFirstId = controller.turns[0]?.id;
        if (el) {
            pendingScrollAdjustRef.current = {
                prevScrollHeight: el.scrollHeight,
                prevScrollTop: el.scrollTop,
            };
        }
        try {
            await controller.loadEarlierTurns();
            if (controller.turns[0]?.id === prevFirstId) {
                pendingScrollAdjustRef.current = undefined;
            }
        } catch {
            pendingScrollAdjustRef.current = undefined;
        } finally {
            loadingEarlierRef.current = false;
        }
    }
});

interface UserTurnViewProps {
    turn: ChatTurn;
    busy: boolean;
    rewindIcon: ReactNode;
    onRewind(turnId: string): void;
}

function UserTurnView(p: UserTurnViewProps) {
    const { turn } = p;
    return (
        <div className="arc-turn arc-turn-user" data-turn-id={turn.id}>
            <UserMessageContent text={turn.content} pictures={turn.pictures} />

            <div className="arc-user-actions">
                <span>{formatTurnTimestamp(turn.createdAt)}</span>
                <button
                    type="button"
                    className="arc-icon-btn"
                    title={t('Rewind to here')}
                    aria-label={t('Rewind to here')}
                    disabled={p.busy}
                    onClick={() => p.onRewind(turn.id)}
                >
                    {p.rewindIcon}
                </button>
            </div>
        </div>
    );
}

/** A user message's pictures and text bubble, as shown in the transcript. */
export function UserMessageContent(p: { text: string; pictures?: readonly ImageAttachment[] }) {
    return (
        <>
            {p.pictures && p.pictures.length > 0 && (
                <div className="arc-pictures-row">
                    {p.pictures.map((pic, idx) => (
                        <div
                            key={pic.name ? `${pic.name}-${idx}` : idx}
                            className="arc-picture-thumb"
                        >
                            <img
                                src={pic.url}
                                alt={pic.name ?? t('Attached picture {n}', { n: idx + 1 })}
                            />
                        </div>
                    ))}
                </div>
            )}

            {p.text && (
                <div className="arc-user-bubble">{p.text}</div>
            )}
        </>
    );
}

interface AssistantTurnViewProps {
    turn: ChatTurn;
    turnIndex: number;
    isStreaming: boolean;
    /** Whether a failed turn offers to retry, which only the idle thread's last turn does. */
    canRetry: boolean;
    controller: ChatController;
    priorAssistantTurns: readonly PriorTurnEntry[];
    markdownRenderers?: MarkdownRenderers;
    postProcessors?: readonly TextPostProcessor[];
    outputPlugins: readonly OutputPlugin[];
    toolRenderMap: ReadonlyMap<string, ToolCardRenderer>;
    onOpenHtmlLink(link: HtmlFileLink): void;
    onAnswerQuestion(questionId: string, answer: string, selectedOptions?: string[]): void;
    onClickPath?: (path: string) => void;
    onClickSymbol?: (symbol: string) => void;
}

function AssistantTurnView(p: AssistantTurnViewProps) {
    const { turn, controller } = p;
    const isActivelyThinking = p.isStreaming && turn.content.length === 0;

    const handleSetAnnotation = useCallback(
        (blockKey: string, patch: Partial<BlockAnnotation>) => {
            void controller.setBlockAnnotation(turn.id, blockKey, patch);
        },
        [controller, turn.id],
    );

    const handleAddNote = useCallback(
        (blockKey: string) => {
            void controller.addMarginNote(turn.id, blockKey, '');
        },
        [controller, turn.id],
    );

    const handleUpdateNote = useCallback(
        (noteId: string, text: string) => {
            void controller.updateMarginNote(noteId, text);
        },
        [controller],
    );

    const handleDeleteNote = useCallback(
        (noteId: string) => {
            void controller.deleteMarginNote(noteId);
        },
        [controller],
    );

    const handleCopyNoteToChat = useCallback(
        (noteId: string) => {
            void controller.copyNoteToComposer(noteId);
        },
        [controller],
    );

    const pluginCtx = useMemo(
        () => ({
            openHtmlLink: p.onOpenHtmlLink,
            onAnswerQuestion: p.onAnswerQuestion,
        }),
        [p.onOpenHtmlLink, p.onAnswerQuestion],
    );

    const measuredTokens = getMeasuredTokens(turn);
    const speedText = turn.metrics?.tokensPerSecond !== undefined
        ? t('{s} tok/s', { s: turn.metrics.tokensPerSecond.toFixed(1) })
        : undefined;

    const parts = turn.parts ?? getLegacyParts(turn);
    const workGroups = findWorkGroups(turn, parts, p.isStreaming);

    return (
        <div className="arc-turn arc-turn-assistant" data-turn-id={turn.id}>
            {renderParts()}

            {p.outputPlugins.map(plugin => {
                if (!plugin.renderTurnExtras) {
                    return null;
                }
                const rendered = plugin.renderTurnExtras(turn, pluginCtx);
                if (!rendered) {
                    return null;
                }
                return <React.Fragment key={plugin.id}>{rendered}</React.Fragment>;
            })}

            {turn.notice && (
                <div
                    className="arc-callout arc-callout-warning"
                    role="status"
                    style={{ marginLeft: 'var(--arc-gutter-width)' }}
                >
                    {turn.notice}
                </div>
            )}

            {turn.error && (
                <div className="arc-error arc-turn-error" role="alert">
                    <span>{turn.error}</span>
                    {p.canRetry && (
                        <button type="button" className="arc-btn" onClick={() => void controller.retry(turn.id)}>
                            {t('Retry')}
                        </button>
                    )}
                </div>
            )}

            <div className="arc-turn-footer">
                <span>{formatTurnTimestamp(turn.completedAt ?? turn.createdAt)}</span>
                {measuredTokens !== undefined && (
                    <span>{t('{n} tokens', { n: measuredTokens })}</span>
                )}
                {speedText && <span>{speedText}</span>}
            </div>
        </div>
    );

    function renderParts(): ReactNode[] {
        const out: ReactNode[] = [];
        for (let index = 0; index < parts.length; index++) {
            const group = workGroups.find(g => g.start === index);
            if (group) {
                out.push(<React.Fragment key={`work${index}`}>{renderWorkGroup(group)}</React.Fragment>);
                index = group.end - 1;
            } else {
                out.push(<React.Fragment key={index}>{renderPart(parts[index], index)}</React.Fragment>);
            }
        }
        return out;
    }

    /** Renders a "Worked for..." line that hides the group, which starts out collapsed unless the
     *  user expanded one of its members. */
    function renderWorkGroup(group: WorkGroup) {
        const blockKey = `work:${group.start}`;
        const indexes = Array.from({ length: group.end - group.start }, (_, i) => group.start + i);
        const isMemberExpanded = indexes.some(i => getAnnotation(getBlockKey(parts[i], i))?.collapsed === false);
        const collapsed = getAnnotation(blockKey)?.collapsed ?? !isMemberExpanded;
        const label = group.ms === undefined
            ? t('Worked for awhile')
            : t('Worked for {time}', { time: formatWorkDuration(group.ms) });
        const hiddenSize = collapsed ? sumHiddenSizes(indexes.map(i => getPartSize(parts[i]))) : undefined;
        return (
            <div className="arc-work-group">
                <BlockGutter
                    className="arc-work-group-head"
                    showStyleMenu={false}
                    collapsed={collapsed}
                    collapsedPreview={label}
                    header={label}
                    hiddenSize={hiddenSize}
                    onToggleCollapse={next => handleSetAnnotation(blockKey, { collapsed: next })}
                >
                    {null}
                </BlockGutter>
                {!collapsed && indexes.map(i => <React.Fragment key={i}>{renderPart(parts[i], i)}</React.Fragment>)}
            </div>
        );
    }

    function getAnnotation(blockKey: string | undefined): BlockAnnotation | undefined {
        return blockKey === undefined ? undefined : controller.annotations.blocks[`${turn.id}:${blockKey}`];
    }

    function getBlockKey(part: TurnPart, index: number): string | undefined {
        if (part.kind === 'reasoning') {
            return `reasoning:${index}`;
        }
        if (part.kind === 'content') {
            return `${getContentKeyPrefix(index)}b0`;
        }
        const tc = part.kind === 'toolCalls' ? turn.toolCalls?.[part.index] : undefined;
        return tc && `tool:${tc.id}`;
    }

    function getContentKeyPrefix(index: number): string {
        return turn.parts && index ? `s${index}:` : '';
    }

    function getPartSize(part: TurnPart): HiddenSize {
        if (part.kind === 'reasoning' || part.kind === 'content') {
            return measureTextSize(turn[part.kind]?.slice(part.start, part.end) ?? '');
        }
        const tc = part.kind === 'toolCalls' ? turn.toolCalls?.[part.index] : undefined;
        return tc ? measureToolSize(tc) : { chars: 0, barChars: 0 };
    }

    function renderPart(part: TurnPart, index: number) {
        if (part.kind === 'reasoning') {
            const reasoning = turn.reasoning?.slice(part.start, part.end) ?? '';
            const blockKey = getBlockKey(part, index)!;
            const annotation = getAnnotation(blockKey);
            const thinking = isActivelyThinking && index === parts.length - 1;
            const collapsed = annotation?.collapsed ?? !thinking;
            const notes = findNotesForBlock(controller.annotations.notes, turn.id, blockKey);
            // Harnesses don't send reasoning to models of another harness
            const label = turn.harness !== undefined && turn.harness !== controller.harness.id
                ? <span className="arc-unseen" title={t("This isn't visible to the agent")}>{t('Reasoning')}</span>
                : t('Reasoning');
            return (
                <BlockGutter
                    annotation={annotation}
                    collapsed={collapsed}
                    collapsedPreview={label}
                    header={thinking ? t('Thinking...') : label}
                    hiddenSize={collapsed ? measureTextSize(reasoning) : undefined}
                    onChangeAnnotation={patch => handleSetAnnotation(blockKey, patch)}
                    onAddNote={() => handleAddNote(blockKey)}
                    marginNotes={notes.length > 0 && <MarginNotes notes={notes} onUpdateNote={handleUpdateNote}
                        onDeleteNote={handleDeleteNote} onCopyToChat={handleCopyNoteToChat} />}
                >
                    <div className="arc-reasoning">{reasoning}</div>
                </BlockGutter>
            );
        }
        if (part.kind === 'content') {
            return (
                <MarkdownView
                    text={turn.content.slice(part.start, part.end)}
                    blockKeyPrefix={getContentKeyPrefix(index)}
                    streaming={p.isStreaming && index === parts.length - 1}
                    turnId={turn.id}
                    turnIndex={p.turnIndex}
                    priorAssistantTurns={p.priorAssistantTurns}
                    renderers={p.markdownRenderers}
                    postProcessors={p.postProcessors}
                    annotations={controller.annotations.blocks}
                    notes={controller.annotations.notes}
                    onSetAnnotation={handleSetAnnotation}
                    onAddNote={handleAddNote}
                    onUpdateNote={handleUpdateNote}
                    onDeleteNote={handleDeleteNote}
                    onCopyNoteToChat={handleCopyNoteToChat}
                    onClickPath={p.onClickPath}
                    onClickSymbol={p.onClickSymbol}
                />
            );
        }
        if (part.kind === 'toolCalls') {
            const tc = turn.toolCalls?.[part.index];
            if (!tc) {
                return null;
            }
            const blockKey = `tool:${tc.id}`;
            const annotation = getAnnotation(blockKey);
            const toolNotes = findNotesForBlock(controller.annotations.notes, turn.id, blockKey);
            const marginNotes = toolNotes.length > 0 ? (
                <MarginNotes
                    notes={toolNotes}
                    onUpdateNote={handleUpdateNote}
                    onDeleteNote={handleDeleteNote}
                    onCopyToChat={handleCopyNoteToChat}
                />
            ) : undefined;
            return (
                <React.Fragment key={tc.id}>
                    <ToolCallCard
                        record={tc}
                        renderCard={p.toolRenderMap.get(tc.name)}
                        annotation={annotation}
                        onChangeAnnotation={patch => handleSetAnnotation(blockKey, patch)}
                        onAddNote={() => handleAddNote(blockKey)}
                        marginNotes={marginNotes}
                    />
                    {tc.agent && <SubagentView agent={tc.agent} turnProps={p} />}
                </React.Fragment>
            );
        }
        if (part.kind === 'questions') {
            const question = turn.questions?.[part.index];
            return question && (
                <QuestionCard
                    key={question.id}
                    record={question}
                    onAnswer={p.onAnswerQuestion}
                />
            );
        }
        if (part.kind === 'htmlLinks') {
            const link = turn.htmlLinks?.[part.index];
            return link && (
                <button
                    key={link.id}
                    type="button"
                    className="arc-html-link"
                    onClick={() => p.onOpenHtmlLink(link)}
                >
                    <span>{link.title ?? link.path}</span>
                </button>
            );
        }
        if (part.kind === 'inlineHtml') {
            const block = turn.inlineHtml?.[part.index];
            return block && (
                <div className="arc-inline-html-resizer">
                    <iframe
                        className="arc-inline-html-frame"
                        sandbox="allow-scripts"
                        title={block.title ?? t('Inline HTML preview')}
                        srcDoc={block.html}
                    />
                </div>
            );
        }
    }
}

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

const EMPTY_PRIOR: readonly PriorTurnEntry[] = [];
const SUBAGENT_STATUS_LABELS: Record<SubagentStatus, string> = {
    running: 'Running',
    done: 'Done',
    stopped: 'Stopped',
    failed: 'Failed',
};

/** A subagent's transcript under the tool call that started it, with a Stop button while it runs. */
function SubagentView(p: { agent: SubagentRecord; turnProps: AssistantTurnViewProps }) {
    const { agent } = p;
    const isRunning = agent.status === 'running';
    return (
        <div className={`arc-subagent arc-subagent-${agent.status}`}>
            <div className="arc-subagent-header" title={t("Only the subagent's report reaches the agent")}>
                <span className="arc-subagent-name">
                    {[agent.name ?? t('Subagent'), agent.model].filter(Boolean).join(' · ')}
                </span>
                <span className="arc-subagent-status">{t(SUBAGENT_STATUS_LABELS[agent.status])}</span>
                {isRunning && (
                    <button type="button" className="arc-btn arc-btn-danger"
                        onClick={() => p.turnProps.controller.stopAgent(agent.id)}>
                        {t('Stop')}
                    </button>
                )}
            </div>
            <AssistantTurnView {...p.turnProps} turn={agent.turn} isStreaming={isRunning} canRetry={false}
                priorAssistantTurns={EMPTY_PRIOR} />
        </div>
    );
}
const PATH_LINE_RE = /^(.*?):(\d+)(?::\d+)?$/;

function parsePathWithLine(rawPath: string): { path: string; line?: number } {
    const match = PATH_LINE_RE.exec(rawPath);
    if (!match || !match[1]) {
        return { path: rawPath };
    }
    const line = Number.parseInt(match[2], 10);
    return Number.isFinite(line) ? { path: match[1], line } : { path: rawPath };
}

function buildToolRenderMap(plugins: readonly ToolPlugin[]): Map<string, ToolCardRenderer> {
    const map = new Map<string, ToolCardRenderer>();
    for (const plugin of plugins) {
        for (const tool of plugin.tools) {
            if (tool.renderCard) {
                map.set(tool.name, tool.renderCard);
            }
        }
    }
    return map;
}

function buildStablePriorTurns(
    turns: readonly ChatTurn[],
    cache: Map<string, readonly PriorTurnEntry[]>,
): Map<string, readonly PriorTurnEntry[]> {
    const nextCache = new Map<string, readonly PriorTurnEntry[]>();
    const accumulated: PriorTurnEntry[] = [];

    for (let i = 0; i < turns.length; i++) {
        const turn = turns[i];
        if (turn.role !== 'assistant') {
            continue;
        }
        const prev = cache.get(turn.id);
        const stable = prev && isSamePriorList(prev, accumulated)
            ? prev
            : [...accumulated];
        nextCache.set(turn.id, stable);
        accumulated.push({ id: turn.id, index: i, content: turn.content });
    }

    cache.clear();
    for (const [key, value] of nextCache) {
        cache.set(key, value);
    }
    return nextCache;
}

function isSamePriorList(
    a: readonly PriorTurnEntry[],
    b: readonly PriorTurnEntry[],
): boolean {
    if (a.length !== b.length) {
        return false;
    }
    for (let i = 0; i < a.length; i++) {
        if (a[i].id !== b[i].id || a[i].index !== b[i].index || a[i].content !== b[i].content) {
            return false;
        }
    }
    return true;
}

function findNotesForBlock(
    notes: readonly MarginNote[],
    turnId: string,
    blockKey: string,
): MarginNote[] {
    const out: MarginNote[] = [];
    for (const note of notes) {
        if (note.turnId === turnId && note.blockKey === blockKey) {
            out.push(note);
        }
    }
    return out;
}

function findPreviousUserTurn(turns: readonly ChatTurn[], index: number): ChatTurn | undefined {
    return turns.slice(0, index).findLast(turn => turn.role === 'user');
}

function formatTurnTimestamp(ms: number): string {
    return new Date(ms).toLocaleTimeString();
}

function getMeasuredTokens(turn: ChatTurn): number | undefined {
    if (!turn.metrics) {
        return undefined;
    }
    if (turn.metrics.outputTokens !== undefined) {
        return turn.metrics.outputTokens;
    }
    return turn.metrics.promptTokens;
}

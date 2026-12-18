import { Marked, type MarkedToken, type Token, type Tokens } from 'marked';
import React, { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';

import { useChatConfig } from '../config.js';
import { t } from '../i18n.js';
import { reactive } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import type {
    BlockAnnotation, CalloutKind, MarginNote, MarkdownRenderers, ParsedMarkdownTable, PartStyle,
    PostProcessSpan, TextPostProcessor,
} from '../types.js';
import { BlockGutter, measureTextSize } from './BlockGutter.js';
import { FootnoteRef } from './FootnoteRef.js';
import {
    FOOTNOTE_EXTENSIONS, FOOTNOTE_TOKEN_TYPES, type FootnoteDefToken, type FootnoteToken,
} from './footnotes.js';
import { MarginNotes } from './MarginNotes.js';

/** Props for `MarkdownView`. */
export interface MarkdownViewProps extends PartStyle {
    text: string;
    streaming?: boolean;
    /** How often streamed text is re-rendered as Markdown, besides right after each newline
     *  (default: 500). */
    streamRenderIntervalMs?: number;
    /** How often text that arrived since the last Markdown render appears, as fading-in plain
     *  text at the end of the last paragraph (default: 100). */
    streamSpanIntervalMs?: number;
    turnId: string;
    turnIndex: number;
    priorAssistantTurns?: readonly { id: string; index: number; content: string }[];
    renderers?: MarkdownRenderers;
    postProcessors?: readonly TextPostProcessor[];
    annotations?: Record<string, BlockAnnotation>;
    notes?: readonly MarginNote[];
    onSetAnnotation?: (blockKey: string, patch: Partial<BlockAnnotation>) => void;
    onAddNote?: (blockKey: string) => void;
    onUpdateNote?: (noteId: string, text: string) => void;
    onDeleteNote?: (noteId: string) => void;
    onCopyNoteToChat?: (noteId: string) => void;
    onClickPath?: (path: string) => void;
    onClickSymbol?: (symbol: string) => void;
    /** Whether to wrap top-level blocks with `BlockGutter` & `MarginNotes` (default: true). */
    enableBlockControls?: boolean;
    /** Distinguishes Markdown segments separated by tools in the same turn. */
    blockKeyPrefix?: string;
}

type PriorTurns = readonly { id: string; index: number; content: string }[];

type ArcToken = MarkedToken | FootnoteToken;

/** Footnote definitions by label. */
type FootnoteMap = ReadonlyMap<string, readonly Token[]>;

/** A top-level block; `start` is the offset of `raw` in the text. */
type AstBlock =
    | { kind: 'token'; raw: string; start: number; token: ArcToken }
    | {
        kind: 'callout';
        raw: string;
        start: number;
        calloutKind: CalloutKind;
        title?: string;
        defaultOpen: boolean;
        tokens: Token[];
    };

type ParsedRow = ParsedMarkdownTable['rows'][number];

/** Streamed text split into Markdown to render and the text after it, in the chunks that
 *  arrived between renders (shown with a fade-in). */
interface StreamedText {
    markdown: string;
    spans: readonly { start: number; text: string }[];
}

interface RenderContext {
    /** Plain text appended to a top-level paragraph. */
    pending?: ReactNode;
    /** Table rows rendered last time and this time, so a streaming table renders only new rows. */
    tableRows?: { prev: Map<string, ParsedRow>; next: Map<string, ParsedRow> };
    turnId: string;
    turnIndex: number;
    blockKey: string;
    sealed: boolean;
    priorAssistantTurns: PriorTurns;
    renderers: MarkdownRenderers;
    postProcessors: readonly TextPostProcessor[];
    footnotes: FootnoteMap;
    onClickPath?: (path: string) => void;
    onClickSymbol?: (symbol: string) => void;
}

interface MarkdownBlockProps {
    block: AstBlock;
    pending?: ReactNode;
    raw: string;
    blockKey: string;
    sealed: boolean;
    turnId: string;
    turnIndex: number;
    priorAssistantTurns: PriorTurns;
    renderers: MarkdownRenderers;
    postProcessors: readonly TextPostProcessor[];
    footnotes: FootnoteMap;
    annotation?: BlockAnnotation;
    notes?: readonly MarginNote[];
    enableBlockControls: boolean;
    onSetAnnotation?: (blockKey: string, patch: Partial<BlockAnnotation>) => void;
    onAddNote?: (blockKey: string) => void;
    onUpdateNote?: (noteId: string, text: string) => void;
    onDeleteNote?: (noteId: string) => void;
    onCopyNoteToChat?: (noteId: string) => void;
    onClickPath?: (path: string) => void;
    onClickSymbol?: (symbol: string) => void;
}

const EMPTY_PRIOR_TURNS: PriorTurns = [];
const EMPTY_SPANS: StreamedText['spans'] = [];
/** Stands in for the paragraph that streamed text is starting after a blank line. */
const EMPTY_PARAGRAPH: AstBlock = {
    kind: 'token', raw: '', start: 0, token: { type: 'paragraph', raw: '', text: '', tokens: [] },
};
const EMPTY_POST_PROCESSORS: readonly TextPostProcessor[] = [];

const KNOWN_TOKEN_TYPES = new Set<string>([
    'blockquote', 'br', 'code', 'codespan', 'def', 'del', 'em', 'escape', 'heading', 'hr',
    'html', 'image', 'link', 'list', 'list_item', 'paragraph', 'space', 'strong', 'table', 'text',
    ...FOOTNOTE_TOKEN_TYPES,
]);
const markdownParser = new Marked({ extensions: FOOTNOTE_EXTENSIONS });

const DIRECTIVE_OPEN_RE = /^:::\s*(tip|warning|note|important|caution|details)(?:\s+(.*))?$/i;
const DIRECTIVE_CLOSE_RE = /^:::\s*$/;
const CODE_FENCE_RE = /^(\s*)(`{3,}|~{3,})/;
const GITHUB_ALERT_RE = /^\[!(TIP|WARNING|NOTE|IMPORTANT|CAUTION)\](?:[ \t]+([^\n]*))?(?:\n([\s\S]*))?$/i;
const DETAILS_SINGLE_RE = /^\s*<details(\b[^>]*)>([\s\S]*?)<\/details>\s*$/i;
const DETAILS_OPEN_RE = /^\s*<details(\b[^>]*)>([\s\S]*)$/i;
const DETAILS_CLOSE_RE = /<\/details>/i;
const SUMMARY_RE = /<summary[^>]*>([\s\S]*?)<\/summary>/i;
const REFERENCE_DEF_RE = /^[ \t>]*\[(?!\^)[^\]\n]+\]:/m;
const OPEN_ATTR_RE = /(?:^|\s)open(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+))?(?=\s|$)/i;

const PATH_LIKE_RE = new RegExp(
    '^(?:\\.\\.?\\/|'
    + '[A-Za-z0-9_.-]+\\/)[A-Za-z0-9_./@-]+(?::\\d+(?::\\d+)?)?$'
    + '|^[A-Za-z0-9_.-]+\\.[A-Za-z0-9]{1,8}:\\d+(?::\\d+)?$',
);
const SYMBOL_LIKE_RE = /^[A-Za-z_$][A-Za-z0-9_$]*(?:(?:\.|::)[A-Za-z0-9_$]+)*$/;
const PLAIN_PATH_RE = new RegExp(
    '(?<![\\w:/\\\\])('
    + '(?:\\.\\.?\\/|[A-Za-z0-9_-]+\\/)+[A-Za-z0-9_.-]+\\.[A-Za-z0-9]{1,8}(?::\\d+(?::\\d+)?)?'
    + '|[A-Z][A-Za-z0-9_]*\\.[A-Za-z]{1,6}:\\d+(?::\\d+)?'
    + ')',
    'g',
);

/** Renders Markdown via `marked`'s lexer into a safe React AST (never using `dangerouslySetInnerHTML`
 *  for standard Markdown), with streaming updates (throttled Markdown renders that re-lex only the
 *  last block, plus fading-in plain text between them), sealed-block `React.memo` caching,
 *  pluggable renderers, quasi-markdown callouts, footnotes (definitions collapsed in place, notes
 *  shown on hovering a reference), clickable paths/symbols, post-processors, left-gutter controls,
 *  and right-margin notes. */
export const MarkdownView = reactive(function MarkdownView(p: MarkdownViewProps) {
    const config = useChatConfig();
    const { markdown, spans } = useStreamedText(
        p.text,
        Boolean(p.streaming),
        p.streamRenderIntervalMs ?? config.streamRenderIntervalMs ?? 500,
        p.streamSpanIntervalMs ?? config.streamSpanIntervalMs ?? 100,
    );

    const mergedRenderers = useMemo<MarkdownRenderers>(() => {
        if (!config.markdownRenderers && !p.renderers) {
            return {};
        }
        return { ...config.markdownRenderers, ...p.renderers };
    }, [config.markdownRenderers, p.renderers]);

    const mergedPostProcessors = useMemo<readonly TextPostProcessor[]>(() => {
        const fromConfig = config.postProcessors ?? EMPTY_POST_PROCESSORS;
        const fromProps = p.postProcessors ?? EMPTY_POST_PROCESSORS;
        if (fromConfig.length === 0) {
            return fromProps;
        }
        if (fromProps.length === 0) {
            return fromConfig;
        }
        return [...fromConfig, ...fromProps];
    }, [config.postProcessors, p.postProcessors]);

    const blocks = useBlocks(markdown);
    const footnotes = useFootnotes(blocks);
    const last = blocks.at(-1);
    const startsBlock = !last || (/\n[ \t]*\n\s*$/.test(markdown) && !isUnclosed(last));
    const continuesParagraph = !startsBlock && last?.kind === 'token' && last.token.type === 'paragraph';
    const pending = useMemo(() => spans.length > 0 && (
        <>
            {continuesParagraph && /\s$/.test(markdown) && ' '}
            {spans.map(span => (
                <span key={span.start} className="arc-md-fresh">{span.text}</span>
            ))}
        </>
    ), [spans, markdown]);
    const shownBlocks = pending && startsBlock ? [...blocks, EMPTY_PARAGRAPH] : blocks;

    const notesByBlock = useMemo(() => {
        const map = new Map<string, MarginNote[]>();
        if (!p.notes || p.notes.length === 0) {
            return map;
        }
        for (const note of p.notes) {
            if (note.turnId !== p.turnId) {
                continue;
            }
            const list = map.get(note.blockKey);
            if (list) {
                list.push(note);
            } else {
                map.set(note.blockKey, [note]);
            }
        }
        return map;
    }, [p.notes, p.turnId]);

    const priorTurns = p.priorAssistantTurns ?? EMPTY_PRIOR_TURNS;
    const enableBlockControls = p.enableBlockControls !== false;

    return (
        <div {...makePartProps(p, cx('arc-markdown', p.streaming && 'arc-markdown-streaming'))}>
            {shownBlocks.map((block, index) => {
                const blockKey = `${p.blockKeyPrefix ?? ''}b${index}`;
                const isLast = index === shownBlocks.length - 1;
                const sealed = !p.streaming || !isLast;
                const annotation = p.annotations?.[blockKey]
                    ?? p.annotations?.[`${p.turnId}:${blockKey}`];
                const blockNotes = notesByBlock.get(blockKey);
                return (
                    <MemoMarkdownBlock
                        key={blockKey}
                        block={block}
                        pending={isLast && (startsBlock || continuesParagraph) ? pending || undefined : undefined}
                        raw={block.raw}
                        blockKey={blockKey}
                        sealed={sealed}
                        turnId={p.turnId}
                        turnIndex={p.turnIndex}
                        priorAssistantTurns={priorTurns}
                        renderers={mergedRenderers}
                        postProcessors={mergedPostProcessors}
                        footnotes={footnotes}
                        annotation={annotation}
                        notes={blockNotes}
                        enableBlockControls={enableBlockControls}
                        onSetAnnotation={p.onSetAnnotation}
                        onAddNote={p.onAddNote}
                        onUpdateNote={p.onUpdateNote}
                        onDeleteNote={p.onDeleteNote}
                        onCopyNoteToChat={p.onCopyNoteToChat}
                        onClickPath={p.onClickPath}
                        onClickSymbol={p.onClickSymbol}
                    />
                );
            })}
        </div>
    );
});

const MemoMarkdownBlock = React.memo(MarkdownBlock, areBlockPropsEqual);

function MarkdownBlock(p: MarkdownBlockProps) {
    // Rendered rows depend on the renderers and callbacks too, so they are kept only while those stay
    const tableRows = useRef<{ deps: readonly unknown[]; rows: Map<string, ParsedRow> }>(undefined);
    const rowDeps = [p.renderers, p.footnotes, p.onClickPath, p.onClickSymbol];
    const prevRows = tableRows.current && sameArray(tableRows.current.deps, rowDeps)
        ? tableRows.current.rows
        : new Map<string, ParsedRow>();
    const ctx: RenderContext = {
        pending: p.pending,
        tableRows: p.sealed ? undefined : { prev: prevRows, next: new Map() },
        turnId: p.turnId,
        turnIndex: p.turnIndex,
        blockKey: p.blockKey,
        sealed: p.sealed,
        priorAssistantTurns: p.priorAssistantTurns,
        renderers: p.renderers,
        postProcessors: p.postProcessors,
        footnotes: p.footnotes,
        onClickPath: p.onClickPath,
        onClickSymbol: p.onClickSymbol,
    };

    const content = renderAstBlock(p.block, ctx);
    tableRows.current = ctx.tableRows && { deps: rowDeps, rows: ctx.tableRows.next };
    if (!p.enableBlockControls) {
        return <div className="arc-md-block" data-block-key={p.blockKey}>{content}</div>;
    }

    const isCollapsed = Boolean(p.annotation?.collapsed);
    const hiddenSize = isCollapsed ? measureTextSize(p.raw) : undefined;
    const collapsedPreview = extractBlockPreview(p.block);
    const marginNotesNode = p.notes && p.notes.length > 0 ? (
        <MarginNotes
            notes={p.notes}
            onUpdateNote={p.onUpdateNote}
            onDeleteNote={p.onDeleteNote}
            onCopyToChat={p.onCopyNoteToChat}
        />
    ) : undefined;

    return (
        <BlockGutter
            className="arc-md-block"
            annotation={p.annotation}
            hiddenSize={hiddenSize}
            collapsedPreview={collapsedPreview}
            originalText={p.raw.trimEnd()}
            onChangeAnnotation={p.onSetAnnotation
                ? patch => p.onSetAnnotation?.(p.blockKey, patch)
                : undefined}
            onAddNote={p.onAddNote ? () => p.onAddNote?.(p.blockKey) : undefined}
            marginNotes={marginNotesNode}
        >
            {content}
        </BlockGutter>
    );
}

/** Splits streaming `text` into Markdown to render, updated every `renderMs` and right after
 *  each newline, and the text after it, revealed in spans every `spanMs`. */
function useStreamedText(text: string, streaming: boolean, renderMs: number, spanMs: number): StreamedText {
    const [shown, setShown] = useState<StreamedText>({ markdown: text, spans: EMPTY_SPANS });
    const shownRef = useRef(shown);
    const latestText = useRef(text);
    const lastRender = useRef({ markdown: Date.now(), span: 0 });
    const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
    latestText.current = text;

    useEffect(() => {
        if (streaming) {
            update();
        } else {
            show({ markdown: text, spans: EMPTY_SPANS });
        }
    }, [text, streaming, renderMs, spanMs]);

    useEffect(() => () => clearTimeout(timer.current), []);

    return streaming ? shown : { markdown: text, spans: EMPTY_SPANS };

    function update() {
        clearTimeout(timer.current);
        const text = latestText.current;
        const { markdown, spans } = shownRef.current;
        const now = Date.now();
        const times = lastRender.current;
        const lastSpan = spans.at(-1);
        let shownEnd = lastSpan ? lastSpan.start + lastSpan.text.length : markdown.length;
        if (text === markdown || !text.startsWith(markdown) || text.length < shownEnd
            || text.includes('\n', markdown.length) || now - times.markdown >= renderMs) {
            times.markdown = now;
            show({ markdown: text, spans: EMPTY_SPANS });
            return;
        }
        if (text.length > shownEnd && now - times.span >= spanMs) {
            times.span = now;
            show({ markdown, spans: [...spans, { start: shownEnd, text: text.slice(shownEnd) }] });
            shownEnd = text.length;
        }
        const nextRender = times.markdown + renderMs;
        const wakeAt = text.length > shownEnd ? Math.min(times.span + spanMs, nextRender) : nextRender;
        timer.current = setTimeout(update, Math.max(0, wakeAt - now));
    }

    function show(next: StreamedText) {
        clearTimeout(timer.current);
        const prev = shownRef.current;
        if (next.markdown !== prev.markdown || next.spans !== prev.spans) {
            shownRef.current = next;
            setShown(next);
        }
    }
}

/** Parses `text` into top-level blocks. When `text` extends the text parsed last time, it keeps
 *  the blocks before the last blank line that starts a block (appended text can merge a block
 *  only into the block right before it) and re-lexes from there, unless reference definitions
 *  in the kept text could apply to links after it. */
function useBlocks(text: string): AstBlock[] {
    const parsed = useRef<{ text: string; blocks: AstBlock[] }>(undefined);
    return useMemo(() => {
        const source = text.replace(/\r\n?/g, '\n'); // like marked, so offsets match
        const prev = parsed.current;
        let blocks: AstBlock[] | undefined;
        if (prev && source.startsWith(prev.text)) {
            let i = prev.blocks.length - 1;
            while (i > 0 && !followsBlankLine(source, prev.blocks[i].start)) {
                i--;
            }
            const cut = prev.blocks[i];
            if (cut && source.startsWith(cut.raw, cut.start) && !REFERENCE_DEF_RE.test(source.slice(0, cut.start))) {
                blocks = [...prev.blocks.slice(0, i), ...parseTopLevelBlocks(source.slice(cut.start), cut.start)];
            }
        }
        blocks ??= parseTopLevelBlocks(source, 0);
        parsed.current = { text: source, blocks };
        return blocks;
    }, [text]);
}

/** Collects the footnote definitions in `blocks`, at any depth, returning the same map while
 *  their tokens are unchanged so that sealed blocks re-render only when a definition changes. */
function useFootnotes(blocks: readonly AstBlock[]): FootnoteMap {
    const cache = useRef<{ defs: FootnoteDefToken[]; map: FootnoteMap }>(undefined);
    const defs: FootnoteDefToken[] = [];
    collectFootnoteDefs(blocks.flatMap(block => (block.kind === 'token' ? [block.token] : block.tokens)), defs);
    if (!cache.current || !sameArray(cache.current.defs, defs)) {
        cache.current = { defs, map: new Map(defs.map(def => [def.label, def.tokens])) };
    }
    return cache.current.map;
}

function collectFootnoteDefs(tokens: readonly Token[], out: FootnoteDefToken[]) {
    for (const token of tokens) {
        if (isFootnoteDef(token)) {
            out.push(token);
        }
        const children: Token[] | undefined = token.type === 'list' ? token.items
            : 'tokens' in token ? token.tokens : undefined;
        if (children) {
            collectFootnoteDefs(children, out);
        }
    }
}

function areBlockPropsEqual(prev: MarkdownBlockProps, next: MarkdownBlockProps): boolean {
    if (
        prev.blockKey !== next.blockKey
        || prev.raw !== next.raw
        || prev.pending !== next.pending
        || prev.sealed !== next.sealed
        || prev.turnId !== next.turnId
        || prev.turnIndex !== next.turnIndex
        || prev.enableBlockControls !== next.enableBlockControls
        || prev.priorAssistantTurns !== next.priorAssistantTurns
        || prev.footnotes !== next.footnotes
        || prev.onSetAnnotation !== next.onSetAnnotation
        || prev.onAddNote !== next.onAddNote
        || prev.onUpdateNote !== next.onUpdateNote
        || prev.onDeleteNote !== next.onDeleteNote
        || prev.onCopyNoteToChat !== next.onCopyNoteToChat
        || prev.onClickPath !== next.onClickPath
        || prev.onClickSymbol !== next.onClickSymbol
    ) {
        return false;
    }
    if (!sameAnnotation(prev.annotation, next.annotation)) {
        return false;
    }
    if (!sameNotes(prev.notes, next.notes)) {
        return false;
    }
    if (!sameRenderers(prev.renderers, next.renderers)) {
        return false;
    }
    if (!sameArray(prev.postProcessors, next.postProcessors)) {
        return false;
    }
    return true;
}

function sameAnnotation(a?: BlockAnnotation, b?: BlockAnnotation): boolean {
    if (a === b) {
        return true;
    }
    return Boolean(a?.collapsed) === Boolean(b?.collapsed)
        && a?.size === b?.size
        && a?.highlight === b?.highlight
        && Boolean(a?.wordWrap) === Boolean(b?.wordWrap);
}

function sameNotes(a?: readonly MarginNote[], b?: readonly MarginNote[]): boolean {
    if (a === b) {
        return true;
    }
    const lenA = a?.length ?? 0;
    const lenB = b?.length ?? 0;
    if (lenA !== lenB) {
        return false;
    }
    for (let i = 0; i < lenA; i++) {
        const na = a![i];
        const nb = b![i];
        if (na.id !== nb.id || na.text !== nb.text || na.copiedToChat !== nb.copiedToChat) {
            return false;
        }
    }
    return true;
}

function sameRenderers(a: MarkdownRenderers, b: MarkdownRenderers): boolean {
    if (a === b) {
        return true;
    }
    return a.table === b.table
        && a.heading === b.heading
        && a.code === b.code
        && a.codespan === b.codespan
        && a.link === b.link
        && a.callout === b.callout
        && a.inlineHtml === b.inlineHtml;
}

function sameArray<T>(a: readonly T[], b: readonly T[]): boolean {
    if (a === b) {
        return true;
    }
    if (a.length !== b.length) {
        return false;
    }
    for (let i = 0; i < a.length; i++) {
        if (a[i] !== b[i]) {
            return false;
        }
    }
    return true;
}

/** Parses `text`, which starts at offset `base` of the whole text, into top-level blocks. */
function parseTopLevelBlocks(text: string, base: number): AstBlock[] {
    if (!text) {
        return [];
    }
    const blocks: AstBlock[] = [];
    const lines = text.split('\n');
    const lineStarts: number[] = [];
    let offset = base;
    for (const line of lines) {
        lineStarts.push(offset);
        offset += line.length + 1;
    }
    const mdBuffer: string[] = [];
    let mdStart = base;
    let codeFenceChar = '';
    let codeFenceLen = 0;

    let i = 0;
    while (i < lines.length) {
        const line = lines[i];
        const fenceMatch = CODE_FENCE_RE.exec(line);
        if (fenceMatch) {
            const fence = fenceMatch[2];
            if (!codeFenceChar) {
                codeFenceChar = fence[0];
                codeFenceLen = fence.length;
            } else if (fence[0] === codeFenceChar && fence.length >= codeFenceLen) {
                codeFenceChar = '';
                codeFenceLen = 0;
            }
            bufferLine(i);
            i++;
            continue;
        }

        if (!codeFenceChar) {
            const openMatch = DIRECTIVE_OPEN_RE.exec(line.trimEnd());
            if (openMatch) {
                flushMarkdown();
                const start = lineStarts[i];
                const calloutKind = openMatch[1].toLowerCase() as CalloutKind;
                const title = openMatch[2]?.trim() || undefined;
                const rawLines: string[] = [line];
                const bodyLines: string[] = [];
                let innerFenceChar = '';
                let innerFenceLen = 0;
                i++;
                while (i < lines.length) {
                    const bodyLine = lines[i];
                    const innerFence = CODE_FENCE_RE.exec(bodyLine);
                    if (innerFence) {
                        const f = innerFence[2];
                        if (!innerFenceChar) {
                            innerFenceChar = f[0];
                            innerFenceLen = f.length;
                        } else if (f[0] === innerFenceChar && f.length >= innerFenceLen) {
                            innerFenceChar = '';
                            innerFenceLen = 0;
                        }
                    }
                    rawLines.push(bodyLine);
                    if (!innerFenceChar && DIRECTIVE_CLOSE_RE.test(bodyLine)) {
                        i++;
                        break;
                    }
                    bodyLines.push(bodyLine);
                    i++;
                }
                const bodyMd = bodyLines.join('\n');
                blocks.push({
                    kind: 'callout',
                    raw: rawLines.join('\n'),
                    start,
                    calloutKind,
                    title,
                    defaultOpen: calloutKind !== 'details',
                    tokens: bodyMd.trim() ? lex(bodyMd) : [],
                });
                continue;
            }
        }

        bufferLine(i);
        i++;
    }

    flushMarkdown();
    return blocks;

    function bufferLine(index: number) {
        if (mdBuffer.length === 0) {
            mdStart = lineStarts[index];
        }
        mdBuffer.push(lines[index]);
    }

    function flushMarkdown() {
        if (mdBuffer.length === 0) {
            return;
        }
        const chunk = mdBuffer.join('\n');
        mdBuffer.length = 0;
        if (chunk.trim().length > 0) {
            blocks.push(...lexMarkdownBlocks(chunk, mdStart));
        }
    }
}

function lexMarkdownBlocks(markdown: string, base: number): AstBlock[] {
    const tokens = lex(markdown);
    const tokenStarts: number[] = [];
    let offset = base;
    for (const token of tokens) {
        tokenStarts.push(offset);
        offset += token.raw.length;
    }
    const out: AstBlock[] = [];
    let i = 0;

    while (i < tokens.length) {
        const token = tokens[i];
        if (!isArcToken(token)) {
            i++;
            continue;
        }
        if (token.type === 'space' || token.type === 'def') {
            i++;
            continue;
        }
        if (token.type === 'html') {
            const detailsResult = tryConsumeDetailsBlock(tokens, i, tokenStarts[i]);
            if (detailsResult) {
                out.push(detailsResult.block);
                i = detailsResult.nextIndex;
                continue;
            }
        }
        if (token.type === 'blockquote') {
            const alert = tryParseGithubAlert(token, tokenStarts[i]);
            if (alert) {
                out.push(alert);
                i++;
                continue;
            }
        }
        out.push({ kind: 'token', raw: token.raw, start: tokenStarts[i], token });
        i++;
    }
    return out;
}

function tryConsumeDetailsBlock(
    tokens: readonly Token[],
    startIndex: number,
    start: number,
): { block: AstBlock; nextIndex: number } | undefined {
    const first = tokens[startIndex];
    if (!isArcToken(first) || first.type !== 'html') {
        return undefined;
    }

    const singleMatch = DETAILS_SINGLE_RE.exec(first.text);
    if (singleMatch) {
        const attrs = singleMatch[1] ?? '';
        const inner = singleMatch[2] ?? '';
        const { title, rest } = extractSummary(inner);
        return {
            block: {
                kind: 'callout',
                raw: first.raw,
                start,
                calloutKind: 'details',
                title,
                defaultOpen: OPEN_ATTR_RE.test(attrs),
                tokens: rest.trim() ? lex(rest) : [],
            },
            nextIndex: startIndex + 1,
        };
    }

    const openMatch = DETAILS_OPEN_RE.exec(first.text);
    if (!openMatch) {
        return undefined;
    }

    const attrs = openMatch[1] ?? '';
    let title: string | undefined;
    const rawParts: string[] = [first.raw];
    const bodyTokens: Token[] = [];

    const firstInner = extractSummary(openMatch[2] ?? '');
    if (firstInner.title !== undefined) {
        title = firstInner.title;
    }
    if (firstInner.rest.trim()) {
        bodyTokens.push(...lex(firstInner.rest));
    }

    let i = startIndex + 1;
    while (i < tokens.length) {
        const current = tokens[i];
        rawParts.push(current.raw);
        if (isArcToken(current) && current.type === 'html') {
            if (title === undefined && SUMMARY_RE.test(current.text)) {
                const extracted = extractSummary(current.text);
                title = extracted.title;
                if (DETAILS_CLOSE_RE.test(extracted.rest)) {
                    const beforeClose = extracted.rest.replace(DETAILS_CLOSE_RE, '').trim();
                    if (beforeClose) {
                        bodyTokens.push(...lex(beforeClose));
                    }
                    i++;
                    break;
                }
                if (extracted.rest.trim()) {
                    bodyTokens.push(...lex(extracted.rest));
                }
                i++;
                continue;
            }
            if (DETAILS_CLOSE_RE.test(current.text)) {
                const beforeClose = current.text.replace(DETAILS_CLOSE_RE, '').trim();
                if (beforeClose) {
                    bodyTokens.push(...lex(beforeClose));
                }
                i++;
                break;
            }
        }
        bodyTokens.push(current);
        i++;
    }

    return {
        block: {
            kind: 'callout',
            raw: rawParts.join(''),
            start,
            calloutKind: 'details',
            title,
            defaultOpen: OPEN_ATTR_RE.test(attrs),
            tokens: bodyTokens,
        },
        nextIndex: i,
    };
}

function extractSummary(html: string): { title?: string; rest: string } {
    const match = SUMMARY_RE.exec(html);
    if (!match) {
        return { rest: html };
    }
    const title = match[1].replace(/<[^>]+>/g, '').trim() || undefined;
    const rest = html.slice(0, match.index) + html.slice(match.index + match[0].length);
    return { title, rest };
}

function tryParseGithubAlert(token: Tokens.Blockquote, start: number): AstBlock | undefined {
    const first = token.tokens[0];
    if (!first || !isArcToken(first) || first.type !== 'paragraph') {
        return undefined;
    }
    const match = GITHUB_ALERT_RE.exec(first.text.trimStart());
    if (!match) {
        return undefined;
    }
    const calloutKind = match[1].toLowerCase() as CalloutKind;
    const sameLine = match[2]?.trim();
    const afterNewline = match[3];
    const tailTokens = token.tokens.slice(1);

    let title: string | undefined;
    const bodyTokens: Token[] = [];

    if (afterNewline !== undefined) {
        title = sameLine || undefined;
        if (afterNewline.trim()) {
            bodyTokens.push(...lex(afterNewline));
        }
    } else if (sameLine) {
        if (tailTokens.length > 0) {
            title = sameLine;
        } else {
            bodyTokens.push(...lex(sameLine));
        }
    }
    bodyTokens.push(...tailTokens);

    return {
        kind: 'callout',
        raw: token.raw,
        start,
        calloutKind,
        title,
        defaultOpen: true,
        tokens: bodyTokens,
    };
}

function renderAstBlock(block: AstBlock, ctx: RenderContext): ReactNode {
    if (block.kind === 'callout') {
        return renderCallout(block, ctx);
    }
    return renderBlockToken(block.token, ctx, 'root');
}

function renderCallout(
    block: Extract<AstBlock, { kind: 'callout' }>,
    ctx: RenderContext,
): ReactNode {
    const children = renderBlockTokenList(block.tokens, ctx, 'callout');
    const fallback = () => {
        if (block.calloutKind === 'details') {
            return (
                <details
                    className="arc-callout arc-callout-details"
                    data-callout="details"
                    open={block.defaultOpen || undefined}
                >
                    <summary className="arc-callout-summary">
                        {block.title ?? t('Details')}
                    </summary>
                    <div className="arc-callout-body">{children}</div>
                </details>
            );
        }
        return (
            <div
                className={cx('arc-callout', `arc-callout-${block.calloutKind}`)}
                data-callout={block.calloutKind}
            >
                <div className="arc-callout-title">
                    {block.title ?? getDefaultCalloutTitle(block.calloutKind)}
                </div>
                <div className="arc-callout-body">{children}</div>
            </div>
        );
    };

    if (ctx.renderers.callout) {
        return ctx.renderers.callout(
            {
                kind: block.calloutKind,
                title: block.title,
                defaultOpen: block.defaultOpen,
                children,
            },
            fallback,
        );
    }
    return fallback();
}

function renderBlockTokenList(
    tokens: readonly Token[],
    ctx: RenderContext,
    keyPrefix: string,
): ReactNode[] {
    const out: ReactNode[] = [];
    for (let i = 0; i < tokens.length; i++) {
        const token = tokens[i];
        if (!isArcToken(token) || token.type === 'space' || token.type === 'def') {
            continue;
        }
        out.push(
            <React.Fragment key={`${keyPrefix}-${i}`}>
                {renderBlockToken(token, ctx, `${keyPrefix}-${i}`)}
            </React.Fragment>,
        );
    }
    return out;
}

function renderBlockToken(token: ArcToken, ctx: RenderContext, keyPrefix: string): ReactNode {
    switch (token.type) {
        case 'paragraph':
            return (
                <p className="arc-md-p">
                    {renderInlineTokens(token.tokens, ctx, keyPrefix)}
                    {keyPrefix === 'root' && ctx.pending}
                </p>
            );

        case 'heading': {
            const depth = Math.min(6, Math.max(1, token.depth));
            const children = renderInlineTokens(token.tokens, ctx, keyPrefix);
            const fallback = () => renderHeadingElement(depth, children);
            if (ctx.renderers.heading) {
                return ctx.renderers.heading({ depth, text: token.text, children }, fallback);
            }
            return fallback();
        }

        case 'code': {
            const lang = token.lang?.trim() || undefined;
            const fallback = () => (
                <pre className="arc-code-block" data-lang={lang}>
                    <code className={lang ? `language-${lang}` : undefined}>{token.text}</code>
                </pre>
            );
            if (ctx.renderers.code) {
                return ctx.renderers.code({ code: token.text, lang }, fallback);
            }
            return fallback();
        }

        case 'blockquote':
            return (
                <blockquote className="arc-md-blockquote">
                    {renderBlockTokenList(token.tokens, ctx, `${keyPrefix}-bq`)}
                </blockquote>
            );

        case 'list': {
            const items = token.items.map((item, idx) => renderListItem(item, ctx, `${keyPrefix}-li-${idx}`));
            if (token.ordered) {
                const start = typeof token.start === 'number' && token.start !== 1 ? token.start : undefined;
                return <ol className="arc-md-ol" start={start}>{items}</ol>;
            }
            return <ul className="arc-md-ul">{items}</ul>;
        }

        case 'table':
            return renderTableToken(token, ctx, keyPrefix);

        case 'hr':
            return <hr className="arc-md-hr" />;

        case 'footnoteDef':
            return (
                <details className="arc-footnote" data-footnote={token.label}>
                    <summary className="arc-footnote-summary">
                        <sup className="arc-footnote-label">{token.label}</sup>
                        <span className="arc-footnote-preview">{extractTokensText(token.tokens)}</span>
                    </summary>
                    <div className="arc-footnote-body">
                        {renderBlockTokenList(token.tokens, ctx, `${keyPrefix}-fn`)}
                    </div>
                </details>
            );

        case 'html': {
            const fallback = () => <pre className="arc-md-raw-html">{token.text}</pre>;
            if (ctx.renderers.inlineHtml) {
                return ctx.renderers.inlineHtml({ html: token.text }, fallback);
            }
            return fallback();
        }

        case 'text':
            if (token.tokens && token.tokens.length > 0) {
                return <>{renderInlineTokens(token.tokens, ctx, keyPrefix)}</>;
            }
            return <>{renderTextWithAdornments(token.text, ctx, keyPrefix)}</>;

        default:
            return renderInlineToken(token, ctx, keyPrefix);
    }
}

function renderListItem(item: Tokens.ListItem, ctx: RenderContext, key: string): ReactNode {
    return (
        <li key={key} className={cx('arc-md-li', item.task && 'arc-md-task-item')}>
            {item.task && (
                <input
                    type="checkbox"
                    className="arc-md-checkbox"
                    checked={Boolean(item.checked)}
                    readOnly
                    disabled
                />
            )}
            {renderBlockTokenList(item.tokens, ctx, key)}
        </li>
    );
}

function renderTableToken(token: Tokens.Table, ctx: RenderContext, keyPrefix: string): ReactNode {
    const parsed: ParsedMarkdownTable = {
        headers: token.header.map((cell, colIdx) => ({
            raw: cell.text,
            content: renderInlineTokens(cell.tokens, ctx, `${keyPrefix}-th-${colIdx}`),
        })),
        align: token.align,
        rows: token.rows.map((row, rowIdx) => {
            const key = [keyPrefix, rowIdx, ...row.map(cell => cell.text)].join('\0');
            const parsed = ctx.tableRows?.prev.get(key) ?? row.map((cell, colIdx) => ({
                raw: cell.text,
                content: renderInlineTokens(cell.tokens, ctx, `${keyPrefix}-td-${rowIdx}-${colIdx}`),
            }));
            ctx.tableRows?.next.set(key, parsed);
            return parsed;
        }),
    };

    const fallback = () => (
        <div className="arc-table-wrap">
            <table className="arc-table">
                <thead>
                    <tr>
                        {parsed.headers.map((header, colIdx) => (
                            <th key={colIdx} style={alignStyle(parsed.align[colIdx])}>
                                {header.content}
                            </th>
                        ))}
                    </tr>
                </thead>
                <tbody>
                    {parsed.rows.map((row, rowIdx) => (
                        <tr key={rowIdx}>
                            {row.map((cell, colIdx) => (
                                <td key={colIdx} style={alignStyle(parsed.align[colIdx])}>
                                    {cell.content}
                                </td>
                            ))}
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    );

    if (ctx.renderers.table) {
        return ctx.renderers.table(parsed, fallback);
    }
    return fallback();
}

function renderInlineTokens(
    tokens: readonly Token[],
    ctx: RenderContext,
    keyPrefix: string,
): ReactNode[] {
    const out: ReactNode[] = [];
    for (let i = 0; i < tokens.length; i++) {
        const token = tokens[i];
        if (!isArcToken(token)) {
            continue;
        }
        out.push(
            <React.Fragment key={`${keyPrefix}-in-${i}`}>
                {renderInlineToken(token, ctx, `${keyPrefix}-in-${i}`)}
            </React.Fragment>,
        );
    }
    return out;
}

function renderInlineToken(token: ArcToken, ctx: RenderContext, keyPrefix: string): ReactNode {
    switch (token.type) {
        case 'text':
            if (token.tokens && token.tokens.length > 0) {
                return renderInlineTokens(token.tokens, ctx, keyPrefix);
            }
            return renderTextWithAdornments(token.text, ctx, keyPrefix);

        case 'escape':
            return token.text;

        case 'strong':
            return <strong>{renderInlineTokens(token.tokens, ctx, keyPrefix)}</strong>;

        case 'em':
            return <em>{renderInlineTokens(token.tokens, ctx, keyPrefix)}</em>;

        case 'del':
            return <del>{renderInlineTokens(token.tokens, ctx, keyPrefix)}</del>;

        case 'br':
            return <br />;

        case 'codespan':
            return renderCodespan(token.text, ctx);

        case 'link': {
            const href = sanitizeHref(token.href);
            const title = token.title ?? undefined;
            const children = renderInlineTokens(token.tokens, ctx, keyPrefix);
            const fallback = () => (
                <a
                    className="arc-md-link"
                    href={href}
                    title={title}
                    target="_blank"
                    rel="noopener noreferrer"
                >
                    {children}
                </a>
            );
            if (ctx.renderers.link) {
                return ctx.renderers.link({ href, title, children }, fallback);
            }
            return fallback();
        }

        case 'image':
            return (
                <img
                    className="arc-md-image"
                    src={sanitizeImageSrc(token.href)}
                    alt={token.text}
                    title={token.title ?? undefined}
                />
            );

        case 'footnoteRef': {
            const note = ctx.footnotes.get(token.label);
            if (!note) {
                return token.raw;
            }
            return <FootnoteRef label={token.label} renderNote={() => renderBlockTokenList(note, ctx, keyPrefix)} />;
        }

        case 'inlineFootnote':
            return (
                <FootnoteRef label={t('footnote')} renderNote={() => renderInlineTokens(token.tokens, ctx, keyPrefix)} />
            );

        case 'html': {
            const fallback = () => <span className="arc-md-raw-html">{token.text}</span>;
            if (ctx.renderers.inlineHtml) {
                return ctx.renderers.inlineHtml({ html: token.text }, fallback);
            }
            return fallback();
        }

        default:
            return 'text' in token && typeof token.text === 'string' ? token.text : null;
    }
}

function renderCodespan(text: string, ctx: RenderContext): ReactNode {
    const fallback = () => {
        const pathLike = isPathLike(text);
        const symbolLike = !pathLike && isSymbolLike(text);

        if (pathLike && ctx.onClickPath) {
            return renderClickableCode(text, 'arc-codespan-path', () => ctx.onClickPath?.(text));
        }
        if (symbolLike && ctx.onClickSymbol) {
            return renderClickableCode(text, 'arc-codespan-symbol', () => ctx.onClickSymbol?.(text));
        }
        if (pathLike && ctx.onClickSymbol) {
            return renderClickableCode(text, 'arc-codespan-path', () => ctx.onClickSymbol?.(text));
        }
        return <code className="arc-codespan">{text}</code>;
    };

    if (ctx.renderers.codespan) {
        return ctx.renderers.codespan(
            { text, onClickSymbol: ctx.onClickSymbol, onClickPath: ctx.onClickPath },
            fallback,
        );
    }
    return fallback();
}

function renderClickableCode(text: string, kindClass: string, onActivate: () => void): ReactNode {
    return (
        <code
            className={cx('arc-codespan arc-codespan-clickable', kindClass)}
            role="button"
            tabIndex={0}
            onClick={onActivate}
            onKeyDown={e => {
                if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onActivate();
                }
            }}
        >
            {text}
        </code>
    );
}

function renderTextWithAdornments(text: string, ctx: RenderContext, keyPrefix: string): ReactNode {
    if (!text) {
        return null;
    }

    const spans = ctx.sealed && ctx.postProcessors.length > 0
        ? collectPostProcessSpans(text, ctx)
        : [];

    if (spans.length === 0) {
        return ctx.onClickPath ? renderPlainPaths(text, ctx.onClickPath, keyPrefix) : text;
    }

    const nodes: ReactNode[] = [];
    let cursor = 0;
    for (let i = 0; i < spans.length; i++) {
        const span = spans[i];
        if (span.start > cursor) {
            const plain = text.slice(cursor, span.start);
            nodes.push(
                <React.Fragment key={`${keyPrefix}-p-${i}`}>
                    {ctx.onClickPath ? renderPlainPaths(plain, ctx.onClickPath, `${keyPrefix}-p-${i}`) : plain}
                </React.Fragment>,
            );
        }
        nodes.push(
            <span
                key={`${keyPrefix}-s-${i}`}
                className={span.className}
                title={span.title}
                data-postprocess-kind={span.kind}
            >
                {text.slice(span.start, span.end)}
            </span>,
        );
        cursor = span.end;
    }
    if (cursor < text.length) {
        const tail = text.slice(cursor);
        nodes.push(
            <React.Fragment key={`${keyPrefix}-tail`}>
                {ctx.onClickPath ? renderPlainPaths(tail, ctx.onClickPath, `${keyPrefix}-tail`) : tail}
            </React.Fragment>,
        );
    }
    return nodes;
}

function collectPostProcessSpans(text: string, ctx: RenderContext): PostProcessSpan[] {
    const raw: PostProcessSpan[] = [];
    for (const processor of ctx.postProcessors) {
        const found = processor.process({
            turnId: ctx.turnId,
            turnIndex: ctx.turnIndex,
            blockKey: ctx.blockKey,
            text,
            priorAssistantTurns: ctx.priorAssistantTurns,
        });
        for (const span of found) {
            if (span.start >= 0 && span.end > span.start && span.end <= text.length) {
                raw.push(span);
            }
        }
    }
    if (raw.length <= 1) {
        return raw;
    }
    raw.sort((a, b) => a.start - b.start || (b.end - b.start) - (a.end - a.start));
    const merged: PostProcessSpan[] = [];
    let lastEnd = 0;
    for (const span of raw) {
        if (span.start >= lastEnd) {
            merged.push(span);
            lastEnd = span.end;
        }
    }
    return merged;
}

function renderPlainPaths(
    text: string,
    onClickPath: (path: string) => void,
    keyPrefix: string,
): ReactNode {
    PLAIN_PATH_RE.lastIndex = 0;
    let match = PLAIN_PATH_RE.exec(text);
    if (!match) {
        return text;
    }
    const parts: ReactNode[] = [];
    let lastIndex = 0;
    let idx = 0;
    while (match !== null) {
        if (match.index > lastIndex) {
            parts.push(text.slice(lastIndex, match.index));
        }
        const matchedPath = match[1];
        parts.push(
            <button
                key={`${keyPrefix}-path-${idx++}`}
                type="button"
                className="arc-path-link"
                onClick={() => onClickPath(matchedPath)}
            >
                {matchedPath}
            </button>,
        );
        lastIndex = match.index + matchedPath.length;
        match = PLAIN_PATH_RE.exec(text);
    }
    if (lastIndex < text.length) {
        parts.push(text.slice(lastIndex));
    }
    return parts;
}

function renderHeadingElement(depth: number, children: ReactNode): ReactNode {
    switch (depth) {
        case 1:
            return <h1 className="arc-md-h1">{children}</h1>;
        case 2:
            return <h2 className="arc-md-h2">{children}</h2>;
        case 3:
            return <h3 className="arc-md-h3">{children}</h3>;
        case 4:
            return <h4 className="arc-md-h4">{children}</h4>;
        case 5:
            return <h5 className="arc-md-h5">{children}</h5>;
        default:
            return <h6 className="arc-md-h6">{children}</h6>;
    }
}

function followsBlankLine(text: string, offset: number): boolean {
    return /\n[ \t]*\n[ \t]*$/.test(text.slice(Math.max(0, offset - 80), offset));
}

/** Whether `block` is a code fence or `:::` directive that hasn't closed yet. */
function isUnclosed(block: AstBlock): boolean {
    const lines = block.raw.trimEnd().split('\n');
    const close = lines.length > 1 ? lines[lines.length - 1].trim() : '';
    const fence = CODE_FENCE_RE.exec(lines[0])?.[2];
    if (fence) {
        return !(close.startsWith(fence) && /^([`~])\1*$/.test(close));
    }
    return DIRECTIVE_OPEN_RE.test(lines[0].trimEnd()) && !DIRECTIVE_CLOSE_RE.test(close);
}

function extractBlockPreview(block: AstBlock): string {
    if (block.kind === 'callout') {
        const heading = block.title ?? getDefaultCalloutTitle(block.calloutKind);
        const body = extractTokensText(block.tokens).replace(/\s+/g, ' ').trim();
        return body ? `${heading}: ${body}` : heading;
    }
    return extractTokenText(block.token).replace(/\s+/g, ' ').trim();
}

function extractTokensText(tokens: readonly Token[]): string {
    const parts: string[] = [];
    for (const token of tokens) {
        if (isArcToken(token)) {
            parts.push(extractTokenText(token));
        }
    }
    return parts.join(' ');
}

function extractTokenText(token: ArcToken): string {
    switch (token.type) {
        case 'paragraph':
        case 'heading':
        case 'strong':
        case 'em':
        case 'del':
        case 'link':
        case 'blockquote':
            return extractTokensText(token.tokens);
        case 'list':
            return token.items.map(item => extractTokensText(item.tokens)).join(' • ');
        case 'table':
            return token.header.map(c => c.text).join(' | ');
        case 'code':
        case 'codespan':
        case 'escape':
        case 'html':
            return token.text;
        case 'text':
            return token.tokens ? extractTokensText(token.tokens) : token.text;
        case 'image':
            return token.text;
        case 'footnoteDef':
            return `${token.label}: ${extractTokensText(token.tokens)}`;
        default:
            return token.raw;
    }
}

function getDefaultCalloutTitle(kind: CalloutKind): string {
    switch (kind) {
        case 'tip':
            return t('Tip');
        case 'warning':
            return t('Warning');
        case 'note':
            return t('Note');
        case 'important':
            return t('Important');
        case 'caution':
            return t('Caution');
        case 'details':
            return t('Details');
    }
}

function alignStyle(align: 'left' | 'center' | 'right' | null | undefined): React.CSSProperties | undefined {
    return align ? { textAlign: align } : undefined;
}

function isPathLike(text: string): boolean {
    if (!text || /\s/.test(text) || /^[a-z][a-z0-9+.-]*:\/\//i.test(text)) {
        return false;
    }
    return PATH_LIKE_RE.test(text);
}

function isSymbolLike(text: string): boolean {
    return text.length > 0 && SYMBOL_LIKE_RE.test(text);
}

function sanitizeHref(href: string): string {
    const trimmed = href.trim();
    const normalized = stripControlChars(trimmed);
    if (/^(?:javascript|vbscript|data):/i.test(normalized)) {
        return '#';
    }
    return trimmed;
}

function sanitizeImageSrc(src: string): string | undefined {
    const trimmed = src.trim();
    const normalized = stripControlChars(trimmed);
    if (/^(?:javascript|vbscript):/i.test(normalized)) {
        return undefined;
    }
    if (/^data:/i.test(normalized)) {
        const safeImageData = /^data:image\/(?:png|jpeg|jpg|gif|webp|avif|bmp|x-icon|vnd\.microsoft\.icon)[;,]/i;
        return safeImageData.test(normalized) ? trimmed : undefined;
    }
    return trimmed;
}

function stripControlChars(value: string): string {
    return value.replace(/[\u0000-\u001f\u007f\s]+/g, '');
}

function isFootnoteDef(token: Token): token is FootnoteDefToken {
    return token.type === 'footnoteDef';
}

function lex(markdown: string): Token[] {
    return markdownParser.lexer(markdown);
}

function isArcToken(token: Token): token is ArcToken {
    return KNOWN_TOKEN_TYPES.has(token.type);
}

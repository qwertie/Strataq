import { c, isHtmlHead, m, type ElementMouseEvent } from '@loyc/hydral/react';
import type {} from '@loyc/hydral-html';
import { Marked, type MarkedToken, type Token, type Tokens } from 'marked';
import React, { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';

import { useChatConfig } from '../config.js';
import { reactive } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import { t } from '../translation.js';
import type {
    BlockAnnotation, CalloutKind, MarginNote, MarkdownRenderers, ParsedMarkdownTable, PartStyle, TextDecoration,
} from '../types.js';
import { BlockGutter, measureTextSize } from './BlockGutter.js';
import { FootnoteRef } from './FootnoteRef.js';
import {
    FOOTNOTE_EXTENSIONS, FOOTNOTE_TOKEN_TYPES, type FootnoteDefToken, type FootnoteToken,
} from './footnotes.js';
import { MarginNotes } from './MarginNotes.js';
import { PlainTable } from './PlainTable.js';
import { Preformatted } from './Preformatted.js';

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
    renderers?: MarkdownRenderers;
    /** Marks on ranges of the text, e.g. of a turn's (`getTurnText`) with `decorationOffset`. */
    decorations?: readonly TextDecoration[];
    /** Where `text` starts in the text that `decorations` decorate (default: 0). */
    decorationOffset?: number;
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

/** A decoration of a block, with its range as offsets in the block's source. */
interface BlockDecoration {
    deco: TextDecoration;
    start: number;
    end: number;
}

/** Follows the rendering of a block through its source, to draw decorations over the pieces
 *  rendered from it. */
interface DecorationCursor {
    /** The block's source. */
    raw: string;
    /** The offset in `raw` after the last piece found. */
    pos: number;
    decorations: readonly BlockDecoration[];
    /** The decorations whose `after` was drawn. */
    shownAfter: Set<TextDecoration>;
    /** The decorations whose `replacement` was drawn. */
    shownReplacement: Set<TextDecoration>;
    /** The clickable decorations whose first piece, the one that keyboards can focus, was drawn. */
    shownTabStop: Set<TextDecoration>;
    /** Whether the current piece belongs to a link or another control. */
    isInControl?: boolean;
}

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
    renderers: MarkdownRenderers;
    /** Set while rendering a block with decorations. */
    decor?: DecorationCursor;
    footnotes: FootnoteMap;
    /** Whether to turn white space in paragraphs, such as line breaks, into single spaces, as
     *  CSS does, since heads without CSS show it as it is. */
    collapsesSpace?: boolean;
    onClickPath?: (path: string) => void;
    onClickSymbol?: (symbol: string) => void;
}

/** What drawing plain text needs. */
type PlainTextContext = Pick<RenderContext, 'decor' | 'collapsesSpace' | 'onClickPath'>;

interface MarkdownBlockProps {
    block: AstBlock;
    pending?: ReactNode;
    raw: string;
    blockKey: string;
    sealed: boolean;
    turnId: string;
    turnIndex: number;
    renderers: MarkdownRenderers;
    decorations: readonly BlockDecoration[];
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

const NO_DECORATIONS: readonly BlockDecoration[] = [];
const EMPTY_SPANS: StreamedText['spans'] = [];
/** Stands in for the paragraph that streamed text is starting after a blank line. */
const EMPTY_PARAGRAPH: AstBlock = {
    kind: 'token', raw: '', start: 0, token: { type: 'paragraph', raw: '', text: '', tokens: [] },
};
/** Inline tokens whose pieces are found in a block's source separately. */
const INLINE_CONTAINER_TYPES = new Set<string>(['strong', 'em', 'del', 'link']);
/** Controls that handle clicks instead of the decoration containing them or inside them. */
const OTHER_CONTROLS = 'a, button, input, [role="button"]:not(.arc-decoration-clickable)';
/** Characters that the lexer removes from the starts of lines, e.g. of list items. */
const LINE_PREFIX_CHARS = ' \t>';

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

    const blocks = useBlocks(markdown);
    const footnotes = useFootnotes(blocks);
    const last = blocks.at(-1);
    const startsBlock = !last || (/\n[ \t]*\n\s*$/.test(markdown) && !isUnclosed(last));
    const continuesParagraph = !startsBlock && last?.kind === 'token' && last.token.type === 'paragraph';
    const pending = useMemo(() => spans.length > 0 && (
        <>
            {continuesParagraph && /\s$/.test(markdown) && ' '}
            {spans.map(span => (
                <m.Span key={span.start} className="arc-md-fresh">{span.text}</m.Span>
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

    const toSourceOffset = useSourceOffsets(markdown, p.decorationOffset ?? 0);
    const enableBlockControls = p.enableBlockControls !== false;

    return (
        <c.Div {...makePartProps(p, cx('arc-markdown', p.streaming && 'arc-markdown-streaming'))}>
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
                        renderers={mergedRenderers}
                        decorations={findBlockDecorations(block, p.decorations, toSourceOffset)}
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
        </c.Div>
    );
});

/** The class of the span around what follows a decoration (`TextDecoration.after`), e.g. a footnote
 *  marker, which isn't part of the text. */
export const DECORATION_AFTER_CLASS = 'arc-decoration-after';

/** Draws plain `text` (not Markdown) with decorations over ranges of it. */
export function DecoratedText(p: { text: string; decorations?: readonly TextDecoration[] }) {
    const decor = p.decorations?.length
        ? makeDecorationCursor(p.text, p.decorations.map(deco => ({ deco, start: deco.start, end: deco.end })))
        : undefined;
    const content = decor ? (
        <>
            {renderDecoratedText(p.text, p.text, { decor }, 'text')}
            {renderAftersUpTo(decor, p.text.length, 'end')}
        </>
    ) : p.text;
    return isHtmlHead() ? <>{content}</> : <m.Span>{content}</m.Span>;
}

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
        tableRows: p.sealed || p.decorations.length > 0 ? undefined : { prev: prevRows, next: new Map() },
        turnId: p.turnId,
        turnIndex: p.turnIndex,
        blockKey: p.blockKey,
        sealed: p.sealed,
        renderers: p.renderers,
        decor: p.decorations.length > 0 ? makeDecorationCursor(p.raw, p.decorations) : undefined,
        footnotes: p.footnotes,
        collapsesSpace: !isHtmlHead(),
        onClickPath: p.onClickPath,
        onClickSymbol: p.onClickSymbol,
    };

    const blockContent = renderAstBlock(p.block, ctx);
    // What follows a decoration that ends after the last piece of the block, e.g. in a closing `**`
    const afterLast = ctx.decor && renderAftersUpTo(ctx.decor, p.raw.length, 'block-end');
    const content = afterLast ? <>{blockContent}{afterLast}</> : blockContent;
    tableRows.current = ctx.tableRows && { deps: rowDeps, rows: ctx.tableRows.next };
    if (!p.enableBlockControls) {
        return (
            <c.Div className="arc-md-block" htmlDiv={{ ['data-block-key' as string]: p.blockKey }}>{content}</c.Div>
        );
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

/** Makes a function that converts an offset in the text that decorations decorate into one in
 *  the source of the blocks, where `\r\n` became `\n`. */
function useSourceOffsets(text: string, base: number): (offset: number) => number {
    return useMemo(() => {
        const removed = Array.from(text.matchAll(/\r\n/g), match => match.index);
        return offset => {
            const local = offset - base;
            let count = 0;
            while (count < removed.length && removed[count] < local) {
                count++;
            }
            return local - count;
        };
    }, [text, base]);
}

/** Finds the decorations over `block`, with their ranges in the block's source. */
function findBlockDecorations(
    block: AstBlock,
    decorations: readonly TextDecoration[] | undefined,
    toSourceOffset: (offset: number) => number,
): readonly BlockDecoration[] {
    if (!decorations || decorations.length === 0) {
        return NO_DECORATIONS;
    }
    const found: BlockDecoration[] = [];
    for (const deco of decorations) {
        const start = toSourceOffset(deco.start) - block.start;
        const end = toSourceOffset(deco.end) - block.start;
        if (start < block.raw.length && end > 0) {
            found.push({ deco, start, end });
        }
    }
    return found.length > 0 ? found : NO_DECORATIONS;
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
    return sameBlockDecorations(prev.decorations, next.decorations);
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

function sameBlockDecorations(a: readonly BlockDecoration[], b: readonly BlockDecoration[]): boolean {
    return a === b || (a.length === b.length
        && a.every((d, i) => d.deco === b[i].deco && d.start === b[i].start && d.end === b[i].end));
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
            const title = block.title ?? t('Details');
            return (
                <c.Html fallback={
                    <c.Expander className="arc-callout arc-callout-details" title={title} open={block.defaultOpen}>
                        <c.Div className="arc-callout-body">{children}</c.Div>
                    </c.Expander>
                }>
                    <details
                        className="arc-callout arc-callout-details"
                        data-callout="details"
                        open={block.defaultOpen || undefined}
                    >
                        <summary className="arc-callout-summary">{title}</summary>
                        <div className="arc-callout-body">{children}</div>
                    </details>
                </c.Html>
            );
        }
        return (
            <c.Div
                className={cx('arc-callout', `arc-callout-${block.calloutKind}`)}
                htmlDiv={{ ['data-callout' as string]: block.calloutKind }}
            >
                <c.Div className="arc-callout-title">
                    {block.title ?? getDefaultCalloutTitle(block.calloutKind)}
                </c.Div>
                <c.Div className="arc-callout-body">{children}</c.Div>
            </c.Div>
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
                <c.Div className="arc-md-p" role="paragraph">
                    {renderInlineTokens(token.tokens, ctx, keyPrefix)}
                    {keyPrefix === 'root' && ctx.pending}
                </c.Div>
            );

        case 'heading': {
            const depth = Math.min(6, Math.max(1, token.depth));
            const children = renderInlineTokens(token.tokens, ctx, keyPrefix);
            const fallback = () => (
                <c.Div className={`arc-md-h${depth}`} role="heading" aria-level={depth}>{children}</c.Div>
            );
            if (ctx.renderers.heading) {
                return ctx.renderers.heading({ depth, text: token.text, children }, fallback);
            }
            return fallback();
        }

        case 'code': {
            const lang = token.lang?.trim() || undefined;
            const decor = ctx.decor;
            const offsets = decor && locateSource(decor, token.raw, false);
            if (decor && offsets && /^\s*(`{3,}|~{3,})/.test(token.raw)) {
                decor.pos = offsets[token.raw.indexOf('\n') + 1];
            }
            const children = renderDecoratedText(token.text, token.text, { decor }, keyPrefix);
            const fallback = () => <Preformatted className="arc-code-block" lang={lang}>{children}</Preformatted>;
            const node = ctx.renderers.code ? ctx.renderers.code({ code: token.text, lang }, fallback) : fallback();
            if (decor && offsets) {
                decor.pos = offsets[offsets.length - 1];
                return <>{node}{renderAftersUpTo(decor, decor.pos, `${keyPrefix}-code-end`)}</>;
            }
            return node;
        }

        case 'blockquote':
            return (
                <c.Div className="arc-md-blockquote" role="blockquote">
                    {renderBlockTokenList(token.tokens, ctx, `${keyPrefix}-bq`)}
                </c.Div>
            );

        case 'list': {
            const start = typeof token.start === 'number' ? token.start : 1;
            const items = token.items.map((item, idx) => renderListItem(
                item, ctx, `${keyPrefix}-li-${idx}`, token.ordered ? `${start + idx}. ` : undefined));
            return (
                <c.Div className={token.ordered ? 'arc-md-ol' : 'arc-md-ul'} role="list">
                    {items}
                </c.Div>
            );
        }

        case 'table':
            return renderTableToken(token, ctx, keyPrefix);

        case 'hr':
            return <m.Separator className="arc-md-hr" />;

        case 'footnoteDef': {
            const preview = extractTokensText(token.tokens);
            const body = renderBlockTokenList(token.tokens, ctx, `${keyPrefix}-fn`);
            return (
                <c.Html fallback={
                    <c.Expander className="arc-footnote" title={`${token.label} ${preview}`}>
                        <c.Div className="arc-footnote-body">{body}</c.Div>
                    </c.Expander>
                }>
                    <details className="arc-footnote" data-footnote={token.label}>
                        <summary className="arc-footnote-summary">
                            <sup className="arc-footnote-label">{token.label}</sup>
                            <span className="arc-footnote-preview">{preview}</span>
                        </summary>
                        <div className="arc-footnote-body">{body}</div>
                    </details>
                </c.Html>
            );
        }

        case 'html': {
            const fallback = () => <Preformatted className="arc-md-raw-html">{token.text}</Preformatted>;
            if (ctx.renderers.inlineHtml) {
                return ctx.renderers.inlineHtml({ html: token.text }, fallback);
            }
            return fallback();
        }

        case 'text':
            if (token.tokens && token.tokens.length > 0) {
                return <>{renderInlineTokens(token.tokens, ctx, keyPrefix)}</>;
            }
            return <>{renderDecoratedText(token.text, token.raw, ctx, keyPrefix)}</>;

        default:
            return renderInlineToken(token, ctx, keyPrefix);
    }
}

/** Renders a list item, with its number as `marker` in an ordered list. Heads that render HTML show
 *  the marker with CSS (not its counters: Chrome counts across lists that aren't `<ol>`s), and
 *  others beside the content. */
function renderListItem(item: Tokens.ListItem, ctx: RenderContext, key: string, marker?: string): ReactNode {
    const isHtml = isHtmlHead();
    const content = (
        <>
            {item.task && renderTaskCheckBox(Boolean(item.checked), isHtml)}
            {renderBlockTokenList(item.tokens, ctx, key)}
        </>
    );
    return (
        <c.Div key={key} className={cx('arc-md-li', item.task && 'arc-md-task-item')} role="listitem"
            style={isHtml && marker ? { listStyleType: `"${marker}"` } : undefined}>
            {isHtml ? content : (
                <>
                    <m.Span className="arc-md-marker">{marker ?? '• '}</m.Span>
                    <c.Div>{content}</c.Div>
                </>
            )}
        </c.Div>
    );
}

/** A task list item's box, which the user can't change: a checkbox on heads that render HTML, else
 *  a character that looks like one. */
function renderTaskCheckBox(checked: boolean, isHtml: boolean): ReactNode {
    const glyph = (
        <m.Span className="arc-md-checkbox" role="checkbox" aria-checked={checked} aria-disabled>
            {checked ? '☑ ' : '☐ '}
        </m.Span>
    );
    return isHtml ? (
        <c.Html fallback={glyph}>
            <input type="checkbox" className="arc-md-checkbox" checked={checked} readOnly disabled />
        </c.Html>
    ) : glyph;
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
        <c.Html fallback={<PlainTable className="arc-table" table={parsed} />}>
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
        </c.Html>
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
    const decor = ctx.decor;
    if (!decor || token.type === 'text' || token.type === 'codespan') {
        return renderInlineTokenCore(token, ctx, keyPrefix);
    }
    if (!INLINE_CONTAINER_TYPES.has(token.type)) {
        return renderDecoratedNode(renderInlineTokenCore(token, ctx, keyPrefix), token.raw, decor, keyPrefix);
    }
    // Pieces after a container are searched for after its end, not e.g. in a link's URL
    const end = locateSource(decor, token.raw, false)?.at(-1);
    const wasInControl = decor.isInControl;
    decor.isInControl = wasInControl || token.type === 'link';
    const node = renderInlineTokenCore(token, ctx, keyPrefix);
    decor.isInControl = wasInControl;
    decor.pos = Math.max(decor.pos, end ?? 0);
    return node;
}

function renderInlineTokenCore(token: ArcToken, ctx: RenderContext, keyPrefix: string): ReactNode {
    // Footnotes are drawn later, on hover, without the decorations
    const noDecor = ctx.decor ? { ...ctx, decor: undefined } : ctx;
    switch (token.type) {
        case 'text':
            if (token.tokens && token.tokens.length > 0) {
                return renderInlineTokens(token.tokens, ctx, keyPrefix);
            }
            return renderDecoratedText(token.text, token.raw, ctx, keyPrefix);

        case 'escape':
            return token.text;

        case 'strong':
            return <m.Span class="strong">{renderInlineTokens(token.tokens, ctx, keyPrefix)}</m.Span>;

        case 'em':
            return <m.Span class="em">{renderInlineTokens(token.tokens, ctx, keyPrefix)}</m.Span>;

        case 'del':
            return <m.Span class="s">{renderInlineTokens(token.tokens, ctx, keyPrefix)}</m.Span>;

        case 'br': {
            const lineBreak = <m.Span>{'\n'}</m.Span>;
            return isHtmlHead() ? <c.Html fallback={lineBreak}><br /></c.Html> : lineBreak;
        }

        case 'codespan':
            return renderCodespan(token.text, ctx, token.raw, keyPrefix);

        case 'link': {
            const href = sanitizeHref(token.href);
            const title = token.title ?? undefined;
            const children = renderInlineTokens(token.tokens, ctx, keyPrefix);
            // Outside HTML, an app's `renderers.link` can open links (e.g. with React Native's `Linking`)
            const fallback = () => {
                const span = <m.Span className="arc-md-link" role="link" title={title}>{children}</m.Span>;
                return isHtmlHead() ? (
                    <c.Html fallback={span}>
                        <a
                            className="arc-md-link"
                            href={href}
                            title={title}
                            target="_blank"
                            rel="noopener noreferrer"
                        >
                            {children}
                        </a>
                    </c.Html>
                ) : span;
            };
            if (ctx.renderers.link) {
                return ctx.renderers.link({ href, title, children }, fallback);
            }
            return fallback();
        }

        case 'image': {
            const alt = <m.Span className="arc-md-image-alt">{token.text}</m.Span>;
            return isHtmlHead() ? (
                <c.Html fallback={alt}>
                    <img
                        className="arc-md-image"
                        src={sanitizeImageSrc(token.href)}
                        alt={token.text}
                        title={token.title ?? undefined}
                    />
                </c.Html>
            ) : alt;
        }

        case 'footnoteRef': {
            const note = ctx.footnotes.get(token.label);
            if (!note) {
                return token.raw;
            }
            return (
                <FootnoteRef label={token.label} renderNote={() => renderBlockTokenList(note, noDecor, keyPrefix)} />
            );
        }

        case 'inlineFootnote':
            return (
                <FootnoteRef label={t('footnote')}
                    renderNote={() => renderInlineTokens(token.tokens, noDecor, keyPrefix)} />
            );

        case 'html': {
            const fallback = () => <m.Span className="arc-md-raw-html">{token.text}</m.Span>;
            if (ctx.renderers.inlineHtml) {
                return ctx.renderers.inlineHtml({ html: token.text }, fallback);
            }
            return fallback();
        }

        default:
            return 'text' in token && typeof token.text === 'string' ? token.text : null;
    }
}

function renderCodespan(text: string, ctx: RenderContext, raw: string, keyPrefix: string): ReactNode {
    const decor = ctx.decor;
    const offsets = decor && locateSource(decor, raw, false);
    let textOffsets: readonly number[] | undefined;
    if (decor && offsets) {
        const ticks = /^`+/.exec(raw)?.[0].length ?? 0;
        const padding = raw[ticks] === ' ' && raw[raw.length - ticks - 1] === ' ' && text.trim() ? 1 : 0;
        textOffsets = offsets.slice(ticks + padding, raw.length - ticks - padding + 1);
    }
    const pathLike = isPathLike(text);
    const symbolLike = !pathLike && isSymbolLike(text);
    const wasInControl = decor?.isInControl;
    if (decor) {
        decor.isInControl = wasInControl || Boolean(
            (pathLike && (ctx.onClickPath || ctx.onClickSymbol)) || (symbolLike && ctx.onClickSymbol),
        );
    }
    const children = renderDecoratedText(text, text, { decor }, keyPrefix, textOffsets);
    if (decor) {
        decor.isInControl = wasInControl;
    }
    const fallback = () => {
        const codeClass = 'code arc-codespan arc-codespan-clickable';
        if (pathLike && ctx.onClickPath) {
            return renderClickable(children, `${codeClass} arc-codespan-path`, () => ctx.onClickPath?.(text));
        }
        if (symbolLike && ctx.onClickSymbol) {
            return renderClickable(children, `${codeClass} arc-codespan-symbol`, () => ctx.onClickSymbol?.(text));
        }
        if (pathLike && ctx.onClickSymbol) {
            return renderClickable(children, `${codeClass} arc-codespan-path`, () => ctx.onClickSymbol?.(text));
        }
        return <m.Span class="code" className="arc-codespan">{children}</m.Span>;
    };

    const node = ctx.renderers.codespan
        ? ctx.renderers.codespan(
            { text, onClickSymbol: ctx.onClickSymbol, onClickPath: ctx.onClickPath },
            fallback,
        )
        : fallback();
    if (decor && offsets) {
        decor.pos = offsets[offsets.length - 1];
        return <>{node}{renderAftersUpTo(decor, decor.pos, `${keyPrefix}-codespan-end`)}</>;
    }
    return node;
}

/** Text that acts as a button, which keyboards can focus and press with Enter or Space. */
function renderClickable(children: ReactNode, className: string, onActivate: () => void, key?: string): ReactNode {
    return (
        <m.Span
            key={key}
            className={className}
            role="button"
            htmlSpan={{ tabIndex: 0 }}
            onClick={onActivate}
            onKeyDown={e => {
                if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onActivate();
                }
            }}
        >
            {children}
        </m.Span>
    );
}

/** Draws a token's text with decorations. `sourceOffsets` maps normalized code-span characters
 *  to the block's source, including the offset after the last character. */
function renderDecoratedText(
    text: string,
    raw: string,
    ctx: PlainTextContext,
    keyPrefix: string,
    sourceOffsets?: readonly number[],
): ReactNode {
    const decor = ctx.decor;
    const offsets = decor && (sourceOffsets ?? locateSource(decor, raw, true));
    if (!decor || !offsets) {
        return renderPlainText(text, ctx, keyPrefix);
    }
    const start = offsets[0];
    const end = offsets[offsets.length - 1];
    decor.pos = end;
    const before = renderAftersUpTo(decor, start, keyPrefix);
    const covering = decor.decorations.filter(d => d.start < end && d.end > start);
    if (covering.length === 0) {
        return [before, renderPlainText(text, ctx, keyPrefix)];
    }
    if (text !== raw) {
        return [before, renderDecoratedPiece(renderPlainText(text, ctx, keyPrefix), start, end, decor, keyPrefix)];
    }
    // Cut the text where decorations start or end
    const cuts = new Set([0, text.length]);
    for (const d of covering) {
        for (const offset of [d.start, d.end]) {
            if (offset > start && offset < end) {
                cuts.add(offsets.findIndex(o => o >= offset));
            }
        }
    }
    const sorted = [...cuts].sort((a, b) => a - b);
    const pieces: ReactNode[] = [before];
    for (let i = 0; i + 1 < sorted.length; i++) {
        const key = `${keyPrefix}-d${i}`;
        const plain = renderPlainText(text.slice(sorted[i], sorted[i + 1]), ctx, key);
        pieces.push(renderDecoratedPiece(plain, offsets[sorted[i]], offsets[sorted[i + 1]], decor, key));
    }
    return pieces;
}

/** Draws `node`, a token whose source is `raw`, inside the decorations over it. */
function renderDecoratedNode(node: ReactNode, raw: string, decor: DecorationCursor, keyPrefix: string): ReactNode {
    const offsets = locateSource(decor, raw, true);
    if (!offsets) {
        return node;
    }
    const start = offsets[0];
    return [
        renderAftersUpTo(decor, start, keyPrefix),
        renderDecoratedPiece(node, start, offsets[offsets.length - 1], decor, keyPrefix),
    ];
}

/** Draws `node`, from the source between `start` and `end`, inside the decorations that cover
 *  it (the later ones inside the earlier ones), followed by what follows the ones ending in it. */
function renderDecoratedPiece(
    node: ReactNode,
    start: number,
    end: number,
    decor: DecorationCursor,
    keyPrefix: string,
): ReactNode {
    const covering = decor.decorations.filter(d => d.start < end && d.end > start);
    const replacement = covering.findLast(d => d.deco.replacement !== undefined)?.deco;
    let content = node;
    if (replacement) {
        content = decor.shownReplacement.has(replacement) ? null : replacement.replacement;
        decor.shownReplacement.add(replacement);
    }
    for (let i = covering.length - 1; i >= 0; i--) {
        content = renderDecorationSpan(covering[i].deco, content, decor);
    }
    return (
        <React.Fragment key={keyPrefix}>
            {content}
            {renderAftersUpTo(decor, end, `${keyPrefix}-after`)}
        </React.Fragment>
    );
}

/** Draws a piece of a decoration, leaving nested controls their own actions. The first clickable
 *  piece in a block is a tab stop, activated with Enter or Space. */
function renderDecorationSpan(deco: TextDecoration, content: ReactNode, decor: DecorationCursor): ReactNode {
    const onClick = decor.isInControl ? undefined : deco.onClick;
    const isTabStop = onClick !== undefined && !decor.shownTabStop.has(deco)
        && React.Children.toArray(content).some(child => typeof child !== 'string' || /\S/.test(child));
    if (isTabStop) {
        decor.shownTabStop.add(deco);
    }
    return (
        <m.Span className={cx(deco.className, onClick && 'arc-decoration-clickable')} title={deco.title}
            role={isTabStop ? 'button' : undefined}
            onClick={onClick && (e => {
                if (!isInOtherControl(e)) {
                    e.stopPropagation();
                    onClick();
                }
            })}
            htmlSpan={{
                ['data-decoration-id' as string]: deco.id,
                tabIndex: isTabStop ? 0 : undefined,
                onKeyDown: isTabStop ? e => {
                    if ((e.key === 'Enter' || e.key === ' ') && e.target === e.currentTarget
                        && !e.currentTarget.closest(OTHER_CONTROLS)) {
                        e.preventDefault();
                        e.stopPropagation();
                        onClick();
                    }
                } : undefined,
            }}>
            {content}
        </m.Span>
    );
}

function makeDecorationCursor(raw: string, decorations: readonly BlockDecoration[]): DecorationCursor {
    return {
        raw, pos: 0, decorations, shownAfter: new Set(), shownReplacement: new Set(), shownTabStop: new Set(),
    };
}

/** Draws, once, what follows the decorations that end by `offset`. */
function renderAftersUpTo(decor: DecorationCursor, offset: number, keyPrefix: string): ReactNode {
    const afters: ReactNode[] = [];
    for (const { deco, end } of decor.decorations) {
        if (end <= offset && deco.after !== undefined && !decor.shownAfter.has(deco)) {
            decor.shownAfter.add(deco);
            afters.push(
                <m.Span key={`${keyPrefix}-${afters.length}`} className={DECORATION_AFTER_CLASS}>{deco.after}</m.Span>);
        }
    }
    return afters.length > 0 ? afters : null;
}

/** Finds `raw`, the source of a token, in the block's source after the last piece found,
 *  allowing for what the lexer removed from the starts of lines (e.g. the indentation of a list
 *  item, or the `>` of a blockquote). Gets the offset in the block's source of each character of
 *  `raw`, and of its end, or `undefined` if it isn't there. If `consume`, later searches start
 *  after it. */
function locateSource(decor: DecorationCursor, raw: string, consume: boolean): number[] | undefined {
    const source = decor.raw;
    const firstLine = raw.split('\n', 1)[0];
    const from = raw ? source.indexOf(firstLine, decor.pos) : -1;
    if (from < 0) {
        return undefined;
    }
    const offsets: number[] = [];
    let j = from;
    let isLineStart = false;
    for (let i = 0; i < raw.length;) {
        if (raw[i] === source[j]) {
            offsets.push(j);
            isLineStart = raw[i] === '\n' || (isLineStart && LINE_PREFIX_CHARS.includes(raw[i]));
            i++;
            j++;
        } else if (isLineStart && j < source.length && LINE_PREFIX_CHARS.includes(source[j])) {
            j++;
        } else {
            return undefined;
        }
    }
    offsets.push(j);
    if (consume) {
        decor.pos = j;
    }
    return offsets;
}

function renderPlainText(text: string, ctx: PlainTextContext, keyPrefix: string): ReactNode {
    if (!text) {
        return null;
    }
    const shown = ctx.collapsesSpace ? text.replace(/[ \t\n]+/g, ' ') : text;
    return ctx.onClickPath ? renderPlainPaths(shown, ctx.onClickPath, keyPrefix) : shown;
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
        parts.push(renderClickable(matchedPath, 'arc-path-link', () => onClickPath(matchedPath),
            `${keyPrefix}-path-${idx++}`));
        lastIndex = match.index + matchedPath.length;
        match = PLAIN_PATH_RE.exec(text);
    }
    if (lastIndex < text.length) {
        parts.push(text.slice(lastIndex));
    }
    return parts;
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

/** Whether a click on a decoration was on a control inside it, which handles it instead (in a DOM). */
function isInOtherControl(event: ElementMouseEvent): boolean {
    const target = 'target' in event ? event.target : undefined;
    return typeof Element !== 'undefined' && target instanceof Element && Boolean(target.closest(OTHER_CONTROLS));
}

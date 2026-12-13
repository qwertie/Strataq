import { marked, type MarkedToken, type Token, type Tokens } from 'marked';
import React, { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';

import { useChatConfig } from '../config.js';
import { t } from '../i18n.js';
import { reactive } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import type {
    BlockAnnotation, CalloutKind, MarginNote, MarkdownRenderers, ParsedMarkdownTable, PartStyle,
    PostProcessSpan, TextPostProcessor,
} from '../types.js';
import { BlockGutter, estimateTokens } from './BlockGutter.js';
import { MarginNotes } from './MarginNotes.js';

/** Props for `MarkdownView`. */
export interface MarkdownViewProps extends PartStyle {
    text: string;
    streaming?: boolean;
    /** Max streaming re-render interval in ms (default: 250 = max 4 Hz). */
    streamRenderIntervalMs?: number;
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

type AstBlock =
    | { kind: 'token'; raw: string; token: MarkedToken }
    | {
        kind: 'callout';
        raw: string;
        calloutKind: CalloutKind;
        title?: string;
        defaultOpen: boolean;
        tokens: Token[];
    };

interface RenderContext {
    turnId: string;
    turnIndex: number;
    blockKey: string;
    sealed: boolean;
    priorAssistantTurns: PriorTurns;
    renderers: MarkdownRenderers;
    postProcessors: readonly TextPostProcessor[];
    onClickPath?: (path: string) => void;
    onClickSymbol?: (symbol: string) => void;
}

interface MarkdownBlockProps {
    block: AstBlock;
    raw: string;
    blockKey: string;
    sealed: boolean;
    turnId: string;
    turnIndex: number;
    priorAssistantTurns: PriorTurns;
    renderers: MarkdownRenderers;
    postProcessors: readonly TextPostProcessor[];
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
const EMPTY_POST_PROCESSORS: readonly TextPostProcessor[] = [];

const KNOWN_TOKEN_TYPES = new Set([
    'blockquote', 'br', 'code', 'codespan', 'def', 'del', 'em', 'escape', 'heading', 'hr',
    'html', 'image', 'link', 'list', 'list_item', 'paragraph', 'space', 'strong', 'table', 'text',
]);

const DIRECTIVE_OPEN_RE = /^:::\s*(tip|warning|note|important|caution|details)(?:\s+(.*))?$/i;
const DIRECTIVE_CLOSE_RE = /^:::\s*$/;
const CODE_FENCE_RE = /^(\s*)(`{3,}|~{3,})/;
const GITHUB_ALERT_RE = /^\[!(TIP|WARNING|NOTE|IMPORTANT|CAUTION)\](?:[ \t]+([^\n]*))?(?:\n([\s\S]*))?$/i;
const DETAILS_SINGLE_RE = /^\s*<details(\b[^>]*)>([\s\S]*?)<\/details>\s*$/i;
const DETAILS_OPEN_RE = /^\s*<details(\b[^>]*)>([\s\S]*)$/i;
const DETAILS_CLOSE_RE = /<\/details>/i;
const SUMMARY_RE = /<summary[^>]*>([\s\S]*?)<\/summary>/i;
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

/** Renders Markdown via `marked.lexer` into a safe React AST (never using `dangerouslySetInnerHTML`
 *  for standard Markdown), with throttled streaming updates, sealed-block `React.memo` caching,
 *  pluggable renderers, quasi-markdown callouts, clickable paths/symbols, post-processors,
 *  left-gutter controls, and right-margin notes. */
export const MarkdownView = reactive(function MarkdownView(p: MarkdownViewProps) {
    const config = useChatConfig();
    const intervalMs = p.streamRenderIntervalMs ?? config.streamRenderIntervalMs ?? 250;
    const effectiveText = useThrottledText(p.text, Boolean(p.streaming), intervalMs);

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

    const blocks = useMemo(() => parseTopLevelBlocks(effectiveText), [effectiveText]);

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
            {blocks.map((block, index) => {
                const blockKey = `${p.blockKeyPrefix ?? ''}b${index}`;
                const sealed = !p.streaming || index < blocks.length - 1;
                const annotation = p.annotations?.[blockKey]
                    ?? p.annotations?.[`${p.turnId}:${blockKey}`];
                const blockNotes = notesByBlock.get(blockKey);
                return (
                    <MemoMarkdownBlock
                        key={blockKey}
                        block={block}
                        raw={block.raw}
                        blockKey={blockKey}
                        sealed={sealed}
                        turnId={p.turnId}
                        turnIndex={p.turnIndex}
                        priorAssistantTurns={priorTurns}
                        renderers={mergedRenderers}
                        postProcessors={mergedPostProcessors}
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
    const ctx: RenderContext = {
        turnId: p.turnId,
        turnIndex: p.turnIndex,
        blockKey: p.blockKey,
        sealed: p.sealed,
        priorAssistantTurns: p.priorAssistantTurns,
        renderers: p.renderers,
        postProcessors: p.postProcessors,
        onClickPath: p.onClickPath,
        onClickSymbol: p.onClickSymbol,
    };

    const content = renderAstBlock(p.block, ctx);
    if (!p.enableBlockControls) {
        return <div className="arc-md-block" data-block-key={p.blockKey}>{content}</div>;
    }

    const isCollapsed = Boolean(p.annotation?.collapsed);
    const hiddenTokens = isCollapsed ? estimateTokens(p.raw) : 0;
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
            hiddenTokens={hiddenTokens}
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

function useThrottledText(text: string, streaming: boolean, intervalMs: number): string {
    const [throttled, setThrottled] = useState(text);
    const lastEmitRef = useRef(Date.now());
    const latestTextRef = useRef(text);
    const timerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
    latestTextRef.current = text;

    useEffect(() => {
        if (!streaming) {
            if (timerRef.current !== undefined) {
                clearTimeout(timerRef.current);
                timerRef.current = undefined;
            }
            lastEmitRef.current = Date.now();
            setThrottled(text);
            return;
        }
        if (text === throttled) {
            return;
        }
        const elapsed = Date.now() - lastEmitRef.current;
        if (elapsed >= intervalMs) {
            if (timerRef.current !== undefined) {
                clearTimeout(timerRef.current);
                timerRef.current = undefined;
            }
            lastEmitRef.current = Date.now();
            setThrottled(text);
        } else if (timerRef.current === undefined) {
            timerRef.current = setTimeout(() => {
                timerRef.current = undefined;
                lastEmitRef.current = Date.now();
                setThrottled(latestTextRef.current);
            }, Math.max(0, intervalMs - elapsed));
        }
    }, [text, streaming, intervalMs, throttled]);

    useEffect(() => {
        return () => {
            if (timerRef.current !== undefined) {
                clearTimeout(timerRef.current);
                timerRef.current = undefined;
            }
        };
    }, []);

    return streaming ? throttled : text;
}

function areBlockPropsEqual(prev: MarkdownBlockProps, next: MarkdownBlockProps): boolean {
    if (
        prev.blockKey !== next.blockKey
        || prev.raw !== next.raw
        || prev.sealed !== next.sealed
        || prev.turnId !== next.turnId
        || prev.turnIndex !== next.turnIndex
        || prev.enableBlockControls !== next.enableBlockControls
        || prev.priorAssistantTurns !== next.priorAssistantTurns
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

function parseTopLevelBlocks(text: string): AstBlock[] {
    if (!text) {
        return [];
    }
    const blocks: AstBlock[] = [];
    const lines = text.split('\n');
    const mdBuffer: string[] = [];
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
            mdBuffer.push(line);
            i++;
            continue;
        }

        if (!codeFenceChar) {
            const openMatch = DIRECTIVE_OPEN_RE.exec(line.trimEnd());
            if (openMatch) {
                flushMarkdown();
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
                    calloutKind,
                    title,
                    defaultOpen: calloutKind !== 'details',
                    tokens: bodyMd.trim() ? marked.lexer(bodyMd) : [],
                });
                continue;
            }
        }

        mdBuffer.push(line);
        i++;
    }

    flushMarkdown();
    return blocks;

    function flushMarkdown() {
        if (mdBuffer.length === 0) {
            return;
        }
        const chunk = mdBuffer.join('\n');
        mdBuffer.length = 0;
        if (chunk.trim().length > 0) {
            blocks.push(...lexMarkdownBlocks(chunk));
        }
    }
}

function lexMarkdownBlocks(markdown: string): AstBlock[] {
    const tokens = marked.lexer(markdown);
    const out: AstBlock[] = [];
    let i = 0;

    while (i < tokens.length) {
        const token = tokens[i];
        if (!isMarkedToken(token)) {
            i++;
            continue;
        }
        if (token.type === 'space' || token.type === 'def') {
            i++;
            continue;
        }
        if (token.type === 'html') {
            const detailsResult = tryConsumeDetailsBlock(tokens, i);
            if (detailsResult) {
                out.push(detailsResult.block);
                i = detailsResult.nextIndex;
                continue;
            }
        }
        if (token.type === 'blockquote') {
            const alert = tryParseGithubAlert(token);
            if (alert) {
                out.push(alert);
                i++;
                continue;
            }
        }
        out.push({ kind: 'token', raw: token.raw, token });
        i++;
    }
    return out;
}

function tryConsumeDetailsBlock(
    tokens: readonly Token[],
    startIndex: number,
): { block: AstBlock; nextIndex: number } | undefined {
    const first = tokens[startIndex];
    if (!isMarkedToken(first) || first.type !== 'html') {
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
                calloutKind: 'details',
                title,
                defaultOpen: OPEN_ATTR_RE.test(attrs),
                tokens: rest.trim() ? marked.lexer(rest) : [],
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
        bodyTokens.push(...marked.lexer(firstInner.rest));
    }

    let i = startIndex + 1;
    while (i < tokens.length) {
        const current = tokens[i];
        rawParts.push(current.raw);
        if (isMarkedToken(current) && current.type === 'html') {
            if (title === undefined && SUMMARY_RE.test(current.text)) {
                const extracted = extractSummary(current.text);
                title = extracted.title;
                if (DETAILS_CLOSE_RE.test(extracted.rest)) {
                    const beforeClose = extracted.rest.replace(DETAILS_CLOSE_RE, '').trim();
                    if (beforeClose) {
                        bodyTokens.push(...marked.lexer(beforeClose));
                    }
                    i++;
                    break;
                }
                if (extracted.rest.trim()) {
                    bodyTokens.push(...marked.lexer(extracted.rest));
                }
                i++;
                continue;
            }
            if (DETAILS_CLOSE_RE.test(current.text)) {
                const beforeClose = current.text.replace(DETAILS_CLOSE_RE, '').trim();
                if (beforeClose) {
                    bodyTokens.push(...marked.lexer(beforeClose));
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

function tryParseGithubAlert(token: Tokens.Blockquote): AstBlock | undefined {
    const first = token.tokens[0];
    if (!first || !isMarkedToken(first) || first.type !== 'paragraph') {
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
            bodyTokens.push(...marked.lexer(afterNewline));
        }
    } else if (sameLine) {
        if (tailTokens.length > 0) {
            title = sameLine;
        } else {
            bodyTokens.push(...marked.lexer(sameLine));
        }
    }
    bodyTokens.push(...tailTokens);

    return {
        kind: 'callout',
        raw: token.raw,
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
        if (!isMarkedToken(token) || token.type === 'space' || token.type === 'def') {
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

function renderBlockToken(token: MarkedToken, ctx: RenderContext, keyPrefix: string): ReactNode {
    switch (token.type) {
        case 'paragraph':
            return <p className="arc-md-p">{renderInlineTokens(token.tokens, ctx, keyPrefix)}</p>;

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
        rows: token.rows.map((row, rowIdx) =>
            row.map((cell, colIdx) => ({
                raw: cell.text,
                content: renderInlineTokens(cell.tokens, ctx, `${keyPrefix}-td-${rowIdx}-${colIdx}`),
            })),
        ),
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
        if (!isMarkedToken(token)) {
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

function renderInlineToken(token: MarkedToken, ctx: RenderContext, keyPrefix: string): ReactNode {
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
        if (isMarkedToken(token)) {
            parts.push(extractTokenText(token));
        }
    }
    return parts.join(' ');
}

function extractTokenText(token: MarkedToken): string {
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

function isMarkedToken(token: Token): token is MarkedToken {
    return KNOWN_TOKEN_TYPES.has(token.type);
}

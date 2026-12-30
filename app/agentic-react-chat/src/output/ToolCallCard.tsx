import { c, m } from '@loyc/hydral/react';
import React, { useMemo, useState, type ReactNode } from 'react';

import { Slot, useChatConfig } from '../config.js';
import { reactive } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import { t } from '../translation.js';
import type { BlockAnnotation, PartStyle, ToolCallRecord } from '../types.js';
import { BlockGutter, type HiddenSize } from './BlockGutter.js';
import { Preformatted } from './Preformatted.js';

/** Props for `ToolCallCard`. */
export interface ToolCallCardProps extends PartStyle {
    record: ToolCallRecord;
    /** Whether the card starts collapsed (default: true). */
    defaultCollapsed?: boolean;
    /** Controlled collapsed override. */
    collapsed?: boolean;
    /** Called when the user toggles collapse/expand (default: `onChangeAnnotation`, if any). */
    onToggleCollapse?: (collapsed: boolean) => void;
    /** Optional custom renderer for expanded tool content (e.g. `ToolDefinition.renderCard`). */
    renderCard?: (record: ToolCallRecord) => ReactNode;
    /** Optional block annotation (collapsed, size, highlight, word wrap). */
    annotation?: BlockAnnotation;
    onChangeAnnotation?: (patch: Partial<BlockAnnotation>) => void;
    /** Right-margin notes attached to this tool call. */
    marginNotes?: ReactNode;
    onAddNote?: () => void;
}

/** Displays a single tool call inside `BlockGutter` (unframed, marked by a tool icon), collapsed
 *  by default with a left-gutter horizontal context bar reflecting how many characters are hidden
 *  inside the call. */
export const ToolCallCard = reactive(function ToolCallCard(p: ToolCallCardProps) {
    const { icons } = useChatConfig();
    const [localCollapsed, setLocalCollapsed] = useState(p.defaultCollapsed ?? true);
    const isCollapsed = p.collapsed ?? p.annotation?.collapsed ?? localCollapsed;

    const totalSize = useMemo(
        () => measureToolSize(p.record),
        [p.record.arguments, p.record.result?.estimatedTokens, p.record.result?.text],
    );

    const status = getToolStatus(p.record);
    const durationText = p.record.result?.ms !== undefined ? formatDuration(p.record.result.ms) : undefined;
    const summaryText = buildToolSummary(p.record);

    const title = (
        <>
            {icons.toolCall}
            <m.Span className="arc-tool-name">{p.record.name}</m.Span>
            <Slot name="toolCall.header" context={{ toolName: p.record.name }} />
            <m.Span className={cx('arc-tool-status', `arc-tool-status-${status.kind}`)}>{status.label}</m.Span>
            {durationText && <m.Span className="arc-tool-duration">{durationText}</m.Span>}
        </>
    );
    const collapsedPreview = (
        <c.FlexRow className="arc-tool-summary" gap={8}>
            {title}
            {summaryText && <m.Span className="arc-tool-snippet">{summaryText}</m.Span>}
        </c.FlexRow>
    );

    return (
        <BlockGutter
            {...makePartProps(p, cx('arc-tool-card', `arc-tool-card-${status.kind}`))}
            collapsed={isCollapsed}
            hiddenSize={isCollapsed ? totalSize : undefined}
            collapsedPreview={collapsedPreview}
            header={(
                <c.FlexRow className="arc-tool-summary" gap={8}>
                    {title}
                    {p.record.result?.truncated && <m.Span className="arc-tool-truncated">{t('Truncated')}</m.Span>}
                </c.FlexRow>
            )}
            annotation={p.annotation}
            onToggleCollapse={handleToggleCollapse}
            onChangeAnnotation={p.onChangeAnnotation}
            marginNotes={p.marginNotes}
            onAddNote={p.onAddNote}
            canWordWrap
        >
            <c.Div className="arc-tool-expanded">
                {p.renderCard ? p.renderCard(p.record) : renderDefaultToolBody(p.record)}
            </c.Div>
        </BlockGutter>
    );

    function handleToggleCollapse(next: boolean) {
        if (p.onToggleCollapse) {
            p.onToggleCollapse(next);
        } else if (p.onChangeAnnotation) {
            p.onChangeAnnotation({ collapsed: next });
        } else {
            setLocalCollapsed(next);
        }
    }
});

/** One token is about four characters. */
const CHARS_PER_TOKEN = 4;

/** Measures a tool call's hidden content: the characters of its JSON arguments and result text,
 *  with bars sized from four characters per token when its result reports a token count. */
export function measureToolSize(record: ToolCallRecord): HiddenSize {
    const chars = JSON.stringify(record.arguments).length + (record.result?.text?.length ?? 0);
    const tokens = record.result?.estimatedTokens;
    return tokens === undefined
        ? { chars, barChars: chars }
        : { chars, barChars: tokens * CHARS_PER_TOKEN, tokens };
}

function renderDefaultToolBody(record: ToolCallRecord): ReactNode {
    const formattedArgs = formatArguments(record.arguments);
    return (
        <c.Div className="arc-tool-body">
            {formattedArgs && <Preformatted className="arc-tool-args">{formattedArgs}</Preformatted>}

            {record.running && (
                <c.Div className="arc-tool-running">{t('Running...')}</c.Div>
            )}

            {record.result && (
                <c.Div className="arc-tool-section">
                    <c.Div className="arc-tool-section-label">{t('Result')}</c.Div>
                    {record.result.text && <Preformatted className="arc-tool-result">{record.result.text}</Preformatted>}
                    {record.result.note && <c.Div className="arc-tool-note">{record.result.note}</c.Div>}
                    {record.result.pictures && record.result.pictures.length > 0 && (
                        <c.Div className="arc-tool-pictures">
                            {record.result.pictures.map((pic, idx) => {
                                const alt = pic.name ?? t('Tool output image {n}', { n: idx + 1 });
                                return (
                                    <c.Html key={pic.name ? `${pic.name}-${idx}` : idx}
                                        fallback={<m.Span className="arc-tool-picture">{alt}</m.Span>}>
                                        <img className="arc-tool-picture" src={pic.url} alt={alt} />
                                    </c.Html>
                                );
                            })}
                        </c.Div>
                    )}
                </c.Div>
            )}
        </c.Div>
    );
}

function getToolStatus(record: ToolCallRecord): { kind: 'running' | 'ok' | 'error' | 'pending'; label: string } {
    if (record.running) {
        return { kind: 'running', label: t('Running') };
    }
    if (record.result) {
        return record.result.ok
            ? { kind: 'ok', label: t('OK') }
            : { kind: 'error', label: t('Error') };
    }
    return { kind: 'pending', label: t('Pending') };
}

function formatDuration(ms: number): string {
    if (ms < 1000) {
        return `${Math.round(ms)}ms`;
    }
    return `${(ms / 1000).toFixed(1)}s`;
}

function formatArguments(args: Record<string, unknown>): string {
    const keys = Object.keys(args);
    if (keys.length === 0) {
        return '';
    }
    return JSON.stringify(args, null, 2);
}

function buildToolSummary(record: ToolCallRecord): string {
    const firstArg = Object.entries(record.arguments)[0];
    const argPreview = firstArg ? `${firstArg[0]}=${stringifyShort(firstArg[1])}` : '';
    const resultLine = record.result?.text
        ? record.result.text.replace(/\s+/g, ' ').trim().slice(0, 100)
        : '';
    if (argPreview && resultLine) {
        return `${argPreview} — ${resultLine}`;
    }
    return argPreview || resultLine;
}

function stringifyShort(value: unknown): string {
    if (typeof value === 'string') {
        return value.length > 40 ? `${value.slice(0, 40)}...` : value;
    }
    const serialized = JSON.stringify(value);
    if (!serialized) {
        return '';
    }
    return serialized.length > 40 ? `${serialized.slice(0, 40)}...` : serialized;
}

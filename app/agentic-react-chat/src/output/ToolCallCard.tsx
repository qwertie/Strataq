import React, { useMemo, useState, type ReactNode } from 'react';

import { useChatConfig } from '../config.js';
import { t } from '../i18n.js';
import { reactive } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import type { BlockAnnotation, PartStyle, ToolCallRecord } from '../types.js';
import { BlockGutter, type HiddenSize } from './BlockGutter.js';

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
            <span className="arc-tool-name">{p.record.name}</span>
            <span className={cx('arc-tool-status', `arc-tool-status-${status.kind}`)}>{status.label}</span>
            {durationText && <span className="arc-tool-duration">{durationText}</span>}
        </>
    );
    const collapsedPreview = (
        <span className="arc-tool-summary">
            {title}
            {summaryText && <span className="arc-tool-snippet">{summaryText}</span>}
        </span>
    );

    return (
        <BlockGutter
            {...makePartProps(p, cx('arc-tool-card', `arc-tool-card-${status.kind}`))}
            collapsed={isCollapsed}
            hiddenSize={isCollapsed ? totalSize : undefined}
            collapsedPreview={collapsedPreview}
            header={(
                <span className="arc-tool-summary">
                    {title}
                    {p.record.result?.truncated && <span className="arc-tool-truncated">{t('Truncated')}</span>}
                </span>
            )}
            annotation={p.annotation}
            onToggleCollapse={handleToggleCollapse}
            onChangeAnnotation={p.onChangeAnnotation}
            marginNotes={p.marginNotes}
            onAddNote={p.onAddNote}
            canWordWrap
        >
            <div className="arc-tool-expanded">
                {p.renderCard ? p.renderCard(p.record) : renderDefaultToolBody(p.record)}
            </div>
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
        <div className="arc-tool-body">
            {formattedArgs && (
                <pre className="arc-tool-args"><code>{formattedArgs}</code></pre>
            )}

            {record.running && (
                <div className="arc-tool-running">{t('Running...')}</div>
            )}

            {record.result && (
                <div className="arc-tool-section">
                    <div className="arc-tool-section-label">{t('Result')}</div>
                    {record.result.text && (
                        <pre className="arc-tool-result"><code>{record.result.text}</code></pre>
                    )}
                    {record.result.pictures && record.result.pictures.length > 0 && (
                        <div className="arc-tool-pictures">
                            {record.result.pictures.map((pic, idx) => (
                                <img
                                    key={pic.name ? `${pic.name}-${idx}` : idx}
                                    className="arc-tool-picture"
                                    src={pic.url}
                                    alt={pic.name ?? t('Tool output image {n}', { n: idx + 1 })}
                                />
                            ))}
                        </div>
                    )}
                </div>
            )}
        </div>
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

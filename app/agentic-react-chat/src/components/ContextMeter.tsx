import React from 'react';

import { t } from '../i18n.js';
import { reactive } from '../reactivity.js';
import { makePartProps } from '../styles.js';
import type { ContextUsage } from '../types.js';

/** Props for `ContextMeter`. */
export interface ContextMeterProps {
    usage: ContextUsage;
    className?: string;
    style?: React.CSSProperties;
}

const RING_RADIUS = 7;
const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS;

/** Compact circular fill meter showing context-window token utilization with a detailed tooltip. */
export const ContextMeter = reactive(function ContextMeter(p: ContextMeterProps) {
    const used = Math.max(0, Math.round(p.usage.usedTokens));
    const max = p.usage.maxTokens !== undefined && p.usage.maxTokens > 0
        ? Math.round(p.usage.maxTokens)
        : undefined;

    const rawRatio = max !== undefined ? used / max : 0;
    const clampedRatio = Math.max(0, Math.min(1, rawRatio));
    const pct = max !== undefined ? Math.round(rawRatio * 100) : undefined;
    const dashOffset = RING_CIRCUMFERENCE * (1 - clampedRatio);
    const strokeColor = getRingColor(pct);

    const tooltip = max !== undefined && pct !== undefined
        ? t('{used} / {max} tokens ({pct}%)', {
            used: used.toLocaleString(),
            max: max.toLocaleString(),
            pct,
        })
        : t('{used} tokens', { used: used.toLocaleString() });

    const shortLabel = pct !== undefined
        ? `${pct}%`
        : formatCompactTokens(used);

    return (
        <span
            {...makePartProps(p, 'arc-context-meter')}
            title={tooltip}
            aria-label={tooltip}
            data-fill-pct={pct}
        >
            <svg
                className="arc-context-ring"
                viewBox="0 0 20 20"
                aria-hidden="true"
            >
                <circle
                    cx="10"
                    cy="10"
                    r={RING_RADIUS}
                    fill="none"
                    stroke="var(--arc-border-strong)"
                    strokeWidth="2.5"
                />
                <circle
                    cx="10"
                    cy="10"
                    r={RING_RADIUS}
                    fill="none"
                    stroke={strokeColor}
                    strokeWidth="2.5"
                    strokeLinecap="round"
                    strokeDasharray={RING_CIRCUMFERENCE}
                    strokeDashoffset={dashOffset}
                />
            </svg>
            <span className="arc-context-label">{shortLabel}</span>
        </span>
    );
});

function getRingColor(pct: number | undefined): string {
    if (pct === undefined) {
        return 'var(--arc-accent)';
    }
    if (pct >= 95) {
        return 'var(--arc-danger)';
    }
    if (pct >= 80) {
        return 'var(--arc-warning)';
    }
    return 'var(--arc-accent)';
}

/** Formats a token count briefly, e.g. `12.3k`. */
export function formatCompactTokens(tokens: number): string {
    if (tokens >= 1_000_000) {
        return `${(tokens / 1_000_000).toFixed(1)}M`;
    }
    if (tokens >= 1_000) {
        return `${(tokens / 1_000).toFixed(1)}k`;
    }
    return String(tokens);
}

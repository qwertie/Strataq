import type { CSSProperties } from 'react';

import { cx } from './styles.js';

/** Color palette tokens for `agentic-react-chat` (`--arc-*` CSS variables). */
export interface ChatColors {
    colorScheme?: string;
    background?: string;
    surface?: string;
    surfaceElevated?: string;
    surfaceSubtle?: string;
    border?: string;
    borderStrong?: string;
    text?: string;
    textMuted?: string;
    accent?: string;
    accentSoft?: string;
    accentText?: string;
    userBubbleBg?: string;
    userBubbleText?: string;
    codeBg?: string;
    danger?: string;
    warning?: string;
    warningBg?: string;
    tip?: string;
    tipBg?: string;
    ok?: string;
    /** Color of the Question status of conversations in `ThreadList`. */
    question?: string;
    /** Faint bar color in the left gutter indicating hidden context size. */
    contextBarBg?: string;
    /** Background tint for detected repeated phrases. */
    repeatBg?: string;
    /** Background of the occurrences of the selected text in the transcript. */
    selectionMatchBg?: string;
    /** Background of text that housekeeping marks as still open (`makeHousekeepingPlugin`). */
    housekeepingOpenBg?: string;
    /** Background of text that housekeeping marks as confirmed. */
    housekeepingConfirmedBg?: string;
    /** Translucent tint for threads in `ThreadList` whose prompt area holds an unsent prompt; it is
     *  layered over the item's background, so the selection color shows through. */
    draftPromptBg?: string;
    /** Shadow used when one pane overhangs the other in `OverhangSplitPane`. */
    overhangShadow?: string;
}

/** Spacing, sizing, and typography tokens for `agentic-react-chat`. */
export interface ChatMetrics {
    fontFamily?: string;
    monoFamily?: string;
    fontSize?: string;
    radius?: string;
    radiusSm?: string;
    /** Total left gutter width for context bars & hover buttons (default 47px). */
    gutterWidth?: string;
    /** Initial width of an open margin note (default 200px). */
    noteMarginWidth?: string;
    messageGap?: string;
}

/** Complete theme: mix and match colors and metrics via object spread. */
export interface ChatTheme extends ChatColors, ChatMetrics {
    className?: string;
}

/** Crisp, modern greenfield light palette. */
export const lightColors: ChatColors = {
    colorScheme: 'light',
    background: '#f8fafc',
    surface: '#ffffff',
    surfaceElevated: '#ffffff',
    surfaceSubtle: '#f1f5f9',
    border: '#e2e8f0',
    borderStrong: '#cbd5e1',
    text: '#0f172a',
    textMuted: '#64748b',
    accent: '#2563eb',
    accentSoft: 'rgba(37, 99, 235, 0.12)',
    accentText: '#ffffff',
    userBubbleBg: '#eff6ff',
    userBubbleText: '#0f172a',
    codeBg: '#f1f5f9',
    danger: '#dc2626',
    warning: '#b45309',
    warningBg: 'rgba(245, 158, 11, 0.12)',
    tip: '#047857',
    tipBg: 'rgba(16, 185, 129, 0.11)',
    ok: '#15803d',
    question: '#0d9488',
    contextBarBg: '#e2e8f0',
    repeatBg: 'rgba(245, 158, 11, 0.08)',
    selectionMatchBg: 'rgba(37, 99, 235, 0.12)',
    housekeepingOpenBg: 'rgba(250, 204, 21, 0.3)',
    housekeepingConfirmedBg: 'rgba(16, 185, 129, 0.14)',
    draftPromptBg: 'rgba(250, 204, 21, 0.12)',
    overhangShadow: '-6px 0 24px rgba(15, 23, 42, 0.14)',
};

/** Sleek slate-obsidian greenfield dark palette. */
export const darkColors: ChatColors = {
    colorScheme: 'dark',
    background: '#0f1117',
    surface: '#161922',
    surfaceElevated: '#1d2230',
    surfaceSubtle: '#1a1e29',
    border: '#272d3d',
    borderStrong: '#384157',
    text: '#e6ebf5',
    textMuted: '#8d99ae',
    accent: '#60a5fa',
    accentSoft: 'rgba(96, 165, 250, 0.16)',
    accentText: '#0b1020',
    userBubbleBg: '#1e293b',
    userBubbleText: '#f1f5f9',
    codeBg: '#1b2030',
    danger: '#f87171',
    warning: '#fbbf24',
    warningBg: 'rgba(251, 191, 36, 0.12)',
    tip: '#34d399',
    tipBg: 'rgba(52, 211, 153, 0.12)',
    ok: '#4ade80',
    question: '#2dd4bf',
    contextBarBg: '#222',
    repeatBg: 'rgba(251, 191, 36, 0.07)',
    selectionMatchBg: 'rgba(96, 165, 250, 0.16)',
    housekeepingOpenBg: 'rgba(250, 204, 21, 0.2)',
    housekeepingConfirmedBg: 'rgba(52, 211, 153, 0.14)',
    draftPromptBg: 'rgba(234, 179, 8, 0.07)',
    overhangShadow: '-8px 0 28px rgba(0, 0, 0, 0.45)',
};

/** Follows the browser's `prefers-color-scheme` via CSS `light-dark()`. */
export const autoColors: ChatColors = makeAutoColors(lightColors, darkColors);

export const defaultMetrics: ChatMetrics = {
    fontFamily: "Inter, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif",
    monoFamily: "ui-monospace, 'Cascadia Code', 'JetBrains Mono', Consolas, monospace",
    fontSize: '15.4px',
    radius: '10px',
    radiusSm: '6px',
    gutterWidth: '47px',
    noteMarginWidth: '200px',
    messageGap: '14px',
};

export const compactMetrics: ChatMetrics = {
    ...defaultMetrics,
    fontSize: '14.3px',
    radius: '7px',
    messageGap: '10px',
};

export const lightTheme: ChatTheme = { ...lightColors, ...defaultMetrics };
export const darkTheme: ChatTheme = { ...darkColors, ...defaultMetrics };
export const autoTheme: ChatTheme = { ...autoColors, ...defaultMetrics };

const COLOR_VAR_MAP: Record<Exclude<keyof ChatColors, 'colorScheme'>, string> = {
    background: '--arc-bg',
    surface: '--arc-surface',
    surfaceElevated: '--arc-surface-elevated',
    surfaceSubtle: '--arc-surface-subtle',
    border: '--arc-border',
    borderStrong: '--arc-border-strong',
    text: '--arc-text',
    textMuted: '--arc-text-muted',
    accent: '--arc-accent',
    accentSoft: '--arc-accent-soft',
    accentText: '--arc-accent-text',
    userBubbleBg: '--arc-user-bg',
    userBubbleText: '--arc-user-text',
    codeBg: '--arc-code-bg',
    danger: '--arc-danger',
    warning: '--arc-warning',
    warningBg: '--arc-warning-bg',
    tip: '--arc-tip',
    tipBg: '--arc-tip-bg',
    ok: '--arc-ok',
    question: '--arc-question',
    contextBarBg: '--arc-context-bar-bg',
    repeatBg: '--arc-repeat-bg',
    selectionMatchBg: '--arc-selection-match-bg',
    housekeepingOpenBg: '--arc-housekeeping-open-bg',
    housekeepingConfirmedBg: '--arc-housekeeping-confirmed-bg',
    draftPromptBg: '--arc-draft-prompt-bg',
    overhangShadow: '--arc-overhang-shadow',
};

const METRIC_VAR_MAP: Record<keyof ChatMetrics, string> = {
    fontFamily: '--arc-font',
    monoFamily: '--arc-mono',
    fontSize: '--arc-font-size',
    radius: '--arc-radius',
    radiusSm: '--arc-radius-sm',
    gutterWidth: '--arc-gutter-width',
    noteMarginWidth: '--arc-note-margin-width',
    messageGap: '--arc-message-gap',
};

/** Converts a `ChatTheme` object to a dictionary of `--arc-*` CSS custom properties. */
export function themeToCssVars(theme: ChatTheme): Record<string, string> {
    const vars: Record<string, string> = {};
    if (theme.colorScheme) {
        vars.colorScheme = theme.colorScheme;
    }
    for (const [key, cssVar] of Object.entries(COLOR_VAR_MAP)) {
        const value = theme[key as keyof ChatColors];
        if (value !== undefined) {
            vars[cssVar] = value;
        }
    }
    for (const [key, cssVar] of Object.entries(METRIC_VAR_MAP)) {
        const value = theme[key as keyof ChatMetrics];
        if (value !== undefined) {
            vars[cssVar] = value;
        }
    }
    return vars;
}

/** Returns a CSS font size that is `ratio` times the theme's base `fontSize` (`--arc-font-size`). */
export function getScaledFontSize(ratio: number): string {
    return `calc(var(--arc-font-size) * ${ratio})`;
}

/** Produces `{ className, style }` to apply `theme` (object or CSS class name) to a container. */
export function themeProps(theme?: ChatTheme | string, extraClass?: string, extraStyle?: CSSProperties): {
    className?: string;
    style?: CSSProperties;
} {
    if (!theme) {
        return {
            ...(extraClass ? { className: extraClass } : {}),
            ...(extraStyle ? { style: extraStyle } : {}),
        };
    }
    if (typeof theme === 'string') {
        return {
            className: cx(extraClass, theme),
            ...(extraStyle ? { style: extraStyle } : {}),
        };
    }
    const vars = themeToCssVars(theme);
    return {
        className: cx(extraClass, theme.className),
        style: { ...(vars as CSSProperties), ...extraStyle },
    };
}

/** Applies `theme` directly to `target` (defaults to `document.documentElement`). */
export function applyTheme(theme: ChatTheme, target?: HTMLElement): () => void {
    const el = target ?? (typeof document !== 'undefined' ? document.documentElement : undefined);
    if (!el) {
        return () => {};
    }
    const vars = themeToCssVars(theme);
    const previous: Record<string, string> = {};
    for (const [key, value] of Object.entries(vars)) {
        if (key === 'colorScheme') {
            previous.colorScheme = el.style.colorScheme;
            el.style.colorScheme = value;
        } else {
            previous[key] = el.style.getPropertyValue(key);
            el.style.setProperty(key, value);
        }
    }
    return () => {
        for (const [key, prev] of Object.entries(previous)) {
            if (key === 'colorScheme') {
                el.style.colorScheme = prev;
            } else if (prev) {
                el.style.setProperty(key, prev);
            } else {
                el.style.removeProperty(key);
            }
        }
    };
}

function makeAutoColors(light: ChatColors, dark: ChatColors): ChatColors {
    const out: ChatColors = { colorScheme: 'light dark' };
    for (const key of Object.keys(light) as (keyof ChatColors)[]) {
        if (key === 'colorScheme') {
            continue;
        }
        const l = light[key];
        const d = dark[key];
        if (l && d) {
            out[key] = key === 'overhangShadow' ? l : `light-dark(${l}, ${d})`;
        }
    }
    return out;
}

import { darkColors, darkTheme, defaultMetrics, lightColors, lightTheme, type ChatTheme } from 'agentic-react-chat';

import type { ColorMode, ThemeId } from './demo-settings.js';

const paperMetrics = {
    ...defaultMetrics,
    fontFamily: "'Iowan Old Style', 'Palatino Linotype', Palatino, Georgia, serif",
    fontSize: '16px',
    radius: '4px',
    radiusSm: '3px',
};

/** A warm, bookish theme: cream paper and ink text in a serif face, or by lamplight when dark. */
const paper: Record<ColorMode, ChatTheme> = {
    light: {
        ...lightColors,
        ...paperMetrics,
        background: '#f6f0e4',
        surface: '#fffaf0',
        surfaceElevated: '#fffdf7',
        surfaceSubtle: '#efe6d4',
        border: '#e2d6bf',
        borderStrong: '#cdbb9a',
        text: '#2b2118',
        textMuted: '#7a6a55',
        accent: '#a4471f',
        accentSoft: 'rgba(164, 71, 31, 0.12)',
        accentText: '#fffaf0',
        userBubbleBg: '#f1e4cc',
        userBubbleText: '#2b2118',
        codeBg: '#efe6d4',
        contextBarBg: '#e2d6bf',
    },
    dark: {
        ...darkColors,
        ...paperMetrics,
        background: '#1c1813',
        surface: '#241f19',
        surfaceElevated: '#2c261e',
        surfaceSubtle: '#29231c',
        border: '#3b3328',
        borderStrong: '#57493a',
        text: '#eee3cf',
        textMuted: '#a8977e',
        accent: '#e08a5c',
        accentSoft: 'rgba(224, 138, 92, 0.16)',
        accentText: '#1c1813',
        userBubbleBg: '#382d21',
        userBubbleText: '#f3e8d4',
        codeBg: '#16130f',
        contextBarBg: '#3b3328',
    },
};

const synthwaveMetrics = { ...defaultMetrics, radius: '14px', radiusSm: '9px' };

/** Neon: deep purple, hot pink and cyan at night, or pastels at sunrise. */
const synthwave: Record<ColorMode, ChatTheme> = {
    light: {
        ...lightColors,
        ...synthwaveMetrics,
        background: '#fff4fb',
        surface: '#ffffff',
        surfaceElevated: '#ffffff',
        surfaceSubtle: '#fbe8f6',
        border: '#f0d0e8',
        borderStrong: '#dfa8d2',
        text: '#2a1145',
        textMuted: '#7d5a9e',
        accent: '#d81b84',
        accentSoft: 'rgba(216, 27, 132, 0.12)',
        accentText: '#ffffff',
        userBubbleBg: 'linear-gradient(135deg, #ffd6ee, #dcd6ff)',
        userBubbleText: '#2a1145',
        codeBg: '#f7ebfc',
        tip: '#0b8f9b',
        tipBg: 'rgba(11, 143, 155, 0.1)',
        question: '#0b8f9b',
        contextBarBg: '#f0d0e8',
        selectionMatchBg: 'rgba(11, 143, 155, 0.16)',
        draftPromptBg: 'rgba(216, 27, 132, 0.07)',
        overhangShadow: '-8px 0 28px rgba(216, 27, 132, 0.18)',
    },
    dark: {
        ...darkColors,
        ...synthwaveMetrics,
        background: '#1a1033',
        surface: '#22153f',
        surfaceElevated: '#2c1b52',
        surfaceSubtle: '#281a4a',
        border: '#3d2a6b',
        borderStrong: '#5b3f9a',
        text: '#f5e9ff',
        textMuted: '#b79ce0',
        accent: '#ff3cac',
        accentSoft: 'rgba(255, 60, 172, 0.18)',
        accentText: '#1a1033',
        userBubbleBg: 'linear-gradient(135deg, #3b1e6e, #5a1f6b)',
        userBubbleText: '#fff3fb',
        codeBg: '#140b29',
        danger: '#ff5c7a',
        warning: '#ffd166',
        warningBg: 'rgba(255, 209, 102, 0.14)',
        tip: '#2de2e6',
        tipBg: 'rgba(45, 226, 230, 0.12)',
        ok: '#7cff9b',
        question: '#2de2e6',
        contextBarBg: '#3d2a6b',
        repeatBg: 'rgba(255, 209, 102, 0.08)',
        selectionMatchBg: 'rgba(45, 226, 230, 0.2)',
        housekeepingOpenBg: 'rgba(255, 209, 102, 0.22)',
        housekeepingConfirmedBg: 'rgba(124, 255, 155, 0.16)',
        draftPromptBg: 'rgba(255, 60, 172, 0.1)',
        overhangShadow: '-8px 0 28px rgba(255, 60, 172, 0.25)',
    },
};

const christmasMetrics = { ...defaultMetrics, radius: '12px', radiusSm: '8px' };

/** Holly red and pine green on snow, or on a pine forest at night, with gold. The demo adds a
 *  string of lights (demo.css, `demo-theme-christmas`). */
const christmas: Record<ColorMode, ChatTheme> = {
    light: {
        ...lightColors,
        ...christmasMetrics,
        background: '#fbf8f3',
        surface: '#ffffff',
        surfaceElevated: '#ffffff',
        surfaceSubtle: '#f2ede3',
        border: '#e6dccb',
        borderStrong: '#cdbfa6',
        text: '#1d2a21',
        textMuted: '#5d6e61',
        accent: '#c0262d',
        accentSoft: 'rgba(192, 38, 45, 0.1)',
        accentText: '#ffffff',
        userBubbleBg: '#e3f0e5',
        userBubbleText: '#14361f',
        codeBg: '#f3efe6',
        warning: '#a16207',
        tip: '#1b7a3e',
        tipBg: 'rgba(27, 122, 62, 0.1)',
        ok: '#1b7a3e',
        contextBarBg: '#e6dccb',
    },
    dark: {
        ...darkColors,
        ...christmasMetrics,
        background: '#0d1f16',
        surface: '#12291d',
        surfaceElevated: '#183424',
        surfaceSubtle: '#152f21',
        border: '#244a36',
        borderStrong: '#356a4e',
        text: '#f6efe2',
        textMuted: '#a7c0af',
        accent: '#ef4b52',
        accentSoft: 'rgba(239, 75, 82, 0.18)',
        accentText: '#ffffff',
        userBubbleBg: 'linear-gradient(135deg, #8f1b22, #b8312f)',
        userBubbleText: '#fff7f0',
        codeBg: '#0a1810',
        warning: '#f2c14e',
        warningBg: 'rgba(242, 193, 78, 0.14)',
        tip: '#7fd99a',
        tipBg: 'rgba(127, 217, 154, 0.12)',
        ok: '#7fd99a',
        question: '#f2c14e',
        contextBarBg: '#244a36',
    },
};

/** The demo's themes, by id and color mode. */
export const DEMO_THEMES: Readonly<Record<ThemeId, Record<ColorMode, ChatTheme>>> = {
    default: { light: lightTheme, dark: darkTheme },
    paper,
    synthwave,
    christmas,
};

/** Replaces the gradients in a theme by their first colors, for heads that draw only plain colors. */
export function flattenGradients(theme: ChatTheme): ChatTheme {
    return Object.fromEntries(Object.entries(theme).map(([name, value]) =>
        [name, typeof value === 'string' ? value.replace(/^linear-gradient\(.*?(#[0-9a-f]+).*$/, '$1') : value]));
}

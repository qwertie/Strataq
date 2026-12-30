import { useState } from 'react';

/** The ways the homepage's demo can assemble ARC. */
export type ViewId = 'default' | 'wizard' | 'service' | 'projects';
/** The Hydral widget sets that the demo can render ARC with (see `widget-sets.tsx`). */
export type WidgetSetId = 'html' | 'retro' | 'mui' | '3d' | 'native' | 'terminal';
/** How the demo frames a widget set and groups its controls. */
export type PlatformId = 'browser' | 'phone' | 'terminal';
/** The ARC themes that the demo offers, each in a light and a dark version (see `themes.ts`). */
export type ThemeId = 'default' | 'paper' | 'synthwave' | 'christmas';
/** Chooses the light or dark version of a demo theme. */
export type ColorMode = 'light' | 'dark';
/** The features that the demo's push buttons turn on and off. */
export type FeatureId = 'allowNotes' | 'showMenu' | 'easterEggs';

/** What the controls under the demo's window choose. */
export interface DemoSettings extends Record<FeatureId, boolean> {
    view: ViewId;
    widgets: WidgetSetId;
    theme: ThemeId;
    mode: ColorMode;
}

export const VIEWS: readonly { id: ViewId; label: string }[] = [
    { id: 'default', label: 'Default' },
    { id: 'wizard', label: 'Wizard' },
    { id: 'service', label: 'Customer Service' },
    { id: 'projects', label: 'Projects' },
];

/** Platform groups shown by the demo controls and widget menu. */
export const PLATFORMS: readonly { id: PlatformId; label: string }[] = [
    { id: 'browser', label: 'Browser' },
    { id: 'phone', label: 'Phone' },
    { id: 'terminal', label: 'Terminal' },
];

/** A widget set, with a line about it to show under the demo's window. */
export interface WidgetSetInfo {
    id: WidgetSetId;
    platform: PlatformId;
    label: string;
    about: string;
}

/** Widget choices and captions used by the homepage demo. */
export const WIDGET_SETS: readonly WidgetSetInfo[] = [
    {
        id: 'html', platform: 'browser', label: 'HTML',
        about: 'Rendered as HTML by @loyc/hydral-html.',
    },
    {
        id: 'mui', platform: 'browser', label: 'MUI',
        about: 'Rendered with Material UI by @loyc/hydral-html-mui.',
    },
    {
        id: '3d', platform: 'browser', label: '3D',
        about: 'HTML on a lit 3D stage, by @loyc/hydral-html-3d.',
    },
    {
        id: 'retro', platform: 'browser', label: 'Retro 95',
        about: 'Seven HTML widgets restyled just for this site. '
            + 'Menus and other components inherit their Windows 95 look.',
    },
    {
        id: 'native', platform: 'phone', label: 'React Native',
        about: 'React Native components, shown here through react-native-web. The same code runs on Android.',
    },
    {
        id: 'terminal', platform: 'terminal', label: 'Text UI',
        about: 'Drawn as text, not HTML. The same code runs in a real terminal. '
            + 'This one takes the mouse and the keyboard, Tab included; press Ctrl+M to leave it.',
    },
];

export const MODES: readonly { id: ColorMode; label: string }[] = [
    { id: 'light', label: 'Light' },
    { id: 'dark', label: 'Dark' },
];

export const THEMES: readonly { id: ThemeId; label: string }[] = [
    { id: 'default', label: 'Default' },
    { id: 'paper', label: 'Paper' },
    { id: 'synthwave', label: 'Synthwave' },
    { id: 'christmas', label: 'Christmas' },
];

export const FEATURES: readonly { id: FeatureId; label: string }[] = [
    { id: 'allowNotes', label: 'Allow notes' },
    { id: 'showMenu', label: 'Show menu' },
    { id: 'easterEggs', label: 'Easter eggs' },
];

/** Gets a widget set's platform, label and caption. */
export function getWidgetSet(id: WidgetSetId): WidgetSetInfo {
    return WIDGET_SETS.find(set => set.id === id)!;
}

const STORAGE_KEY = 'arc-site-demo-settings';

/** The demo's settings and a function that changes some of them. `localStorage` keeps only the
 *  settings that the user chose, so that the others keep following their defaults (e.g. the theme
 *  is Christmas in December only). */
export function useDemoSettings() {
    const [settings, setSettings] = useState(loadSettings);
    return [settings, update] as const;

    function update(change: Partial<DemoSettings>) {
        setSettings({ ...settings, ...change });
        try {
            localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...loadSaved(), ...change }));
        } catch {
            // Storage may be unavailable (e.g. blocked site data); the settings last for this visit
        }
    }
}

/** The settings that apply when the user hasn't chosen otherwise: the browser's color mode, and
 *  the Christmas theme in December. */
export function getDefaultSettings(): DemoSettings {
    const prefersDark = typeof matchMedia === 'function' && matchMedia('(prefers-color-scheme: dark)').matches;
    return {
        view: 'default',
        widgets: 'html',
        theme: new Date().getMonth() === 11 ? 'christmas' : 'default',
        mode: prefersDark ? 'dark' : 'light',
        allowNotes: true,
        showMenu: true,
        easterEggs: false,
    };
}

function loadSettings(): DemoSettings {
    const defaults = getDefaultSettings();
    const saved = loadSaved();
    const features = FEATURES.map(({ id }) => [id, typeof saved[id] === 'boolean' ? saved[id] : defaults[id]]);
    return {
        view: pickId(VIEWS, saved.view) ?? defaults.view,
        widgets: pickId(WIDGET_SETS, saved.widgets) ?? defaults.widgets,
        theme: pickId(THEMES, saved.theme) ?? defaults.theme,
        mode: pickId(MODES, saved.mode) ?? defaults.mode,
        ...Object.fromEntries(features) as Record<FeatureId, boolean>,
    };
}

/** Gets the settings that the user chose, unvalidated, or none if storage is unavailable. */
function loadSaved(): Record<string, unknown> {
    try {
        const saved: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}');
        return typeof saved === 'object' && saved !== null ? saved as Record<string, unknown> : {};
    } catch {
        return {};
    }
}

/** Gets `id` if it is one of `options`' ids. */
function pickId<T extends string>(options: readonly { id: T }[], id: unknown): T | undefined {
    return options.find(option => option.id === id)?.id;
}

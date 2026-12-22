/** The page's colors: `light` or `dark`, or undefined to follow the system. */
export type Theme = 'light' | 'dark' | undefined;

const STORAGE_KEY = 'strataq.theme';

/** Gets the reader's choice of theme. */
export function getTheme(): Theme {
    const theme = document.documentElement.dataset.theme;
    return theme === 'light' || theme === 'dark' ? theme : undefined;
}

/** Switches the page to `theme` and remembers it in this browser. */
export function setTheme(theme: Theme) {
    try {
        if (theme)
            localStorage.setItem(STORAGE_KEY, theme);
        else
            localStorage.removeItem(STORAGE_KEY);
    } catch { /* not kept */ }
    if (theme)
        document.documentElement.dataset.theme = theme;
    else
        delete document.documentElement.dataset.theme;
}

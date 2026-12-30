import { htmlMuiHead } from '@loyc/hydral-html-mui';
import { createTheme, StyledEngineProvider, ThemeProvider, type PaletteColorOptions } from '@mui/material/styles';
import type { ChatTheme } from 'agentic-react-chat';
import { useMemo, type ReactNode } from 'react';

// The "MUI" widget set: Hydral's MUI head, loaded on demand (widget-sets.tsx) since MUI is big

export { htmlMuiHead };

/** Gives the MUI widgets in `children` a MUI theme made from an ARC theme's colors. MUI's styles
 *  go first in the page, so that ARC's chat.css overrides them where both style a widget. */
export function MuiTheme(p: { theme: ChatTheme; children: ReactNode }) {
    const muiTheme = useMemo(() => makeMuiTheme(p.theme), [p.theme]);
    return (
        <StyledEngineProvider injectFirst>
            <ThemeProvider theme={muiTheme}>{p.children}</ThemeProvider>
        </StyledEngineProvider>
    );
}

function makeMuiTheme(theme: ChatTheme) {
    return createTheme({
        palette: {
            mode: theme.colorScheme === 'dark' ? 'dark' : 'light',
            primary: makePaletteColor(theme.accent, theme.accentText),
            error: makePaletteColor(theme.danger),
            warning: makePaletteColor(theme.warning),
            success: makePaletteColor(theme.ok),
            background: { default: theme.background, paper: theme.surfaceElevated },
            text: { primary: theme.text, secondary: theme.textMuted },
            divider: theme.border,
        },
        typography: { fontFamily: theme.fontFamily },
        shape: { borderRadius: parseFloat(theme.radiusSm ?? '') || 4 },
    });
}

/** Makes a MUI palette color from an ARC color, or leaves MUI's default if there is none. */
function makePaletteColor(main: string | undefined, contrastText?: string): PaletteColorOptions | undefined {
    return main ? { main, ...contrastText && { contrastText } } : undefined;
}

import { tuiHead } from '@loyc/hydral-tui';
import { TuiBrowserHost } from '@loyc/hydral-tui/browser';
import type { ChatTheme } from 'agentic-react-chat';
import { useLayoutEffect, useRef, useState, type ReactNode } from 'react';

import { installChatStyles } from './chat-styles.js';

// The "Terminal" widget set: Hydral's terminal head, drawn in the page by TuiBrowserHost. It is
// loaded on demand (widget-sets.tsx).

export const head = tuiHead;

installChatStyles(tuiHead, { isTerminal: true });

/** A terminal that fills its parent, in the colors of `theme`. Its children render in a React
 *  root of their own, so they don't see the contexts around it. */
export function Terminal(p: { theme: ChatTheme; children: ReactNode }) {
    const frame = useRef<HTMLDivElement>(null);
    const [rows, setRows] = useState<number>();
    useLayoutEffect(() => {
        const observer = new ResizeObserver(measureRows);
        observer.observe(frame.current!);
        measureRows();
        return () => observer.disconnect();
    }, []);
    return (
        <div className="demo-terminal" ref={frame}>
            {rows && (
                <TuiBrowserHost rows={rows} background={p.theme.background} color={p.theme.text}
                    focusFirst={false} style={{ fontSize: FONT_SIZE }}>
                    {p.children}
                </TuiBrowserHost>
            )}
        </div>
    );

    function measureRows() {
        setRows(Math.max(MIN_ROWS, Math.floor(frame.current!.clientHeight / (FONT_SIZE * LINE_HEIGHT))));
    }
}

const FONT_SIZE = 14;
/** The line height that TuiBrowserHost gives its rows, in `em`s. */
const LINE_HEIGHT = 1.2;
const MIN_ROWS = 12;

import { useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

import { t } from '../i18n.ts';

/** Default width of help without wide content, in pixels. */
const POPUP_WIDTH = 380;

/** A small 🛈 symbol that shows `children` in a popup while the mouse is over it (or while it has keyboard
 *  focus). Preferred over `title` tooltips because it shows the reader that help exists. The popup stays open
 *  while the mouse is over it, so its text can be selected and copied. `width` gives wide content more room,
 *  limited to the window. Example:
 *
 *      <InfoTip>This is shown in a popup.</InfoTip>
 */
export function InfoTip(p: { children: ReactNode; width?: number }) {
    const icon = useRef<HTMLSpanElement>(null);
    const popup = useRef<HTMLDivElement>(null);
    const [place, setPlace] = useState<{ left: number; top: number; width: number }>();
    const hideTimer = useRef<number>(undefined);
    useLayoutEffect(() => {
        if (!place || !popup.current)
            return;
        const height = popup.current.getBoundingClientRect().height;
        const top = Math.max(window.scrollY + 8,
            Math.min(place.top, window.scrollY + window.innerHeight - height - 8));
        if (top !== place.top)
            setPlace({ ...place, top });
    }, [place]);

    return (
        <span ref={icon} className="infotip" tabIndex={0} aria-label={t('More information')}
            onMouseEnter={show} onMouseLeave={hideSoon} onFocus={show} onBlur={hideSoon}>
            🛈
            {place && createPortal(
                <div ref={popup} className="infotip-popup" role="tooltip" style={{ ...place,
                    maxWidth: 'calc(100vw - 16px)', maxHeight: 'calc(100vh - 16px)', overflow: 'auto' }}
                    onMouseEnter={() => clearTimeout(hideTimer.current)} onMouseLeave={hideSoon}>
                    {p.children}
                </div>, document.body)}
        </span>);

    function show() {
        clearTimeout(hideTimer.current);
        const r = icon.current!.getBoundingClientRect();
        const width = Math.min(p.width ?? POPUP_WIDTH, window.innerWidth - 16);
        const left = Math.max(8, Math.min(r.left - 16, window.innerWidth - width - 8));
        setPlace({ left: left + window.scrollX, top: r.bottom + 4 + window.scrollY, width });
    }
    function hideSoon() {
        hideTimer.current = window.setTimeout(() => setPlace(undefined), 150);
    }
}

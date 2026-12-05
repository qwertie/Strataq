import { useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

/** Width of the popup in pixels; also used to keep it inside the window. */
const POPUP_WIDTH = 380;

/** A small 🛈 symbol that shows `children` in a popup while the mouse is over it (or while it has keyboard
 *  focus). Preferred over `title` tooltips because it shows the reader that help exists. The popup stays open
 *  while the mouse is over it, so its text can be selected and copied. Example:
 *
 *      <InfoTip>This is shown in a popup.</InfoTip>
 */
export function InfoTip(p: { children: ReactNode }) {
    const icon = useRef<HTMLSpanElement>(null);
    const [place, setPlace] = useState<{ left: number; top: number }>();
    const hideTimer = useRef<number>(undefined);

    return (
        <span ref={icon} className="infotip" tabIndex={0} aria-label="More information"
            onMouseEnter={show} onMouseLeave={hideSoon} onFocus={show} onBlur={hideSoon}>
            🛈
            {place && createPortal(
                <div className="infotip-popup" role="tooltip" style={{ ...place, width: POPUP_WIDTH }}
                    onMouseEnter={() => clearTimeout(hideTimer.current)} onMouseLeave={hideSoon}>
                    {p.children}
                </div>, document.body)}
        </span>);

    function show() {
        clearTimeout(hideTimer.current);
        const r = icon.current!.getBoundingClientRect();
        const left = Math.max(8, Math.min(r.left - 16, window.innerWidth - POPUP_WIDTH - 8));
        setPlace({ left: left + window.scrollX, top: r.bottom + 4 + window.scrollY });
    }
    function hideSoon() {
        hideTimer.current = window.setTimeout(() => setPlace(undefined), 150);
    }
}

import { useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

/** Least room in pixels between a tip and the window's edges. */
const MARGIN = 8;
/** Room in pixels between a tip and its box. */
const GAP = 6;

/** A box that shows `tip` below it (above it near the window's bottom) while the mouse is over it, and follows
 *  changes to `tip`. A `title` tooltip would hide for a moment each time its text changed, as figures that change
 *  every second do. Line breaks in `tip` are kept. The tip is kept inside the window; a tip too tall for the room
 *  above or below the box covers it. Without a `tip`, it is a plain `div`. */
export function LiveTip(p: { tip?: string; children?: ReactNode; className?: string; style?: CSSProperties }) {
    const box = useRef<HTMLDivElement>(null);
    const popup = useRef<HTMLDivElement>(null);
    const [place, setPlace] = useState<{ left: number; top: number }>();
    useLayoutEffect(() => {
        if (!place || !popup.current || !box.current)
            return;
        const tip = popup.current.getBoundingClientRect(), r = box.current.getBoundingClientRect();
        const left = Math.max(MARGIN, Math.min(r.left, window.innerWidth - tip.width - MARGIN));
        const top = r.bottom + GAP + tip.height <= window.innerHeight - MARGIN ? r.bottom + GAP
            : r.top - GAP - tip.height >= MARGIN ? r.top - GAP - tip.height
            : Math.max(MARGIN, window.innerHeight - tip.height - MARGIN);
        if (left !== place.left || top !== place.top)
            setPlace({ left, top });
    }, [place, p.tip]);

    return (
        <div ref={box} className={p.className} style={p.style} onMouseLeave={() => setPlace(undefined)}
            // (first at the window's left, so that the tip is measured at its full width before it is placed)
            onMouseEnter={() => setPlace({ left: MARGIN, top: box.current!.getBoundingClientRect().bottom + GAP })}>
            {p.children}
            {place && p.tip && createPortal(<div ref={popup} className="live-tip" role="tooltip" style={place}>
                {p.tip}</div>, document.body)}
        </div>);
}

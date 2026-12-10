import { useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

/** A box that shows `tip` below it (above it near the window's bottom) while the mouse is over it, and follows
 *  changes to `tip`. A `title` tooltip would hide for a moment each time its text changed, as figures that change
 *  every second do. Line breaks in `tip` are kept. Without a `tip`, it is a plain `div`. */
export function LiveTip(p: { tip?: string; children?: ReactNode; className?: string; style?: CSSProperties }) {
    const box = useRef<HTMLDivElement>(null);
    const popup = useRef<HTMLDivElement>(null);
    const [place, setPlace] = useState<{ left: number; top: number }>();
    useLayoutEffect(() => {
        if (!place || !popup.current || !box.current)
            return;
        const height = popup.current.getBoundingClientRect().height, r = box.current.getBoundingClientRect();
        const top = r.bottom + 6 + height > window.innerHeight ? r.top - height - 6 : r.bottom + 6;
        if (top !== place.top)
            setPlace({ ...place, top });
    }, [place, p.tip]);

    return (
        <div ref={box} className={p.className} style={p.style} onMouseLeave={() => setPlace(undefined)}
            onMouseEnter={() => {
                const r = box.current!.getBoundingClientRect();
                setPlace({ left: Math.max(8, Math.min(r.left, window.innerWidth - 348)), top: r.bottom + 6 });
            }}>
            {p.children}
            {place && p.tip && createPortal(<div ref={popup} className="live-tip" role="tooltip" style={place}>
                {p.tip}</div>, document.body)}
        </div>);
}

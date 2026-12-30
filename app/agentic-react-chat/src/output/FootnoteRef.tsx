import { c, m } from '@loyc/hydral/react';
import type {} from '@loyc/hydral-html';
import { useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

import { placePopover } from '../widgets/place-popover.js';

/** Props for `FootnoteRef`. */
export interface FootnoteRefProps {
    /** The marker shown in the text. */
    label: string;
    /** Renders the note, shown in a popover while the marker is hovered or focused. */
    renderNote: () => ReactNode;
    /** Called when the marker is clicked, or activated with Enter. */
    onClick?(): void;
}

const HIDE_DELAY_MS = 150;
const MARGIN = 8;

/** A superscript footnote marker that shows its note in a popover while hovered or focused. The
 *  popover is portaled into the enclosing `.arc-markdown` so it can hold blocks (paragraphs, lists)
 *  and isn't clipped, while still inheriting the theme. Only heads that render HTML show it. */
export function FootnoteRef(p: FootnoteRefProps) {
    const [shown, setShown] = useState<{ anchor: DOMRect; container: Element }>();
    const markerRef = useRef<HTMLSpanElement>(null);
    const hideTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
    const active = useRef({ hovered: false, focused: false });
    const popoverId = useId();
    useEffect(() => () => clearTimeout(hideTimer.current), []);

    return (
        <m.Span
            className={p.onClick ? 'arc-footnote-ref arc-footnote-ref-clickable' : 'arc-footnote-ref'}
            role={p.onClick ? 'button' : undefined}
            onClick={p.onClick && (() => p.onClick?.())}
            onKeyDown={p.onClick && (e => {
                if (e.key === 'Enter') {
                    p.onClick?.();
                }
            })}
            aria-describedby={shown ? popoverId : undefined}
            onFocus={() => setActive('focused', true)}
            onBlur={() => setActive('focused', false)}
            htmlSpan={{
                ref: markerRef,
                tabIndex: 0,
                onMouseEnter: () => setActive('hovered', true),
                onMouseLeave: () => setActive('hovered', false),
            }}
        >
            {p.label}
            {shown && <c.Html>
                {createPortal(
                    <div
                        ref={place}
                        id={popoverId}
                        className="arc-footnote-popover"
                        role="tooltip"
                    >
                        {p.renderNote()}
                    </div>,
                    shown.container,
                )}
            </c.Html>}
        </m.Span>
    );

    /** Shows the note while the marker (or its popover) is hovered or focused. */
    function setActive(kind: keyof typeof active.current, isActive: boolean) {
        active.current[kind] = isActive;
        clearTimeout(hideTimer.current);
        const marker = markerRef.current;
        if (isActive) {
            if (marker && !shown) {
                setShown({
                    anchor: marker.getBoundingClientRect(),
                    container: marker.closest('.arc-markdown') ?? document.body,
                });
            }
        } else if (!active.current.hovered && !active.current.focused) {
            hideTimer.current = setTimeout(() => setShown(undefined), HIDE_DELAY_MS);
        }
    }

    /** Keeps the popover inside the window, flipping it above the marker if it doesn't fit below. */
    function place(popover: HTMLDivElement | null) {
        if (shown) {
            placePopover(popover, shown.anchor, { margin: MARGIN });
        }
    }
}

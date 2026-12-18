/** Options for `placePopover`. */
export interface PlacePopoverOptions {
    /** Space kept between the popover and the window's edges (default: 8). */
    margin?: number;
    /** Places the popover beside the anchor (right, or else left) instead of under or above it,
     *  falling back to under or above if it fits on neither side, scrolling its content if
     *  needed to keep it clear of the anchor. */
    beside?: boolean;
}

/** Gap between a popover and its anchor. */
const GAP = 4;

/** Places a `position: fixed` popover under `anchor`, or above it if it doesn't fit below, keeping
 *  it inside the window; or beside `anchor` without covering it if `options.beside`. Call it from
 *  the popover's `ref` callback. */
export function placePopover(popover: HTMLElement | null, anchor: DOMRect, options: PlacePopoverOptions = {}): void {
    if (popover) {
        const margin = options.margin ?? 8;
        if (options.beside) {
            popover.style.maxHeight = '';
        }
        const width = popover.offsetWidth;
        const height = popover.offsetHeight;
        const rightSide = anchor.right + GAP;
        const leftSide = anchor.left - GAP - width;
        const sideLeft = rightSide + width + margin <= window.innerWidth ? rightSide
            : leftSide >= margin ? leftSide
            : undefined;
        if (options.beside && sideLeft !== undefined) {
            popover.style.left = `${sideLeft}px`;
            popover.style.top = `${Math.max(margin, Math.min(anchor.top, window.innerHeight - height - margin))}px`;
        } else {
            const left = Math.min(anchor.left, window.innerWidth - width - margin);
            popover.style.left = `${Math.max(margin, left)}px`;
            const below = anchor.bottom + GAP;
            const fitsBelow = below + height + margin <= window.innerHeight;
            if (options.beside) {
                const belowSpace = Math.max(0, window.innerHeight - below - margin);
                const aboveSpace = Math.max(0, anchor.top - GAP - margin);
                const useBelow = fitsBelow || (height > aboveSpace && belowSpace >= aboveSpace);
                popover.style.boxSizing = 'border-box';
                popover.style.maxHeight = `${useBelow ? belowSpace : aboveSpace}px`;
                popover.style.overflowY = 'auto';
                popover.style.top = `${useBelow ? below : Math.max(margin, anchor.top - popover.offsetHeight - GAP)}px`;
            } else {
                popover.style.top = `${fitsBelow ? below : Math.max(margin, anchor.top - height - GAP)}px`;
            }
        }
    }
}

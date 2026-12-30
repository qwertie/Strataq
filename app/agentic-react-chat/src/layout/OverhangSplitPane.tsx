import type { Holder } from '@loyc/hydral';
import { computeOverlapSplit } from '@loyc/hydral/impl';
import { c, isHtmlHead, type SplitPaneSide } from '@loyc/hydral/react';
import type {} from '@loyc/hydral-html';
import React, { useEffect, useId, useMemo, useRef, useState } from 'react';

import { reactive } from '../reactivity.js';
import { cx, makePartProps, type PartStyle } from '../styles.js';
import { t } from '../translation.js';

export type OverhangFocus = 'left' | 'right';

/** Keeps the closed right pane at zero without using `c.SplitPane`'s remembered numeric size. */
const CLOSED_SIZE: Holder<number> = { get: () => 0, set() {} };

/** Pure layout calculation for `OverhangSplitPane`, exported for unit testing.
 *  Each pane stores a preferred width (quasi-minimum). Either pane can grow larger than its
 *  preferred size when space is abundant, but never shrinks below it unless the container itself
 *  is narrower. When `leftPreferred + rightPreferred > containerWidth`, the focused pane
 *  overhangs the unfocused pane in front (`zIndex: 2` vs `1`), and dragging the divider adjusts
 *  only the focused pane's preferred width. */
export interface OverhangGeometry {
    overhanging: boolean;
    leftWidth: number;
    rightWidth: number;
    /** Distance from container's left edge to the divider. */
    dividerX: number;
}

export function computeOverhangGeometry(
    containerWidth: number,
    leftPreferred: number,
    rightPreferred: number,
    leftMin: number,
    rightMin: number,
    focused: OverhangFocus,
): OverhangGeometry {
    const pane = focused === 'left' ? 0 : 1;
    const split = computeOverlapSplit(containerWidth, [leftPreferred, rightPreferred], [leftMin, rightMin], pane);
    const [leftWidth, rightWidth] = split.sizes;
    return { overhanging: split.overlapping, leftWidth, rightWidth, dividerX: split.separatorAt };
}

export interface OverhangSplitPaneProps extends PartStyle {
    /** Whether the right panel is currently open. When false, the left panel fills 100%. */
    rightOpen: boolean;
    /** Preferred (quasi-minimum) width of the left (chat) panel in px (default 600). */
    leftPreferred?: Holder<number> | number;
    /** Preferred (quasi-minimum) width of the right panel in px (default 700). */
    rightPreferred?: Holder<number> | number;
    /** Hard minimum width of the left panel in px (default 240). */
    leftMinWidth?: number;
    /** Hard minimum width of the right panel in px (default 160). */
    rightMinWidth?: number;
    /** Currently focused panel (brought to front on click without resizing). */
    focused?: OverhangFocus;
    onFocusChange?(next: OverhangFocus): void;
    left: React.ReactNode;
    right: React.ReactNode;
    parts?: {
        left?: PartStyle;
        right?: PartStyle;
        divider?: PartStyle;
    };
}

/** Focus-aware horizontal split pane where either side has a preferred quasi-minimum width and
 *  overhangs the other when the container is too narrow to hold both side by side: `c.SplitPane`
 *  from `@loyc/hydral/react` with settings for both panes, and a zero-width right pane while it
 *  is closed. */
export const OverhangSplitPane = reactive(function OverhangSplitPane(p: OverhangSplitPaneProps) {
    const [localLeft, setLocalLeft] = useState(typeof p.leftPreferred === 'number' ? p.leftPreferred : 600);
    const [localRight, setLocalRight] = useState(typeof p.rightPreferred === 'number' ? p.rightPreferred : 700);
    const [localFocus, setLocalFocus] = useState<OverhangFocus>('right');
    const paneIds = [useId(), useId()];

    const focused = p.focused ?? localFocus;
    const focusedPane = useMemo<Holder<0 | 1>>(() => ({
        get: () => (focused === 'left' ? 0 : 1),
        set: pane => changeFocus(pane === 0 ? 'left' : 'right'),
    }), [focused]);

    const leftHolder: Holder<number> = typeof p.leftPreferred === 'object' && p.leftPreferred !== null
        ? p.leftPreferred
        : { get: () => localLeft, set: v => setLocalLeft(v) };
    const rightHolder: Holder<number> = typeof p.rightPreferred === 'object' && p.rightPreferred !== null
        ? p.rightPreferred
        : { get: () => localRight, set: v => setLocalRight(v) };

    const onFocusChangeRef = useRef(p.onFocusChange);
    onFocusChangeRef.current = p.onFocusChange;

    // When right panel opens, give it focus so it surfaces cleanly on top if overhanging.
    const prevOpenRef = useRef(p.rightOpen);
    useEffect(() => {
        if (p.rightOpen && !prevOpenRef.current) {
            changeFocus('right');
        }
        prevOpenRef.current = p.rightOpen;
    }, [p.rightOpen]);

    useEffect(() => {
        if (!p.rightOpen || !isHtmlHead() || typeof window === 'undefined') {
            return;
        }
        let timer: ReturnType<typeof setTimeout>;
        window.addEventListener('blur', handleBlur);
        return () => {
            clearTimeout(timer);
            window.removeEventListener('blur', handleBlur);
        };

        function handleBlur() {
            // A sandboxed frame receives pointer events in its own document.
            timer = setTimeout(() => {
                const frame = document.activeElement;
                const paneId = frame instanceof HTMLIFrameElement ? frame.closest('.arc-overhang-pane')?.id : undefined;
                const pane = paneIds.indexOf(paneId ?? '');
                if (pane >= 0) {
                    changeFocus(pane === 0 ? 'left' : 'right');
                }
            }, 0);
        }
    }, [p.rightOpen]);

    const leftMin = p.leftMinWidth ?? 240;
    const rightMin = p.rightMinWidth ?? 160;
    const overhanging = (pane: OverhangFocus) => cx('arc-overhang-pane', `arc-overhang-${pane}`,
        p.rightOpen && focused === pane && 'arc-pane-focused');
    const left: SplitPaneSide = {
        ...makePartProps(p.parts?.left, overhanging('left')), id: paneIds[0], size: leftHolder, minSize: leftMin,
    };
    // While the right pane is closed, only it has settings, a width of 0, so the left one fills the space.
    // So `parts.left` (and the arc-overhang-left class) apply only while the right pane is open: Hydral's
    // SplitPane styles a pane only through its settings, which need a size. TODO: let Hydral take
    // a side's settings without a size, as the pane that fills the rest.
    const right: SplitPaneSide = {
        ...makePartProps(p.parts?.right, overhanging('right')), id: paneIds[1],
        ...p.rightOpen ? { size: rightHolder, minSize: rightMin } : { size: CLOSED_SIZE },
    };
    return (
        <c.SplitPane {...makePartProps(p, 'arc-overhang-root')} left={p.rightOpen ? left : undefined} right={right}
            focused={focusedPane}
            inSeparator={{
                ...makePartProps(p.parts?.divider, cx('arc-overhang-divider', !p.rightOpen && 'arc-closed')),
                keyStep: 20,
                'aria-label': t('Resize panels'),
            }}>
            {p.left}
            {p.rightOpen ? p.right : null}
        </c.SplitPane>
    );

    function changeFocus(next: OverhangFocus) {
        if (onFocusChangeRef.current) {
            onFocusChangeRef.current(next);
        } else {
            setLocalFocus(next);
        }
    }
});

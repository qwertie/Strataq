import type { Holder } from 'holders';
import React, { useEffect, useMemo, useRef, useState } from 'react';

import { t } from '../i18n.js';
import { reactive } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import type { PartStyle } from '../types.js';
import { Draggable } from './Draggable.js';

export type OverhangFocus = 'left' | 'right';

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
    const W = Math.max(0, containerWidth);
    const lPref = Math.max(leftMin, leftPreferred);
    const rPref = Math.max(rightMin, rightPreferred);

    if (W <= 0) {
        return { overhanging: false, leftWidth: lPref, rightWidth: rPref, dividerX: lPref };
    }

    if (lPref + rPref <= W) {
        // Both fit with room to spare: the unfocused side absorbs extra space so dragging the
        // focused divider directly tracks the pointer while neither side shrinks below preferred.
        const leftWidth = focused === 'left' ? lPref : W - rPref;
        const rightWidth = W - leftWidth;
        return { overhanging: false, leftWidth, rightWidth, dividerX: leftWidth };
    }

    // Overhang mode: each pane gets its preferred width (capped at W) and overlaps the other.
    const leftWidth = Math.min(W, lPref);
    const rightWidth = Math.min(W, rPref);
    const dividerX = focused === 'right' ? W - rightWidth : leftWidth;
    return { overhanging: true, leftWidth, rightWidth, dividerX };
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
 *  overhangs the other when the container is too narrow to hold both side by side. */
export const OverhangSplitPane = reactive(function OverhangSplitPane(p: OverhangSplitPaneProps) {
    const containerRef = useRef<HTMLDivElement>(null);
    const [containerWidth, setContainerWidth] = useState(0);
    const [localLeft, setLocalLeft] = useState(typeof p.leftPreferred === 'number' ? p.leftPreferred : 600);
    const [localRight, setLocalRight] = useState(typeof p.rightPreferred === 'number' ? p.rightPreferred : 700);
    const [localFocus, setLocalFocus] = useState<OverhangFocus>('right');

    const leftMin = p.leftMinWidth ?? 240;
    const rightMin = p.rightMinWidth ?? 160;
    const focused = p.focused ?? localFocus;

    const leftHolder: Holder<number> = typeof p.leftPreferred === 'object' && p.leftPreferred !== null
        ? p.leftPreferred
        : { get: () => localLeft, set: v => setLocalLeft(v) };
    const rightHolder: Holder<number> = typeof p.rightPreferred === 'object' && p.rightPreferred !== null
        ? p.rightPreferred
        : { get: () => localRight, set: v => setLocalRight(v) };

    useEffect(() => {
        const el = containerRef.current;
        if (!el) {
            return;
        }
        const update = () => setContainerWidth(el.clientWidth);
        update();
        if (typeof ResizeObserver !== 'undefined') {
            const ro = new ResizeObserver(update);
            ro.observe(el);
            return () => ro.disconnect();
        }
        window.addEventListener('resize', update);
        return () => window.removeEventListener('resize', update);
    }, []);

    const onFocusChangeRef = useRef(p.onFocusChange);
    onFocusChangeRef.current = p.onFocusChange;

    // When right panel opens, give it focus so it surfaces cleanly on top if overhanging.
    const prevOpenRef = useRef(p.rightOpen);
    useEffect(() => {
        if (p.rightOpen && !prevOpenRef.current) {
            if (onFocusChangeRef.current) {
                onFocusChangeRef.current('right');
            } else {
                setLocalFocus('right');
            }
        }
        prevOpenRef.current = p.rightOpen;
    }, [p.rightOpen]);

    useEffect(() => {
        if (!p.rightOpen) {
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
                if (frame instanceof HTMLIFrameElement && containerRef.current?.contains(frame)) {
                    const pane = frame.closest('.arc-overhang-right') ? 'right' : 'left';
                    if (onFocusChangeRef.current) {
                        onFocusChangeRef.current(pane);
                    } else {
                        setLocalFocus(pane);
                    }
                }
            }, 0);
        }
    }, [p.rightOpen]);

    const geom = computeOverhangGeometry(
        containerWidth, leftHolder.get(), rightHolder.get(), leftMin, rightMin, focused,
    );

    const activeHolder = useMemo<Holder<number>>(() => ({
        get: () => (focused === 'right' ? rightHolder.get() : leftHolder.get()),
        set: (proposed: number) => {
            const min = focused === 'right' ? rightMin : leftMin;
            const max = containerWidth > 0 ? Math.max(min, containerWidth) : proposed;
            const clamped = Math.max(min, Math.min(max, proposed));
            if (focused === 'right') {
                rightHolder.set(clamped);
            } else {
                leftHolder.set(clamped);
            }
        },
    }), [focused, leftHolder, rightHolder, leftMin, rightMin, containerWidth]);

    function setFocus(next: OverhangFocus) {
        if (p.onFocusChange) {
            p.onFocusChange(next);
        } else {
            setLocalFocus(next);
        }
    }

    if (!p.rightOpen) {
        return (
            <div ref={containerRef} {...makePartProps(p, 'arc-overhang-root')}>
                <div {...makePartProps(p.parts?.left, 'arc-overhang-pane arc-overhang-left', { width: '100%' })}>
                    {p.left}
                </div>
            </div>
        );
    }

    const leftOnTop = focused === 'left';
    const rightOnTop = focused === 'right';

    const activeMin = focused === 'right' ? rightMin : leftMin;
    const activeMax = containerWidth > 0 ? Math.max(activeMin, containerWidth) : undefined;
    const activeCurrent = focused === 'right' ? geom.rightWidth : geom.leftWidth;

    return (
        <div ref={containerRef} {...makePartProps(p, cx('arc-overhang-root', geom.overhanging && 'arc-overhanging'))}>
            <div
                {...makePartProps(
                    p.parts?.left,
                    cx('arc-overhang-pane arc-overhang-left', leftOnTop && 'arc-pane-focused'),
                    {
                        left: 0,
                        width: containerWidth > 0 ? geom.leftWidth : '50%',
                        zIndex: leftOnTop ? 2 : 1,
                    },
                )}
                onPointerDown={() => setFocus('left')}
            >
                {p.left}
            </div>

            <div
                {...makePartProps(
                    p.parts?.right,
                    cx('arc-overhang-pane arc-overhang-right', rightOnTop && 'arc-pane-focused'),
                    {
                        right: 0,
                        width: containerWidth > 0 ? geom.rightWidth : '50%',
                        zIndex: rightOnTop ? 2 : 1,
                    },
                )}
                onPointerDown={() => setFocus('right')}
            >
                {p.right}
            </div>

            <Draggable
                tabIndex={0}
                role="separator"
                aria-orientation="vertical"
                aria-label={t('Resize panels')}
                aria-valuemin={activeMin}
                aria-valuemax={activeMax}
                aria-valuenow={Math.round(activeCurrent)}
                xValue={activeHolder}
                xPerPixel={focused === 'right' ? -1 : 1}
                onKeyDown={handleDividerKeyDown}
                {...makePartProps(p.parts?.divider, 'arc-overhang-divider', {
                    left: containerWidth > 0 ? geom.dividerX - 3 : '50%',
                    zIndex: 3,
                })}
            />
        </div>
    );

    function handleDividerKeyDown(event: React.KeyboardEvent<HTMLDivElement>) {
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') {
            return;
        }
        event.preventDefault();
        const step = event.shiftKey ? 50 : 20;
        const delta = event.key === 'ArrowRight' ? step : -step;
        const sign = focused === 'right' ? -1 : 1;
        activeHolder.set(activeHolder.get() + delta * sign);
    }
});

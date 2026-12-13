import type { Holder } from 'holders';
import React, { useMemo, useState } from 'react';

import { reactive } from '../reactivity.js';
import { makePartProps } from '../styles.js';
import type { PartStyle } from '../types.js';
import { Draggable, type DraggableProps } from './Draggable.js';

export interface SplitPaneProps extends PartStyle {
    /** Which child's size is controlled by `size` (`top`/`bottom` stacks vertically;
     *  `left`/`right` splits horizontally). Default: `'top'`. */
    primary?: 'top' | 'bottom' | 'left' | 'right';
    /** Controlled `Holder<number>` or initial numeric size in pixels. */
    size: Holder<number> | number;
    minSize?: number;
    maxSize?: number;
    clampSize?(proposedSize: number): number;
    /** Props forwarded to the `<Draggable>` divider. */
    separatorProps?: DraggableProps;
    /** Style overrides for the primary wrapper `<div>`. */
    primaryPart?: PartStyle;
    /** When true, omits the outer flex container and returns a fragment. */
    noContainer?: boolean;
    children: [React.ReactNode, React.ReactNode];
}

/** Renders two panes separated by a draggable divider. Adapted from Barreleye's `SplitPane`
 *  to use `ReactivityAdapter`, `holders`, and append-by-default `PartStyle`. */
export const SplitPane = reactive(function SplitPane(p: SplitPaneProps) {
    const [localSize, setLocalSize] = useState(typeof p.size === 'number' ? p.size : p.size.get());
    const sizeHolder: Holder<number> = typeof p.size === 'number'
        ? { get: () => localSize, set: v => setLocalSize(v) }
        : p.size;

    const isVertical = p.primary !== 'left' && p.primary !== 'right';
    const dragSign = p.primary === 'bottom' || p.primary === 'right' ? -1 : 1;
    const currentSize = sizeHolder.get();

    const clampedHolder = useMemo<Holder<number>>(() => ({
        get: () => sizeHolder.get(),
        set: (next: number) => {
            let value = p.clampSize ? p.clampSize(next) : next;
            const min = p.minSize ?? 0;
            if (value < min) {
                value = min;
            }
            if (p.maxSize != null && value > p.maxSize) {
                value = p.maxSize;
            }
            sizeHolder.set(value);
        },
    }), [sizeHolder, p.clampSize, p.minSize, p.maxSize]);

    const primaryStyle = isVertical ? { height: currentSize, flexShrink: 0 } : { width: currentSize, flexShrink: 0 };
    const wrappedFirst = p.primary === 'bottom' || p.primary === 'right'
        ? p.children[0]
        : <div {...makePartProps(p.primaryPart, 'arc-split-primary', primaryStyle)}>{p.children[0]}</div>;
    const wrappedSecond = p.primary === 'bottom' || p.primary === 'right'
        ? <div {...makePartProps(p.primaryPart, 'arc-split-primary', primaryStyle)}>{p.children[1]}</div>
        : p.children[1];

    const dividerClass = isVertical ? 'arc-split-bar arc-split-bar-h' : 'arc-split-bar arc-split-bar-v';
    const divider = (
        <Draggable
            tabIndex={0}
            role="separator"
            aria-orientation={isVertical ? 'horizontal' : 'vertical'}
            {...p.separatorProps}
            {...makePartProps(
                { className: p.separatorProps?.className, style: p.separatorProps?.style },
                dividerClass,
            )}
            {...(isVertical
                ? { yValue: clampedHolder, yPerPixel: dragSign }
                : { xValue: clampedHolder, xPerPixel: dragSign })}
        />
    );

    if (p.noContainer) {
        return (
            <>
                {wrappedFirst}
                {divider}
                {wrappedSecond}
            </>
        );
    }

    return (
        <div {...makePartProps(p, 'arc-split-pane', {
            display: 'flex',
            flexDirection: isVertical ? 'column' : 'row',
            overflow: 'hidden',
        })}>
            {wrappedFirst}
            {divider}
            {wrappedSecond}
        </div>
    );
});

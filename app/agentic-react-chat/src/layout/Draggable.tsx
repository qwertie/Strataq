import { m, type DraggableProps as HydralDraggableProps } from '@loyc/hydral/react';
import type {} from '@loyc/hydral-html';
import React from 'react';

/** Props for `Draggable`: those of `m.Draggable`, plus `tabIndex`. */
export type DraggableProps = HydralDraggableProps & {
    /** Makes it focusable on HTML heads without the arrow keys of `keyStep`, e.g. for a handle
     *  whose `onKeyDown` handles them. */
    tabIndex?: number;
};

/** A handle that the pointer drags to adjust an `xValue` and/or `yValue` `Holder`; Escape cancels
 *  a drag and restores the values. ARC's name for `m.Draggable` from `@loyc/hydral/react`. */
export function Draggable(p: DraggableProps) {
    return <m.Draggable {...getDraggableProps(p)} />;
}

/** Converts `DraggableProps` to the props of `m.Draggable`. */
export function getDraggableProps({ tabIndex, ...p }: DraggableProps): HydralDraggableProps {
    return tabIndex === undefined ? p : { ...p, htmlDiv: { tabIndex, ...p.htmlDiv } };
}

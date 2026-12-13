import type { Holder } from 'holders';
import React, { useEffect, useRef, useState } from 'react';

import { reactive } from '../reactivity.js';

export type DraggableProps = Omit<React.HTMLAttributes<HTMLDivElement>, 'onClick'> & {
    xValue?: Holder<number>;
    yValue?: Holder<number>;
    /** Amount by which to change `xValue` per horizontal pixel dragged (default 1). */
    xPerPixel?: number | (() => number);
    /** Amount by which to change `yValue` per vertical pixel dragged (default 1). */
    yPerPixel?: number | (() => number);
    /** If provided, values are not modified until this returns true. */
    hasMovedEnough?(deltaX: number, deltaY: number): boolean;
    onDragButtonDown?(event: React.PointerEvent<HTMLDivElement>): void;
    onStartDrag?(): void;
    onStopDrag?(event?: PointerEvent | KeyboardEvent): void;
    onClick?(event: PointerEvent): void;
};

/** An unstyled div that can be pointer-dragged to adjust an `xValue` and/or `yValue` `Holder`.
 *  Adapted from `datatable-tree`; supports Escape to cancel and restore initial values. */
export const Draggable = reactive(function Draggable(p: DraggableProps) {
    const ref = useRef<HTMLDivElement>(null);
    const [dragState] = useState({
        movedEnough: false,
        initialX: Number.NaN,
        initialY: Number.NaN,
        initialXValue: 0,
        initialYValue: 0,
        stopDragging: (_event?: PointerEvent | KeyboardEvent) => {},
    });

    useEffect(() => () => dragState.stopDragging(), [dragState]);

    const {
        xValue, yValue, xPerPixel, yPerPixel,
        hasMovedEnough, onDragButtonDown, onStartDrag, onStopDrag, onClick,
        onPointerDown: userOnPointerDown,
        ...rest
    } = p;

    return (
        <div ref={ref} {...rest} onPointerDown={(xValue || yValue) ? onPointerDown : userOnPointerDown}/>
    );

    function onPointerDown(event: React.PointerEvent<HTMLDivElement>) {
        userOnPointerDown?.(event);
        if (event.button === 0 && ref.current) {
            event.preventDefault();
            ref.current.focus();

            dragState.initialX = event.clientX;
            dragState.initialY = event.clientY;
            dragState.initialXValue = xValue?.get() ?? 0;
            dragState.initialYValue = yValue?.get() ?? 0;
            dragState.movedEnough = false;
            dragState.stopDragging = stopDragging;

            if (typeof ref.current.setPointerCapture === 'function') {
                try {
                    ref.current.setPointerCapture(event.pointerId);
                } catch { /* synthetic events in jsdom may lack active pointerId */ }
            }

            document.addEventListener('pointerup', stopDragging);
            document.addEventListener('lostpointercapture', stopDragging);
            document.addEventListener('pointermove', onPointerMove);
            ref.current.addEventListener('keydown', onKeyDown);

            onDragButtonDown?.(event);
        }

        function stopDragging(ev?: PointerEvent | KeyboardEvent) {
            document.removeEventListener('pointerup', stopDragging);
            document.removeEventListener('lostpointercapture', stopDragging);
            document.removeEventListener('pointermove', onPointerMove);
            ref.current?.removeEventListener('keydown', onKeyDown);
            dragState.stopDragging = () => {};

            if (dragState.movedEnough) {
                onStopDrag?.(ev);
            } else if (ev && (ev.type === 'pointerup' || ev.type === 'lostpointercapture')) {
                onClick?.(ev as PointerEvent);
            }
        }

        function onKeyDown(ev: KeyboardEvent) {
            if (ev.key === 'Escape') {
                ev.stopPropagation();
                stopDragging(ev);
                xValue?.set(dragState.initialXValue);
                yValue?.set(dragState.initialYValue);
            }
        }

        function onPointerMove(ev: PointerEvent) {
            const deltaX = ev.clientX - dragState.initialX;
            const deltaY = ev.clientY - dragState.initialY;
            if (dragState.movedEnough || !hasMovedEnough || hasMovedEnough(deltaX, deltaY)) {
                if (!dragState.movedEnough) {
                    dragState.movedEnough = true;
                    onStartDrag?.();
                }
                const nextX = dragState.initialXValue + deltaX * (readScale(xPerPixel) ?? 1);
                const nextY = dragState.initialYValue + deltaY * (readScale(yPerPixel) ?? 1);
                xValue?.set(nextX);
                yValue?.set(nextY);
            }
        }
    }
});

function readScale(scale: number | (() => number) | undefined): number | undefined {
    return typeof scale === 'function' ? scale() : scale;
}

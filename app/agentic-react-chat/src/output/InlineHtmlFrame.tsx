import React, { useLayoutEffect, useRef, useState } from 'react';

import { t } from '../i18n.js';
import { Draggable } from '../layout/Draggable.js';

const minHeight = 120;

/** Shows an HTML document in a sandboxed iframe with a bottom bar for pointer or keyboard
 *  resizing. Until resized, its height comes from `.arc-inline-html-resizer`. */
export function InlineHtmlFrame(p: { html: string; title?: string }) {
    const box = useRef<HTMLDivElement>(null);
    const [height, setHeight] = useState<number>();
    const [initialHeight, setInitialHeight] = useState<number>();

    useLayoutEffect(() => setInitialHeight(box.current?.offsetHeight), []);

    return (
        <div ref={box} className="arc-inline-html-resizer" style={height ? { height } : undefined}>
            <iframe
                className="arc-inline-html-frame"
                sandbox="allow-scripts"
                title={p.title ?? t('Inline HTML preview')}
                srcDoc={p.html}
            />
            <Draggable className="arc-inline-html-handle" role="separator" tabIndex={0}
                aria-orientation="horizontal" aria-label={t('Resize HTML preview')}
                aria-valuemin={minHeight} aria-valuenow={height ?? initialHeight}
                yValue={{ get: getHeight, set: resize }}
                onKeyDown={event => {
                    if (event.key === 'ArrowUp' || event.key === 'ArrowDown') {
                        event.preventDefault();
                        resize(getHeight() + (event.key === 'ArrowUp' ? -16 : 16));
                    }
                }} />
        </div>
    );

    function getHeight() {
        return height ?? box.current?.offsetHeight ?? 0;
    }

    function resize(next: number) {
        setHeight(Math.round(Math.max(minHeight, next)));
    }
}

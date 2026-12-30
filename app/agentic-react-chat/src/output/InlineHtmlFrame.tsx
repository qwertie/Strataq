import { c, m } from '@loyc/hydral/react';
import React, { useLayoutEffect, useRef, useState } from 'react';

import { t } from '../translation.js';

const minHeight = 120;

/** Shows an HTML document in a sandboxed iframe with a bottom bar for pointer or keyboard
 *  resizing. Until resized, its height comes from `.arc-inline-html-resizer`. Heads that cannot
 *  render HTML say that the preview needs a browser. */
export function InlineHtmlFrame(p: { html: string; title?: string }) {
    const fallback = <c.Div className="arc-inline-html-fallback">{t('This HTML preview needs a browser')}</c.Div>;
    return <c.Html fallback={fallback}><InlineHtmlFrameHtml html={p.html} title={p.title} /></c.Html>;
}

function InlineHtmlFrameHtml(p: { html: string; title?: string }) {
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
            <m.Draggable className="arc-inline-html-handle" role="separator" keyStep={16}
                aria-orientation="horizontal" aria-label={t('Resize HTML preview')}
                aria-valuemin={minHeight} aria-valuenow={height ?? initialHeight}
                yValue={{ get: getHeight, set: resize }} />
        </div>
    );

    function getHeight() {
        return height ?? box.current?.offsetHeight ?? 0;
    }

    function resize(next: number) {
        setHeight(Math.round(Math.max(minHeight, next)));
    }
}

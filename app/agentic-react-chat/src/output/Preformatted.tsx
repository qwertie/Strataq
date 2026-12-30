import { c, m } from '@loyc/hydral/react';
import type {} from '@loyc/hydral-html';
import React, { type ReactNode } from 'react';

import { cx } from '../styles.js';

/** Text shown as HTML's `<pre>` shows it: in a monospace font, keeping its spaces and line breaks
 *  (class `arc-pre`). */
export function Preformatted(p: { className?: string; lang?: string; children: ReactNode }) {
    return (
        <c.Div className={cx('arc-pre', p.className)}
            htmlDiv={p.lang ? { ['data-lang' as string]: p.lang } : undefined}>
            <m.Span class="code">{p.children}</m.Span>
        </c.Div>
    );
}

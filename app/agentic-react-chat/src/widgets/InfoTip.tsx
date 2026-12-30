import { m, s } from '@loyc/hydral/react';
import React, { type ReactNode } from 'react';

import { cx } from '../styles.js';
import { t } from '../translation.js';

/** Props for `InfoTip`. */
export interface InfoTipProps {
    /** The help shown in the bubble, which may hold buttons. */
    children: ReactNode;
    /** `'error'` shows an error icon, e.g. to explain what went wrong (default: `'info'`). */
    variant?: 'info' | 'error';
    className?: string;
}

/** An ⓘ icon that shows help in a bubble while it (or the bubble) is hovered or focused, e.g.
 *  `<InfoTip>Shown in a bubble.</InfoTip>`: `m.InfoTip` from `@loyc/hydral/react`, with an error
 *  variant. */
export function InfoTip(p: InfoTipProps) {
    const isError = p.variant === 'error';
    return (
        <m.InfoTip className={cx('arc-infotip', isError && 'arc-infotip-error', p.className)}
            icon={isError ? <ErrorIcon /> : undefined} iconLabel={isError ? t('Error') : undefined}>
            {p.children}
        </m.InfoTip>
    );
}

/** The "Error" icon of Material Design. */
function ErrorIcon() {
    return (
        <m.Svg viewBox="0 0 24 24" width={16} height={16} aria-hidden fill="currentColor">
            <s.Path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2m1 15h-2v-2h2zm0-4h-2V7h2z" />
        </m.Svg>
    );
}

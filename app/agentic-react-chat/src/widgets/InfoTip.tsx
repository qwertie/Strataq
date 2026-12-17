import React, { useId, useRef, useState, type ReactNode } from 'react';

import { t } from '../i18n.js';
import { cx } from '../styles.js';
import { placePopover } from './place-popover.js';

/** Props for `InfoTip`. */
export interface InfoTipProps {
    /** The help shown in the bubble. */
    children: ReactNode;
    className?: string;
}

/** An ⓘ icon that shows help in a bubble while it is hovered or focused, e.g.
 *  `<InfoTip>Shown in a bubble.</InfoTip>`. */
export function InfoTip(p: InfoTipProps) {
    const bubbleId = useId();
    const iconRef = useRef<HTMLSpanElement>(null);
    const active = useRef({ hovered: false, focused: false });
    const [anchor, setAnchor] = useState<DOMRect>();
    return (
        <span className={cx('arc-infotip', p.className)}
            onMouseEnter={() => setActive('hovered', true)} onMouseLeave={() => setActive('hovered', false)}>
            <span ref={iconRef} className="arc-infotip-icon" role="img" tabIndex={0}
                aria-label={t('More information')} aria-describedby={anchor && bubbleId}
                onFocus={() => setActive('focused', true)} onBlur={() => setActive('focused', false)}
                onKeyDown={e => {
                    if (e.key === 'Escape') {
                        setAnchor(undefined);
                    }
                }}>
                {INFO_ICON}
            </span>
            {anchor && (
                <span id={bubbleId} role="tooltip" className="arc-infotip-bubble"
                    ref={bubble => placePopover(bubble, anchor)}>
                    {p.children}
                </span>
            )}
        </span>
    );

    function setActive(kind: keyof typeof active.current, isActive: boolean) {
        active.current[kind] = isActive;
        const isShown = active.current.hovered || active.current.focused;
        setAnchor(isShown ? iconRef.current?.getBoundingClientRect() : undefined);
    }
}

/** The "Info" icon of Material Design. */
const INFO_ICON = (
    <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true" fill="currentColor">
        <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2m1 15h-2v-6h2zm0-8h-2V7h2z" />
    </svg>
);

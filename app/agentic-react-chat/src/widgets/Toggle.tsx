import React from 'react';

import { cx } from '../styles.js';

/** Props for `Toggle`. */
export interface ToggleProps {
    checked: boolean;
    onChange(checked: boolean): void;
    disabled?: boolean;
    /** Lets a `<label htmlFor>` name the toggle. */
    id?: string;
    /** Names the toggle when no `<label>` does. */
    ariaLabel?: string;
    className?: string;
}

/** An on/off switch, used in place of a checkbox. */
export function Toggle(p: ToggleProps) {
    return (
        <button type="button" role="switch" id={p.id} aria-checked={p.checked} aria-label={p.ariaLabel}
            disabled={p.disabled} className={cx('arc-toggle', p.className)} onClick={() => p.onChange(!p.checked)}>
            <span className="arc-toggle-knob" />
        </button>
    );
}

import { e } from '@loyc/hydral/react';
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

/** An on/off switch, used in place of a checkbox: `e.Switch` from `@loyc/hydral/react`, with
 *  ARC's props. */
export function Toggle(p: ToggleProps) {
    return (
        <e.Switch value={{ get: () => p.checked, set: p.onChange }} disabled={p.disabled} id={p.id}
            label={p.ariaLabel} labelPlacement="none" className={cx('arc-toggle', p.className)} />
    );
}

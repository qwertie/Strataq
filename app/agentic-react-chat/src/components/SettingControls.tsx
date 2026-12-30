import type {} from '@loyc/hydral-html';
import { getNodeText } from '@loyc/hydral/impl';
import { c, e, m } from '@loyc/hydral/react';
import React, { useEffect, useId, useState, type ReactNode } from 'react';

import { cx } from '../styles.js';
import { InfoTip } from '../widgets/InfoTip.js';
import { Toggle } from '../widgets/Toggle.js';

/** Props that every setting row takes. */
export interface SettingRowBaseProps {
    label?: ReactNode;
    /** Shown under the label in smaller text. */
    description?: ReactNode;
    /** Help shown in an `InfoTip` after the label. */
    info?: ReactNode;
    /** Shown under the label in a warning color, e.g. to point out a mistake. */
    hint?: ReactNode;
}

/** Props for `SettingRow`. */
export interface SettingRowProps extends SettingRowBaseProps {
    /** The `id` of the control that the label names. */
    controlId?: string;
    /** The controls, aligned right. */
    children: ReactNode;
    className?: string;
}

/** A row of `SettingsView`: a label with its description on the left, controls on the right. The
 *  `Setting*` components below use it; use it directly for rows with several controls. */
export function SettingRow(p: SettingRowProps) {
    return (
        <c.Div className={cx('arc-setting', p.className)}>
            {(p.label || p.description || p.info || p.hint) && (
                <c.Div className="arc-setting-text">
                    <c.Div className="arc-setting-label">
                        {p.label && (
                            // A click on an HTML label works its control
                            <c.Html fallback={<m.Span>{p.label}</m.Span>}>
                                <label htmlFor={p.controlId}>{p.label}</label>
                            </c.Html>
                        )}
                        {p.info && <InfoTip>{p.info}</InfoTip>}
                    </c.Div>
                    {p.description && <m.Span className="arc-setting-description">{p.description}</m.Span>}
                    {p.hint && <m.Span className="arc-setting-hint">{p.hint}</m.Span>}
                </c.Div>
            )}
            <c.Div className="arc-setting-controls">{p.children}</c.Div>
        </c.Div>
    );
}

/** Props for `SettingToggle`. */
export interface SettingToggleProps extends SettingRowBaseProps {
    checked: boolean;
    onChange(checked: boolean): void;
}

/** A setting with an on/off `Toggle`. */
export function SettingToggle(p: SettingToggleProps) {
    const id = useId();
    return (
        <SettingRow {...p} controlId={id}>
            <Toggle id={id} checked={p.checked} onChange={p.onChange} ariaLabel={getNodeText(p.label)} />
        </SettingRow>
    );
}

/** Props for `SettingSelect`. */
export interface SettingSelectProps<T extends string> extends SettingRowBaseProps {
    value: T;
    options: readonly { value: T; label: ReactNode }[];
    onChange(value: T): void;
    className?: string;
}

/** A setting with a drop-down list. */
export function SettingSelect<T extends string>(p: SettingSelectProps<T>) {
    const id = useId();
    return (
        <SettingRow {...p} controlId={id}>
            <e.Select id={id} className="arc-select" label={p.label} labelPlacement="none"
                value={{ get: () => p.value, set: p.onChange }}
                list={p.options.map(option => option.value)}
                getLabel={value => p.options.find(option => option.value === value)?.label ?? value} />
        </SettingRow>
    );
}

/** Props for `SettingTextField`. */
export interface SettingTextFieldProps extends SettingRowBaseProps {
    value: string;
    /** The input's `type` (default: `text`); `password` hides what is typed, e.g. an API key
     *  (only on HTML heads, for now). */
    type?: 'text' | 'password' | 'url';
    placeholder?: string;
    /** Called with the text when the field loses focus or the user presses Enter. */
    onCommit(value: string): void;
}

/** A setting with a text field. */
export function SettingTextField(p: SettingTextFieldProps) {
    const id = useId();
    const [draft, setDraft] = useState(p.value);
    useEffect(() => setDraft(p.value), [p.value]);
    return (
        <SettingRow {...p} controlId={id}>
            <e.TextBox id={id} className="arc-setting-input" label={p.label} labelPlacement="none"
                value={{ get: () => draft, set: setDraft }} placeholder={p.placeholder}
                htmlInput={{ type: p.type ?? 'text' }}
                onBlur={() => p.onCommit(draft)}
                onKeyDown={event => {
                    if (event.key === 'Enter') {
                        p.onCommit(draft);
                    }
                }} />
        </SettingRow>
    );
}

import { observer } from '@legendapp/state/react';
import { useState, type ButtonHTMLAttributes, type CSSProperties, type ReactNode } from 'react';

import { type Holder } from './holders.ts';
import { t } from '../i18n.ts';
import { InfoTip } from './InfoTip.tsx';
import { useIssue } from './validation.ts';

/** Props shared by the field widgets: a label with optional help, and the value they edit. */
export interface FieldProps<T> {
    label?: ReactNode;
    /** Help shown in an InfoTip beside the label. */
    info?: ReactNode;
    /** Preferred help popup width for content such as tables; limited to the window. */
    infoWidth?: number;
    value: Holder<T>;
    disabled?: boolean;
    placeholder?: string;
    style?: CSSProperties;
}

/** A button. `variant` picks its colors: `primary` for the main action of a form, `danger` for actions that
 *  destroy something. */
export function Button(p: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: 'primary' | 'danger' | 'plain' }) {
    const { variant = 'plain', className, ...rest } = p;
    return <button type="button" {...rest} className={`button button-${variant} ${className ?? ''}`}/>;
}

/** A one-line text box. `after` (a button, say) goes on the box's right, level with it, above any validation
 *  message; `error` is a message about the text that replaces the validation message. */
export const TextField = observer(function TextField(p: FieldProps<string | undefined> & {
    monospace?: boolean;
    after?: ReactNode;
    error?: string;
}) {
    const input = <input type="text" className={p.monospace ? 'mono' : undefined} value={p.value.get() ?? ''}
        disabled={p.disabled} placeholder={p.placeholder} style={p.after ? { flex: 1 } : undefined}
        onChange={e => p.value.set(e.target.value === '' ? undefined : e.target.value)}/>;
    return (
        <Field {...p}>
            {p.after ? <div className="field-row">{input}{p.after}</div> : input}
        </Field>);
});

/** A multi-line text box. With `commitOnBlur`, the text is stored only when the box loses focus: use it when
 *  the holder reformats what it stores (one item per line, say), which would otherwise fight the typing. */
export const TextArea = observer(function TextArea(p: FieldProps<string | undefined> & {
    rows?: number;
    commitOnBlur?: boolean;
}) {
    const [draft, setDraft] = useState<string>();
    const store = (text: string) => p.value.set(text === '' ? undefined : text);
    return (
        <Field {...p}>
            <textarea className="mono" rows={p.rows ?? 4} value={draft ?? p.value.get() ?? ''} disabled={p.disabled}
                placeholder={p.placeholder}
                onChange={e => (p.commitOnBlur ? setDraft(e.target.value) : store(e.target.value))}
                onBlur={() => {
                    if (draft !== undefined)
                        store(draft);
                    setDraft(undefined);
                }}/>
        </Field>);
});

/** A box for a whole number. While the text is not a number, the held value keeps its last valid value and
 *  the box shows a message; an empty box holds `undefined` (meaning "use the default"). */
export const NumberField = observer(function NumberField(p: FieldProps<number | undefined> & {
    min?: number;
    max?: number;
    /** Unit shown after the box, e.g. "MiB". */
    unit?: string;
}) {
    const held = p.value.get();
    // Text being typed, kept while it differs from the held value so that e.g. "-" can be typed
    const [draft, setDraft] = useState<string>();
    const text = draft ?? (held == null ? '' : String(held));
    const parsed = text.trim() === '' ? undefined : Number(text.replaceAll(',', ''));
    const typingError = parsed !== undefined && !Number.isFinite(parsed) ? t('Not a number') :
        parsed !== undefined && p.min != null && parsed < p.min ? t('At least {n}', { n: p.min }) :
        parsed !== undefined && p.max != null && parsed > p.max ? t('At most {n}', { n: p.max }) : undefined;
    return (
        <Field {...p} error={typingError}>
            <span className="number-field">
                <input type="text" inputMode="numeric" value={text} disabled={p.disabled}
                    placeholder={p.placeholder}
                    onChange={e => {
                        setDraft(e.target.value);
                        const v = e.target.value.trim() === ''
                            ? undefined
                            : Number(e.target.value.replaceAll(',', ''));
                        if (v === undefined || Number.isFinite(v))
                            p.value.set(v);
                    }}
                    onBlur={() => setDraft(undefined)}/>
                {p.unit && <span className="unit">{p.unit}</span>}
            </span>
        </Field>);
});

/** A checkbox with its label on the right. */
export const Checkbox = observer(function Checkbox(p: FieldProps<boolean | undefined>) {
    const issue = useIssue(p.value);
    return (
        <label className="checkbox" style={p.style}>
            <input type="checkbox" checked={p.value.get() ?? false} disabled={p.disabled}
                onChange={e => p.value.set(e.target.checked)}/>
            {p.label}
            {p.info && <InfoTip width={p.infoWidth}>{p.info}</InfoTip>}
            {issue && <span className={`issue issue-${issue.severity}`}>{issue.message}</span>}
        </label>);
});

/** A drop-down list. `choices` pairs each value with its label; a held value that is not among them is shown
 *  as itself, so that values written by hand survive. */
export const Select = observer(function Select<T extends string>(p: FieldProps<T | undefined> & {
    choices: readonly (readonly [T, string])[];
    /** Label of an extra first choice meaning `undefined`, e.g. "(default)". */
    emptyLabel?: string;
}) {
    const held = p.value.get();
    const choices = held == null || p.choices.some(([v]) => v === held) ? p.choices : [...p.choices, [held, held]];
    return (
        <Field {...p}>
            <select value={held ?? ''} disabled={p.disabled}
                onChange={e => p.value.set(e.target.value === '' ? undefined : e.target.value as T)}>
                {p.emptyLabel != null && <option value="">{p.emptyLabel}</option>}
                {choices.map(([v, label]) => <option key={v} value={v}>{label}</option>)}
            </select>
        </Field>);
});

/** Lays out a field: its label and InfoTip above the control, and its validation message below. A message
 *  from the enclosing `ValidatedContext` is shown unless the control reports its own `error`. */
function Field(p: FieldProps<unknown> & { children: ReactNode; error?: string }) {
    const validationIssue = useIssue(p.value);
    const issue = p.error ? { message: p.error, severity: 'error' } : validationIssue;
    return (
        <label className="field" style={p.style}>
            {p.label != null &&
                <span className="field-label">{p.label}
                    {p.info && <> <InfoTip width={p.infoWidth}>{p.info}</InfoTip></>}</span>}
            {p.children}
            {issue && <span className={`issue issue-${issue.severity}`}>{issue.message}</span>}
        </label>);
}

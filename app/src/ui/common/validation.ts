import { createContext, useContext } from 'react';

import { getFieldPath, type Holder } from './holders.ts';

/** A problem with one field of a form. Errors block saving; warnings are only shown. */
export interface Issue {
    message: string;
    severity: 'error' | 'warning';
}

/**
 *  Validation messages of a form, keyed by field path. The form computes them from the object being edited
 *  on every render and wraps its fields in `<ValidatedContext.Provider value={issues}>`; each field widget
 *  then shows the message whose key is its holder's field path (see `getFieldPath`).
 *
 *  Example:
 *
 *      const issues = new ValidationIssues();
 *      if (!config.name) issues.add('name', 'A name is required.');
 *      return <ValidatedContext.Provider value={issues}>
 *          <TextField label="Name" value={config$.name}/>
 *      </ValidatedContext.Provider>;
 */
export class ValidationIssues extends Map<string, Issue> {
    /** Records a message for `fieldPath`, keeping an existing error over a new warning. */
    add(fieldPath: string, message: string, severity: Issue['severity'] = 'error') {
        if (this.get(fieldPath)?.severity !== 'error')
            this.set(fieldPath, { message, severity });
        return this;
    }

    /** Finds the first message that is an error, e.g. to show it where the field may be out of sight. */
    findError() {
        return [...this.values()].find(issue => issue.severity === 'error')?.message;
    }
}

/** Supplies the validation messages of the enclosing form to its field widgets. */
export const ValidatedContext = createContext<ValidationIssues | undefined>(undefined);

/** Gets the validation message for the field that `value` edits, if any. */
export function useIssue(value: Holder<unknown>): Issue | undefined {
    const issues = useContext(ValidatedContext);
    const path = issues && getFieldPath(value);
    return path == null ? undefined : issues!.get(path);
}

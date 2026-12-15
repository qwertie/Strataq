import type { ToolExecutionContext } from '../types.js';

const ALLOW = 'Allow';
const ALLOW_ALWAYS = 'Allow for this session';
const DENY = 'Deny';

/** The user's answer to `askPermission`. */
export type PermissionAnswer = { allow: true; always: boolean } | { allow: false; reason: string };

/** Asks the user, in a question card marked as coming from the harness, whether to allow an
 *  action. A typed reply denies it with that reason. */
export async function askPermission(
    context: ToolExecutionContext,
    request: { question: string; detail?: string },
): Promise<PermissionAnswer> {
    const record = await context.askUser({
        ...request,
        source: 'harness',
        options: [ALLOW, ALLOW_ALWAYS, DENY],
        allowFreeText: true,
    });
    const choice = record.status === 'answered' ? record.selectedOptions?.[0] : undefined;
    if (choice === ALLOW || choice === ALLOW_ALWAYS) {
        return { allow: true, always: choice === ALLOW_ALWAYS };
    }
    const reason = record.answer?.trim() || (record.status === 'answered' ? 'The user denied it.' : 'No answer.');
    return { allow: false, reason };
}

/** Tool arguments from a harness as a record (`{}` if they aren't an object). */
export function toRecord(value: unknown): Record<string, unknown> {
    return typeof value === 'object' && value !== null ? { ...value } : {};
}

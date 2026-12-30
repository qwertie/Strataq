import { parseFolder } from '../folder-ref.js';
import type { AgentEvent, HarnessBilling, ToolExecutionContext } from '../types.js';

const ALLOW = 'Allow';
const ALLOW_ALWAYS = 'Allow for this session';
const DENY = 'Deny';

/** Answers a request to compact a conversation that the harness has no session of. */
export const NOTHING_TO_COMPACT: AgentEvent = { kind: 'notice', text: 'There is nothing to compact yet.' };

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
        // The tool call shows that it ran; a session-wide approval stays visible as a record
        hideIfChosen: [ALLOW],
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

/** Throws unless `billing` is a subscription, for a harness's `requireSubscription` option. */
export function assertSubscription(billing: HarnessBilling, harnessName: string, signInCommand: string): void {
    if (billing.kind !== 'subscription') {
        const problem = billing.kind === 'signedOut'
            ? `${harnessName} isn't signed in.`
            : `${harnessName} would be billed through ${billing.label ?? 'something other than a subscription'}.`;
        throw new Error(`${problem} Sign in with a subscription (\`${signInCommand}\`) to use it here.`);
    }
}

/** Copies `env` without the variables `names` (ignoring case, as Windows does). */
export function getEnvWithout(env: NodeJS.ProcessEnv, names: readonly string[]): NodeJS.ProcessEnv {
    const omitted = new Set(names.map(name => name.toUpperCase()));
    return Object.fromEntries(Object.entries(env).filter(([name]) => !omitted.has(name.toUpperCase())));
}

/** Formats a plan name such as `claude_max_subscription` or `plus` as "Max" or "Plus". */
export function formatPlanName(plan: string, ignoredWords: readonly string[] = []): string {
    return plan.split(/[\s_-]+/)
        .filter(word => word && !ignoredWords.includes(word.toLowerCase()))
        .map(word => word[0].toUpperCase() + word.slice(1))
        .join(' ');
}

/** Gets `folder` if it is on this machine, where the harness's own tools can use it. */
export function getLocalFolder(folder: string | undefined): string | undefined {
    const { path, machine } = parseFolder(folder ?? '');
    return machine ? undefined : path || undefined;
}

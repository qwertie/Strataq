import { stat } from 'node:fs/promises';
import path from 'node:path';
import { isDeepStrictEqual } from 'node:util';

import {
    getModelConfigWithSettingsAsArgs, isRemotelyEditable, REMOTE_PATHS, REMOTELY_EDITABLE, type ModelConfig,
    type ModelConfigEntry,
} from '../base/model-configs.ts';
import { getWorkingFolder } from '../engine/launch.ts';
import { HttpError } from './http.ts';

/** A field of a model configuration that an edit changes, by path (`vision.mmproj`), and its new value. */
interface Change {
    field: string;
    value: unknown;
}

/**
 *  Refuses (an HttpError 403) a save from another computer of `edited` over `saved` (the saved model configuration, or
 *  for a new one, what a new one starts with) that changes a field such a computer may not change (REMOTELY_EDITABLE),
 *  or that sets a path of REMOTE_PATHS to one that is not on this computer's own drives: a file on another computer's
 *  share could be read, and the attempt alone can send the user's Windows credentials there. Paths start from the
 *  working folder of `saved`, which such an edit cannot change.
 */
export async function checkRemoteEdit(saved: ModelConfigEntry, edited: ModelConfig) {
    const changes = findChanges(saved.config, getModelConfigWithSettingsAsArgs(edited));
    const locked = changes.filter(c => !isRemotelyEditable(c.field)).map(c => `"${c.field}"`);
    if (locked.length)
        throw new HttpError(403, `${locked.join(', ')} can be changed only on the computer that runs Strataq: these `
            + 'fields can name programs that it would run.');
    for (const { field, value } of changes) {
        const kind = REMOTE_PATHS[field];
        if (kind && value !== undefined)
            await checkLocalPath(field, value, kind, getWorkingFolder(saved));
    }
}

/** Finds the fields that differ between `before` and `after`. A section that holds some REMOTELY_EDITABLE fields
 *  (`vision`) is compared field by field. */
function findChanges(before: Record<string, unknown> | undefined, after: Record<string, unknown> | undefined,
    prefix = ''): Change[] {
    const keys = new Set([...Object.keys(before ?? {}), ...Object.keys(after ?? {})]);
    return [...keys].flatMap(key => {
        const field = prefix + key, old = before?.[key], value = after?.[key];
        if (isDeepStrictEqual(old, value))
            return [];
        if (REMOTELY_EDITABLE.some(f => f.startsWith(`${field}.`)) && isSection(old) && isSection(value))
            return findChanges(old, value, `${field}.`);
        return [{ field, value }];
    });
}

/** Refuses a `value` of `field` that is not an existing `kind` on this computer's own drives. The network path is
 *  refused before the file is looked for, since looking for it would contact that computer. */
async function checkLocalPath(field: string, value: unknown, kind: string, workingFolder: string) {
    if (typeof value !== 'string')
        throw new HttpError(403, `"${field}" must be a path.`);
    // Links and mapped drives can still lead to a share; only paths that name one directly are rejected here.
    const file = path.resolve(workingFolder, value);
    if (isNetworkPath(value) || isNetworkPath(file))
        throw new HttpError(403, `"${field}" must be on this computer's own drives, not a network path: ${value}`);
    const info = await stat(file).catch(() => undefined);
    if (!info || (kind === 'file' && !info.isFile()) || (kind === 'folder' && !info.isDirectory()))
        throw new HttpError(403, `"${field}" must be a ${kind} on this computer, and ${value} is not one.`);
}

/** Tells whether `file` directly names a share or an NT namespace path. Extended local drive paths such as
 *  `\\?\C:\models` are allowed. */
export function isNetworkPath(file: string): boolean {
    return /^[\\/]\?\?[\\/]/.test(file)
        || /^[\\/]{2}/.test(file) && !/^[\\/]{2}[?.][\\/][a-z]:/i.test(file);
}

function isSection(value: unknown): value is Record<string, unknown> | undefined {
    return value === undefined || (typeof value === 'object' && value !== null && !Array.isArray(value));
}

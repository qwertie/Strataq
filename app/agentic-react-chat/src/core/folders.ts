import { makeFolderName, parseFolder } from '../folder-ref.js';
import type { ChatTurn, OpenFolder, ThreadMeta } from '../types.js';

/** Lists the folders that the tools of a conversation may use: its working folder, then those that
 *  its agent opened. */
export function getFolders(
    meta: Pick<ThreadMeta, 'openFolders'> | undefined, workingFolder: string | undefined,
): readonly OpenFolder[] {
    const opened = meta?.openFolders ?? [];
    const folder = workingFolder ?? '';
    return [{ folder, name: folder ? makeFolderName(folder, opened.map(item => item.name)) : 'workspace' }, ...opened];
}

/** Tells the agent which folder it works in, in its system prompt, or that it changed. */
export function describeWorkingFolder({ folder, name }: OpenFolder, isChanged = false): string {
    const { path, machine } = parseFolder(folder);
    const place = path ? ` ${isChanged ? 'changed to' : 'is'} ${path}${machine ? ` on the machine ${machine}` : ''};`
        : isChanged ? ' changed to the default one;' : '';
    return `Your working folder${place || ' is the default one;'} call it '${name}' when calling tools, e.g. `
        + `read('${name}', 'file name').`;
}

/** Makes the note for a prompt after `turns` if the user chose another working folder since the
 *  last one. */
export function makeFolderNote(turns: readonly ChatTurn[], current: OpenFolder): string | undefined {
    const previous = turns.findLast(turn => turn.role === 'user' && !turn.sender);
    return previous && (previous.workingFolder ?? '') !== current.folder
        ? describeWorkingFolder(current, true)
        : undefined;
}

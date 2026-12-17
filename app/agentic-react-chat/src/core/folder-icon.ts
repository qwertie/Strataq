import type { WorkspaceAdapter } from '../types.js';

/** Where projects usually keep their favicons, most likely first. */
export const FOLDER_ICON_CANDIDATES: readonly string[] = [
    ...['', 'public/', 'static/', 'app/', 'src/app/']
        .flatMap(dir => ['favicon.svg', 'favicon.ico', 'favicon.png'].map(name => dir + name)),
    'app/icon.svg',
    'app/icon.png',
];

/** Finds a working folder's favicon and returns its data URL, or `undefined` if none is found. */
export async function findFolderIconUrl(workspace: WorkspaceAdapter, folder: string): Promise<string | undefined> {
    const files = await workspace.readFiles(FOLDER_ICON_CANDIDATES, folder);
    for (const path of FOLDER_ICON_CANDIDATES) {
        const file = files[path];
        if (file && !file.error && file.content) {
            return makeDataUrl(path, file.content, file.encoding);
        }
    }
    return undefined;
}

function makeDataUrl(path: string, content: string, encoding: 'utf8' | 'base64' | undefined): string {
    const ext = path.slice(path.lastIndexOf('.') + 1);
    const mime = ext === 'svg' ? 'image/svg+xml' : ext === 'ico' ? 'image/x-icon' : `image/${ext}`;
    return encoding === 'base64'
        ? `data:${mime};base64,${content}`
        : `data:${mime};charset=utf-8,${encodeURIComponent(content)}`;
}

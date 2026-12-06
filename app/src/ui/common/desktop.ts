/** Tauri's bridge to the desktop app, which Tauri adds to every page its window shows, the server's page included.
 *  Only the part Strataq uses is declared. */
interface TauriBridge {
    invoke<T>(command: string, args?: Record<string, unknown>): Promise<T>;
}

/** Returns true if the page is shown in Strataq's desktop window, which can open the system's file dialogs. */
export function isDesktopApp(): boolean {
    return getBridge() !== undefined;
}

/** Asks the user for a file or folder with the system's own dialog, which works only in the desktop app. The dialog
 *  opens at `current`, a path that may be relative to `folder`, or at `folder` when `current` is empty.
 *  @returns the chosen path, or undefined if the user cancelled. */
export async function pickPath(kind: 'file' | 'folder', current: string | undefined, folder: string | undefined) {
    const start = !current ? folder : /^([a-z]:)?[\\/]/i.test(current) || !folder ? current : `${folder}/${current}`;
    // The dialog plugin's `open` command (tauri-plugin-dialog), which app/desktop/capabilities/ allows
    try {
        const picked = await getBridge()!.invoke<string | null>('plugin:dialog|open',
            { options: { directory: kind === 'folder', defaultPath: start || undefined } });
        return picked ?? undefined;
    } catch (e) {
        // A desktop program built before the dialog plugin refuses the command this way, since Tauri checks the
        // permissions before it looks for the plugin
        throw new Error(/not allowed by ACL/.test(String(e)) ? 'this desktop program is older than the page. Close '
            + 'it, run "npm run desktop" in Strataq\'s app folder, and start it again.' : String(e));
    }
}

/** Gets Tauri's bridge, or undefined in a browser. */
function getBridge() {
    return (globalThis as { __TAURI_INTERNALS__?: TauriBridge }).__TAURI_INTERNALS__;
}

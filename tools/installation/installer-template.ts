/**
 *  Makes the script of Strataq's Windows installer: Tauri's own (installer.nsi of Tauri's bundler), with one change.
 *  Tauri installs a per-user app in `%LOCALAPPDATA%\<product>`, and has no setting to change that. That is the folder
 *  where Strataq's server keeps its own data (downloaded engines, GPU libraries, logs), so Strataq installs in
 *  `%LOCALAPPDATA%\Programs\Strataq` instead, as other per-user programs do.
 *
 *  Tauri changes its script often, so no copy is kept here: gather-installer-files.ts fetches the script of the Tauri
 *  CLI that app/ installed, from the CLI's release tag on GitHub, checks that it is the script inside that CLI, and
 *  writes the changed script where tauri.release.json's `bundle.windows.nsis.template` points.
 */
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';

import { fetchText } from '../../app/src/downloads/transfer.ts';

/** The packages of Tauri's CLI that app/ installed: `cli` and the program for this computer (`cli-<platform>`). */
const TAURI_PACKAGES = path.resolve(import.meta.dirname, '../../app/node_modules/@tauri-apps');

/** The line of Tauri's script that chooses a per-user installation's folder, and Strataq's instead. */
const DEFAULT_FOLDER_LINE = 'StrCpy $INSTDIR "$LOCALAPPDATA\\${PRODUCTNAME}"';
const STRATAQ_FOLDER_LINE = 'StrCpy $INSTDIR "$LOCALAPPDATA\\Programs\\${PRODUCTNAME}"';

/** Writes Tauri's installer script, with Strataq's installation folder, to `file`. Throws if the script cannot be
 *  read, is not the one inside the installed CLI, or no longer has the line that this changes exactly once.
 *  Does nothing on other systems, whose installers do not use NSIS. */
export async function writeInstallerTemplate(file: string): Promise<void> {
    if (process.platform !== 'win32')
        return;
    const version = (JSON.parse(readFileSync(path.join(TAURI_PACKAGES, 'cli', 'package.json'), 'utf8')) as
        { version: string }).version;
    // The tag of each release of Tauri's npm package `@tauri-apps/cli`
    const tag = `@tauri-apps/cli-v${version}`;
    const template = (await fetchText(`https://raw.githubusercontent.com/tauri-apps/tauri/${encodeURIComponent(tag)}`
        + '/crates/tauri-bundler/src/bundle/windows/nsis/installer.nsi')).replace(/\r\n/g, '\n');
    // The CLI's program holds the script it uses (with Windows' line ends if it was built on Windows)
    const program = findCliProgram();
    const cli = readFileSync(program);
    if (!cli.includes(template) && !cli.includes(template.replace(/\r?\n/g, '\r\n')))
        throw new Error(`The installer script of Tauri's tag ${tag} is not the one in ${program}.`);
    writeFileSync(file, patchInstallFolder(template));
}

/** Changes the installation folder in Tauri's installer script `template` to Strataq's. Throws unless the script
 *  chooses it exactly once. */
export function patchInstallFolder(template: string): string {
    const parts = template.split(DEFAULT_FOLDER_LINE);
    if (parts.length !== 2)
        throw new Error(`Tauri's installer script has ${parts.length - 1} lines \`${DEFAULT_FOLDER_LINE}\` where `
            + 'gather-installer-files.ts expects one; change installer-template.ts to match the new script.');
    return parts.join(STRATAQ_FOLDER_LINE);
}

/** Finds the program of Tauri's CLI for this computer, a Node.js module `cli-<platform>/*.node`. */
function findCliProgram(): string {
    const programs = readdirSync(TAURI_PACKAGES).filter(p => p.startsWith('cli-')).flatMap(p => {
        const folder = path.join(TAURI_PACKAGES, p);
        return readdirSync(folder).filter(f => f.endsWith('.node')).map(f => path.join(folder, f));
    });
    if (programs.length !== 1)
        throw new Error(`${TAURI_PACKAGES} should have one program of Tauri's CLI, but has ${programs.length}.`);
    return programs[0];
}

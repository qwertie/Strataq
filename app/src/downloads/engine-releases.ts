/**
 *  Strataq's prebuilt engines: packages of the engine programs and the picture reader for one system and kind of
 *  graphics card, attached to the releases of Strataq's GitHub repository as
 *  `strataq-engines-<release>-<windows|linux>-<cuda|hip>.<zip|tar.gz>` (tools/installation/README.md says how they
 *  are made).
 *  Each holds a manifest (ENGINE_MANIFEST) beside the programs.
 */
import { execFile } from 'node:child_process';
import { readdir, readFile } from 'node:fs/promises';
import path from 'node:path';
import { promisify } from 'node:util';

import { type EngineManifest } from '../base/engines.ts';

/** An engine package of a release, as GitHub lists it. */
export interface EnginePackage {
    release: string;
    /** File name of the package. */
    name: string;
    url: string;
    size: number;
    /** SHA-256 of the package, which GitHub reports for each release file; absent for older files. */
    sha256?: string;
}

/** The list of releases of Strataq's GitHub repository, unless `STRATAQ_RELEASES_URL` names another (for tests and
 *  forks). */
const RELEASES_URL = 'https://api.github.com/repos/qwertie/Strataq/releases?per_page=20';

/** Finds the newest release's engine package for this system and the card kind `backend`. Returns undefined if no
 *  release has one. */
export async function findEnginePackage(backend: EngineManifest['backend']): Promise<EnginePackage | undefined> {
    const response = await fetch(process.env.STRATAQ_RELEASES_URL || RELEASES_URL,
        { headers: { Accept: 'application/vnd.github+json' } });
    if (!response.ok)
        throw new Error(`GitHub's list of Strataq's releases could not be read (${response.status}).`);
    const releases = await response.json() as {
        tag_name: string; draft: boolean; prerelease: boolean;
        assets: { name: string; browser_download_url: string; size: number; digest?: string }[];
    }[];
    const ending = `-${process.platform === 'win32' ? 'windows' : 'linux'}-${backend}`;
    for (const release of releases.filter(r => !r.draft && !r.prerelease)) {
        const asset = release.assets.find(a => /^strataq-engines-.*\.(zip|tar\.gz)$/.test(a.name)
            && a.name.replace(/\.(zip|tar\.gz)$/, '').endsWith(ending));
        if (asset)
            return { release: release.tag_name, name: asset.name, url: asset.browser_download_url, size: asset.size,
                sha256: asset.digest?.match(/^sha256:([0-9a-f]{64})$/)?.[1] };
    }
    return undefined;
}

/** Finds which kind of graphics card the computer has for Strataq's engines: an NVIDIA card wins over an AMD one,
 *  which may be the processor's own (as in Build-engine.cmd and Build-engine.sh). Returns undefined if neither. */
export async function findCardKind(): Promise<EngineManifest['backend'] | undefined> {
    const vendors = process.platform === 'win32'
        ? (await promisify(execFile)('powershell.exe', ['-NoProfile', '-Command',
            '(Get-CimInstance Win32_VideoController).Name'], { windowsHide: true })).stdout
        : (await Promise.all((await readdir('/sys/class/drm').catch(() => []))
            .map(card => readFile(`/sys/class/drm/${card}/device/vendor`, 'utf8').catch(() => '')))).join(' ');
    return /NVIDIA|0x10de/i.test(vendors) ? 'cuda' : /AMD|Radeon|0x1002/i.test(vendors) ? 'hip' : undefined;
}

/** Unpacks the engine package `archive` into `folder` with the system's tar (Windows' own reads zip files too). */
export async function unpackEnginePackage(archive: string, folder: string): Promise<void> {
    const tar = process.platform === 'win32' ? path.join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'tar.exe')
        : 'tar';
    await promisify(execFile)(tar, ['-xf', archive, '-C', folder], { windowsHide: true });
}

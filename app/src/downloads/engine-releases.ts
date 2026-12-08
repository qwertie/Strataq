/**
 *  Strataq's prebuilt engines: packages of the engine programs and the picture reader for one system and kind of
 *  graphics card, attached to the releases of Strataq's GitHub repository as
 *  `strataq-engines-<release>-<windows|linux>-<cuda|hip>.<zip|tar.gz>` (tools/installation/README.md says how they
 *  are made). Each holds a manifest (ENGINE_MANIFEST) beside the programs, and a copy of it is attached beside
 *  the package as `<package name>.json`, which tells what else the package needs (the GPU maker's libraries)
 *  before it is downloaded.
 */
import { execFile } from 'node:child_process';
import { readdir, readFile } from 'node:fs/promises';
import { promisify } from 'node:util';

import { type EngineManifest } from '../base/engines.ts';
import { makeHttpError, retryRequest } from './transfer.ts';

/** An engine package of a release, as GitHub lists it. */
export interface EnginePackage {
    release: string;
    /** File name of the package. */
    name: string;
    url: string;
    size: number;
    /** SHA-256 of the package, which GitHub reports for each release file; absent for older files. */
    sha256?: string;
    /** The package's manifest, from the copy attached beside it. */
    manifest: EngineManifest;
}

/** The list of releases of Strataq's GitHub repository, unless `STRATAQ_RELEASES_URL` names another (for tests and
 *  forks). */
const RELEASES_URL = 'https://api.github.com/repos/qwertie/Strataq/releases?per_page=20';

/** Finds the newest release's engine package for this system and the card kind `backend`. Returns undefined if no
 *  release has one. */
export async function findEnginePackage(backend: EngineManifest['backend']): Promise<EnginePackage | undefined> {
    const releases = await fetchJson(process.env.STRATAQ_RELEASES_URL || RELEASES_URL,
        'GitHub\'s list of Strataq\'s releases', { Accept: 'application/vnd.github+json' }) as {
        tag_name: string; draft: boolean; prerelease: boolean;
        assets: { name: string; browser_download_url: string; size: number; digest?: string }[];
    }[];
    const ending = `-${process.platform === 'win32' ? 'windows' : 'linux'}-${backend}`;
    for (const release of releases.filter(r => !r.draft && !r.prerelease)) {
        const asset = release.assets.find(a => /^strataq-engines-.*\.(zip|tar\.gz)$/.test(a.name)
            && a.name.replace(/\.(zip|tar\.gz)$/, '').endsWith(ending));
        if (!asset)
            continue;
        const manifestName = asset.name.replace(/.(zip|tar.gz)$/, '.json');
        const manifestUrl = release.assets.find(a => a.name === manifestName)?.browser_download_url;
        if (!manifestUrl)
            throw new Error(`Strataq's release ${release.tag_name} lacks ${manifestName}, which says what its engines `
                + 'need.');
        return { release: release.tag_name, name: asset.name, url: asset.browser_download_url, size: asset.size,
            sha256: asset.digest?.match(/^sha256:([0-9a-f]{64})$/)?.[1],
            manifest: await fetchJson(manifestUrl, `${manifestName} of Strataq's release ${release.tag_name}`) as
                EngineManifest };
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

/** Reads the JSON file at `url`, which `what` names in an error, trying again when the connection fails. */
async function fetchJson(url: string, what: string, headers?: Record<string, string>): Promise<unknown> {
    return retryRequest(async () => {
        const response = await fetch(url, { headers });
        if (!response.ok)
            throw makeHttpError(response.status, `${what} could not be read (${response.status}).`);
        return response.json();
    });
}

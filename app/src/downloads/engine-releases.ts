/**
 *  Strataq's prebuilt engines: packages of the engine programs and the picture reader for one system and kind of
 *  graphics card, attached to the releases of Strataq's GitHub repository as
 *  `strataq-engines-<release>-<windows|linux>-<cuda|hip>.<zip|tar.gz>` (tools/installation/README.md says how they
 *  are made). Each holds a manifest (ENGINE_MANIFEST) beside the programs, and a copy of it is attached beside
 *  the package as `<package name>.json`, which tells what else the package needs (the GPU maker's libraries)
 *  before it is downloaded, and whether it fits this app (APP_CONTRACT).
 */
import { execFile } from 'node:child_process';
import { readdir, readFile } from 'node:fs/promises';
import { promisify } from 'node:util';

import { isFittingPackage, type EngineManifest } from '../base/engines.ts';
import { fetchJson } from './transfer.ts';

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

/** Finds the newest release's engine package for this system and the card kind `backend` that fits this app (its
 *  manifest gives APP_CONTRACT), skipping drafts and prereleases. Returns 'unfit' if releases have packages for them
 *  but none fits, and undefined if no release has one. */
export async function findEnginePackage(backend: EngineManifest['backend'])
    : Promise<EnginePackage | 'unfit' | undefined> {
    const releases = await fetchJson(process.env.STRATAQ_RELEASES_URL || RELEASES_URL,
        { what: 'GitHub\'s list of Strataq\'s releases', headers: { Accept: 'application/vnd.github+json' } }) as {
        tag_name: string; draft: boolean; prerelease: boolean;
        assets: { name: string; browser_download_url: string; size: number; digest?: string }[];
    }[];
    const ending = `-${process.platform === 'win32' ? 'windows' : 'linux'}-${backend}`;
    let found: 'unfit' | undefined;
    for (const release of releases.filter(r => !r.draft && !r.prerelease)) {
        const asset = release.assets.find(a => /^strataq-engines-.*\.(zip|tar\.gz)$/.test(a.name)
            && a.name.replace(/\.(zip|tar\.gz)$/, '').endsWith(ending));
        if (!asset)
            continue;
        found = 'unfit';
        // A package without the copy of its manifest is older than APP_CONTRACT
        const manifestName = asset.name.replace(/.(zip|tar.gz)$/, '.json');
        const manifestUrl = release.assets.find(a => a.name === manifestName)?.browser_download_url;
        const manifest = manifestUrl ? await fetchJson(manifestUrl,
            { what: `${manifestName} of Strataq's release ${release.tag_name}` }) as EngineManifest : undefined;
        if (!isFittingPackage(manifest))
            continue;
        return { release: release.tag_name, name: asset.name, url: asset.browser_download_url, size: asset.size,
            sha256: asset.digest?.match(/^sha256:([0-9a-f]{64})$/)?.[1], manifest };
    }
    return found;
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

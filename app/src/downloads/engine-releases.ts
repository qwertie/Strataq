/**
 *  Strataq's prebuilt engines: packages of the engine programs and the picture reader for one system and kind of
 *  graphics card, attached to the releases of Strataq's GitHub repository as
 *  `strataq-engines-<release>-<windows|linux>-<cuda|hip>.<zip|tar.gz>` (ci/installer-packaging/README.md says how they
 *  are made). Each holds a manifest (ENGINE_MANIFEST) beside the programs, and a copy of it is attached beside
 *  the package as `<package name>.json`, which tells what else the package needs (the GPU maker's libraries)
 *  before it is downloaded, and whether it fits this app (APP_CONTRACT).
 */
import { execFile } from 'node:child_process';
import { readdir, readFile } from 'node:fs/promises';
import { promisify } from 'node:util';

import { isFittingPackage, type EngineManifest } from '../base/engines.ts';
import { fetchJson, TransferError } from './transfer.ts';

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
const RELEASES_URL = 'https://api.github.com/repos/qwertie/Strataq/releases';
/** Releases per page of the list (GitHub's largest). */
const PAGE_SIZE = 100;

interface Release {
    tag_name: string; draft: boolean; prerelease: boolean;
    assets: { name: string; browser_download_url: string; size: number; digest?: string }[];
}

/** Finds the newest release's engine package for this system and the card kind `backend` that fits this app (its
 *  manifest gives APP_CONTRACT), skipping drafts and prereleases. Returns 'unfit' if releases have packages for them
 *  but none fits, and undefined if no release has one. */
export async function findEnginePackage(backend: EngineManifest['backend'])
    : Promise<EnginePackage | 'unfit' | undefined> {
    const ending = `-${process.platform === 'win32' ? 'windows' : 'linux'}-${backend}`;
    let found: 'unfit' | undefined;
    for (let page = 1; ; ++page) {
        const releases = await getReleases(page);
        for (const release of releases.filter(r => !r.draft && !r.prerelease)) {
            const asset = release.assets.find(a => /^strataq-engines-.*\.(zip|tar\.gz)$/.test(a.name)
                && a.name.replace(/\.(zip|tar\.gz)$/, '').endsWith(ending));
            if (!asset)
                continue;
            found = 'unfit';
            const manifest = await getManifest(release, asset.name);
            if (!isFittingPackage(manifest))
                continue;
            return { release: release.tag_name, name: asset.name, url: asset.browser_download_url, size: asset.size,
                sha256: asset.digest?.match(/^sha256:([0-9a-f]{64})$/)?.[1], manifest };
        }
        if (releases.length < PAGE_SIZE)
            break;
    }
    return found;

    function getReleases(page: number): Promise<Release[]> {
        const url = new URL(process.env.STRATAQ_RELEASES_URL || RELEASES_URL);
        url.searchParams.set('per_page', String(PAGE_SIZE));
        url.searchParams.set('page', String(page));
        return fetchJson<Release[]>(String(url),
            { what: 'GitHub\'s list of Strataq\'s releases', headers: { Accept: 'application/vnd.github+json' } });
    }
    /** Gets the copy of the manifest of `release`'s package `packageName`, or undefined if it has none (a package
     *  older than APP_CONTRACT) or it cannot be read for good (a 404); a temporary failure throws. */
    async function getManifest(release: Release, packageName: string): Promise<EngineManifest | undefined> {
        const name = packageName.replace(/\.(zip|tar\.gz)$/, '.json');
        const url = release.assets.find(a => a.name === name)?.browser_download_url;
        if (!url)
            return undefined;
        return fetchJson<EngineManifest>(url, { what: `${name} of Strataq's release ${release.tag_name}` })
            .catch((e: Error) => {
                if (e instanceof TransferError)
                    return undefined;
                throw e;
            });
    }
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

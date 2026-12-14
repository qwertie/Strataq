/**
 *  Getting the computer ready to run Strataq's engines on its graphics card: finding what it lacks (the newest
 *  release's engine package for the card, or the GPU maker's libraries that a package needs) and queueing the
 *  downloads that get it. The page asks before them when it opens (`GET /api/engines/setup`), the Models tab offers
 *  them, and the Windows installer runs get-engines.ts.
 */
import path from 'node:path';

import { ENGINES, type EngineDownload, type GpuLibraries, type PathTooLong, type SetupProblemCause }
    from '../base/engines.ts';
import { findEngineBuild, readEngineManifest, type EngineFolders } from '../engine/builds.ts';
import { addLibDirs, findUtilProgram } from '../engine/launch.ts';
import { findCardKind, findEnginePackage, type EnginePackage } from './engine-releases.ts';
import { describeLibraries, findAmdChips, findLibraryFolder, findPathTooLong, getLibraryFolder, getLibrarySource,
    placeBesidePrograms, planLibraryDownload } from './gpu-libraries.ts';
import { getItemSize, type DownloadQueue, type NewDownload } from './queue.ts';

/** What the computer lacks to run an engine on its graphics card; nothing if it lacks nothing. */
export interface EngineSetupPlan {
    /** Why nothing can be offered although the computer lacks an engine: no NVIDIA or AMD card, no release has
     *  engines for it or none that fit this app, GitHub could not be asked, the app's data folder is too deep for
     *  AMD's libraries, or the chip of the AMD card cannot be found. */
    problem?: string;
    /** Set, with `problem`, when the app's data folder is too deep for AMD's libraries. */
    pathTooLong?: PathTooLong;
    /** Set, with `problem`, for the problems that the page explains in the reader's language. */
    cause?: SetupProblemCause;
    /** The engine package to download, if the computer has none that is used. */
    package?: EnginePackage;
    /** The folder of the engine package that is used, or that `package` is unpacked into. */
    packageFolder?: string;
    /** The GPU libraries that the package needs and the computer lacks, each with the chip of the AMD card it is for:
     *  null for NVIDIA's, which are the same for every card, and undefined if the chip is found only once the package
     *  and the libraries every card needs are on the computer (on Windows, by running the package's strataq-util). */
    libraries: { libs: GpuLibraries; chip: string | null | undefined }[];
}

/** Finds what the computer lacks to run an engine on its graphics card, reading the newest
 *  release's list on GitHub if it has no engine package. */
export async function planEngineSetup(folders: EngineFolders): Promise<EngineSetupPlan> {
    const backend = await findCardKind();
    const builds = ENGINES.flatMap(engine => {
        if (engine.arch === 'onnx') // Optional checkout build, independent of the CUDA and HIP packages.
            return [];
        const build = findEngineBuild(engine.name, folders);
        return build && (!backend || (build.backend ?? 'cuda') === backend) ? [build] : [];
    });
    if (builds.some(build => !build.missingLibraries))
        return { libraries: [] };
    if (!backend)
        return { problem: 'No NVIDIA or AMD graphics card was found. Strataq\'s engines need one of them.',
            libraries: [] };
    // A downloaded package that lacks only its libraries is kept
    const build = builds[0];
    const manifest = build?.missingLibraries ? readEngineManifest(path.dirname(build.exe)) : undefined;
    const found = manifest ? undefined : await findEnginePackage(backend).catch((e: Error) => e);
    if (found instanceof Error)
        return { problem: `Strataq could not look for engines on GitHub. ${found.message}`, libraries: [] };
    if (found === 'unfit')
        return { problem: 'No release of Strataq has engines that fit this version of Strataq yet.',
            cause: 'no-fitting-release', libraries: [] };
    if (!manifest && !found)
        return { problem: `No release of Strataq has engines for ${process.platform === 'win32' ? 'Windows'
            : 'Linux'} with ${backend === 'cuda' ? 'an NVIDIA' : 'an AMD'} card yet.`, libraries: [] };
    const packageFolder = found ? path.join(folders.downloads, found.name.replace(/\.(zip|tar\.gz)$/, ''))
        : path.dirname(build!.exe);
    const needed = (manifest ?? found!.manifest).gpuLibraries
        ?.filter(libs => !findLibraryFolder(libs, folders.gpuLibraries)) ?? [];
    const pathTooLong = needed.map(libs => findPathTooLong(libs, folders.gpuLibraries)).find(Boolean);
    if (pathTooLong)
        return { problem: `The path of Strataq's data folder is too long for AMD's libraries: their files would have `
            + `paths of up to ${pathTooLong.length} characters in ${pathTooLong.folder}, and Windows allows `
            + `${pathTooLong.limit}. Choose a shorter folder for Strataq's data (--app-data).`, pathTooLong,
            libraries: [] };
    const chips = needed.some(libs => libs.chips)
        ? await findCardChips(needed, folders, found ? undefined : packageFolder) : [];
    if (chips instanceof Error)
        return { problem: chips.message, cause: 'unknown-chip', libraries: [] };
    const libraries = needed.map(libs => ({ libs,
        chip: libs.chips ? chips.find(c => libs.chips!.includes(c)) : null }));
    if (chips.length && libraries.some(l => l.chip === undefined))
        return { problem: `Strataq's engines for AMD cards are not built for your card's chip (${chips.join(', ')}).`,
            libraries: [] };
    return { package: found, libraries, packageFolder };
}

/** Gets the downloads of `plan` for readers, with their sizes. */
export function getSetupDownloads(plan: EngineSetupPlan, folders: EngineFolders): EngineDownload[] {
    return [
        ...plan.package ? [{ title: getPackageTitle(plan.package), source: 'GitHub', size: plan.package.size }] : [],
        ...plan.libraries.map(({ libs, chip }): EngineDownload => {
            const download = { title: describeLibraries(libs), source: getLibrarySource(libs),
                size: getSize(chip ?? null) };
            if (chip !== undefined)
                return download;
            // Before the card's chip is known, the files every card needs, and one chip's on top
            const chipSizes = libs.chips!.map(c => getSize(c) - download.size);
            return { ...download, chipSizes: { min: Math.min(...chipSizes), max: Math.max(...chipSizes) } };

            function getSize(c: string | null) {
                return getDownloadSize(planLibraryDownload(libs, folders.gpuLibraries, c));
            }
        }),
    ];
}

/** Queues the downloads of `plan`. Resolves to true once they are all done, and false as soon as one fails or is
 *  taken off the list. Libraries whose chip is not known yet are queued in two steps: the files every card needs,
 *  then, once the card's chip is found with them, the chip's files. */
export async function queueEngineSetup(plan: EngineSetupPlan, folders: EngineFolders, queue: DownloadQueue)
    : Promise<boolean> {
    const ids: string[] = [];
    if (plan.package) {
        const { name, url, size, sha256 } = plan.package;
        ids.push(queue.add({ title: getPackageTitle(plan.package), folder: folders.downloads,
            items: [{ file: path.join(folders.downloads, name), link: { url, size, sha256 },
                unpack: { folder: plan.packageFolder! } }] }));
    }
    for (const { libs, chip } of plan.libraries) {
        const download = planLibraryDownload(libs, folders.gpuLibraries, chip ?? null);
        if (download)
            ids.push(queue.add(download));
    }
    if (!(await Promise.all(ids.map(id => queue.whenFinished(id)))).every(done => done))
        return false;
    for (const { libs } of plan.libraries.filter(l => l.chip === undefined)) {
        const chips = await findChipsWithPackage(libs, folders, plan.packageFolder!);
        const chip = chips.find(c => libs.chips!.includes(c));
        if (!chip)
            throw new Error('Strataq\'s engines for AMD cards are not built for your card\'s chip '
                + `(${chips.join(', ')}).`);
        const download = planLibraryDownload(libs, folders.gpuLibraries, chip);
        if (download && !await queue.whenFinished(queue.add(download)))
            return false;
    }
    return true;
}

/** Gets the title of the download of an engine package. */
function getPackageTitle(found: EnginePackage): string {
    return `Strataq's engines ${found.release} for ${found.manifest.backend === 'cuda' ? 'NVIDIA' : 'AMD'} cards`;
}

/** Gets the number of bytes that `download` fetches; 0 for none. */
function getDownloadSize(download: NewDownload | undefined): number {
    return download?.items.reduce((sum, item) => sum + getItemSize(item), 0) ?? 0;
}

/** Finds the chips of the computer's AMD cards (findAmdChips) with the newest strataq-util that can run; else, if the
 *  engine package in `packageFolder` (one on the computer) has the files of AMD's libraries (of `needed`) that every
 *  card needs, with its own strataq-util (findChipsWithPackage). Returns that one's error if it fails, as downloading
 *  the libraries again would not help. Returns an empty list if no strataq-util can tell. */
async function findCardChips(needed: readonly GpuLibraries[], folders: EngineFolders, packageFolder?: string)
    : Promise<string[] | Error> {
    const chips = await findAmdChips(findUtilProgram(folders)).catch(() => []);
    const libs = needed.find(l => l.chips && !planLibraryDownload(l, folders.gpuLibraries, null));
    return chips.length || !libs || !packageFolder ? chips
        : findChipsWithPackage(libs, folders, packageFolder).catch((e: Error) => e);
}

/** Finds the chips of the computer's AMD cards (findAmdChips) with the strataq-util of the engine package in
 *  `packageFolder`, which runs with the files of AMD's `libs` that every card needs. Throws if it is missing, fails or
 *  lists no AMD card. On Linux, where the kernel names the chips (and strataq-util is not asked), throws. */
async function findChipsWithPackage(libs: GpuLibraries, folders: EngineFolders, packageFolder: string)
    : Promise<string[]> {
    if (process.platform !== 'win32')
        throw new Error('Linux lists no AMD card\'s chip in /sys/class/kfd, which AMD\'s amdgpu driver provides.');
    const libDir = path.join(getLibraryFolder(folders.gpuLibraries, libs), libs.libDir);
    placeBesidePrograms(libs, libDir, packageFolder);
    const exe = path.join(packageFolder, 'strataq-util' + (process.platform === 'win32' ? '.exe' : ''));
    const chips = await findAmdChips({ exe, env: addLibDirs(process.env, [libDir]) });
    if (!chips.length)
        throw new Error(`${exe} --list-devices found no AMD card that it can describe.`);
    return chips;
}

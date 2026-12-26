import { type ModelAddon } from './downloads.ts';
import { formatBytes } from './format.ts';
import { getFamily, type ModelConfig } from './model-configs.ts';
import { t } from './translation.ts';

/** One of Strataq's engine programs and the model it runs. */
export interface EngineProgram {
    /** File name without `.exe`, which is also its CMake target. */
    name: string;
    /** File names the program had before, without `.exe`, which older model configurations may still give in `exe`. */
    formerNames?: readonly string[];
    /** Engine programs that this one replaced, without `.exe`. A model configuration whose `exe` names one runs the
     *  newest build of this program instead, with this program's arguments (an old build of that program would not
     *  understand them). */
    replacedNames?: readonly string[];
    /** The model configuration `arch` value of its model. */
    arch: string;
    /** Other `arch` values it runs. */
    otherArchs?: readonly string[];
    /** Short name of its model, for readers. */
    model: string;
    /** Files of which a model pack for this engine has at least one; empty if the engine takes no pack. */
    packFiles: readonly string[];
}

/** The engine programs. A family's main engine comes before its others: `getEngine` picks the first of a family. */
export const ENGINES: readonly EngineProgram[] = [
    // strata-q36 was Qwen3.6's own engine
    { name: 'strata-qwen4', formerNames: ['strata-q38'], replacedNames: ['strata-q36'], arch: 'qwen4exp',
        otherArchs: ['qwen35moe'], model: 'Qwen3.8, Qwen4 and Qwen3.6',
        packFiles: ['native_experts.txt', 'index.txt'] },
    { name: 'strata-ds41', arch: 'deepseek41', model: 'DeepSeek V4.1', packFiles: ['ds4.txt'] },
    // Mistral 5 Nano, whose open weights are called NemoChonk
    { name: 'strata-nemochonk', arch: 'nemochonk', model: 'Mistral 5 Nano', packFiles: [] },
    { name: 'strata-glimmer', arch: 'muse-glimmer', model: 'Muse Glimmer', packFiles: [] },
];

/** A built engine program that the server found on its computer. */
export interface EngineBuild {
    /** Full path of the program. */
    exe: string;
    /** When the program was built, in milliseconds since 1970. */
    builtAt: number;
    /** `hip` if it was built for AMD cards. */
    backend?: 'hip';
    /** Folders of the libraries it needs that are not beside it: the ROCm folder of a HIP build, or the folder of
     *  the GPU maker's libraries that an engine package needs (downloaded, or an installed SDK's). */
    libDirs: string[];
    /** The GPU maker's libraries that an engine package needs and this computer lacks, for readers ("NVIDIA's CUDA
     *  13.0.2 libraries"); absent if it has them. */
    missingLibraries?: string;
    /** True if it was built in a source checkout whose engine source changed after the build (by an update, say),
     *  so that it may lack the changes. */
    isOlderThanSource?: boolean;
}

/** What `strataq-engine.json` (ENGINE_MANIFEST) beside the programs of a prebuilt engine package says about them. A
 *  copy is attached to the release beside the package, so that Strataq knows what the package needs before
 *  downloading it. */
export interface EngineManifest {
    /** The release the package belongs to (`v0.4.0`). */
    release: string;
    /** The kind of graphics card the programs are built for. */
    backend: 'cuda' | 'hip';
    /** The version of the contract between the app and the engine programs that the programs speak (APP_CONTRACT);
     *  absent in packages made before it existed, which no app since takes. */
    appContract?: number;
    /** The GPU maker's libraries that the programs load, which the package leaves out. */
    gpuLibraries?: GpuLibraries[];
    /** The commit the programs were built from, which tells ci/release.ts whether a draft's engines are out of date;
     *  absent in packages made before it was recorded, or built from engine sources with uncommitted changes. */
    commit?: string;
}

/** The version of the contract between the app and the engine programs that this app speaks: the engines' settings
 *  and options, the protocol of their standard input and output, and the names of the programs (`strataq-util`). It
 *  goes up by one whenever an older or newer engine package would not work with the app, and the app takes only engine
 *  packages whose manifest gives this number (ci/installer-packaging/README.md). Builds of a checkout have no manifest,
 *  and are taken as they are. */
export const APP_CONTRACT = 5;

/** Tells whether the engine package of `manifest` speaks this app's contract (APP_CONTRACT). */
export function isFittingPackage(manifest: EngineManifest | undefined): manifest is EngineManifest {
    return manifest?.appContract === APP_CONTRACT;
}

/** A GPU maker's libraries that the programs of an engine package load, which Strataq downloads from the maker's
 *  site unless the computer has them already (app/src/downloads/gpu-libraries.ts). ci/installer-packaging/
 *  package-engines.ts finds what the programs need when it makes the package. */
export interface GpuLibraries {
    /** NVIDIA's CUDA libraries or AMD's ROCm. */
    vendor: 'cuda' | 'rocm';
    /** The version of the maker's SDK that the programs were built with (`13.0.2`, `7.13.0`). */
    version: string;
    /** Names of the library files the programs load (`cublas64_13.dll`), by which an installed SDK's library folder
     *  is recognized. */
    names: string[];
    /** The folder that holds `names` and goes on the library search path, relative to the folder the libraries are
     *  downloaded into (`bin`, or empty for that folder itself). */
    libDir: string;
    /** Files of `names`' folder that must be beside the programs instead, as Windows looks there before it looks on
     *  the library search path: the HIP runtime, an older copy of which AMD's display driver puts in System32. */
    beside?: string[];
    /** The AMD chips (`gfx1151`) the programs are built for, whose files `archives` hold. Absent for NVIDIA's
     *  libraries, which are the same for every card. */
    chips?: string[];
    archives: LibraryArchive[];
}

/** An archive on the GPU maker's site that holds some of a set of GPU libraries: one to download whole and unpack
 *  with the system's tar (NVIDIA's), or a zip archive (AMD's Python wheels) whose files are fetched one at a time. */
export type LibraryArchive = { url: string } & (WholeArchive | { files: ZipFileRange[] });

/** An archive to download whole and unpack with the system's tar (Windows' own reads zip archives too). */
export interface WholeArchive {
    size: number;
    sha256: string;
    /** Patterns (tar wildcards) of the archive's files to unpack. */
    members: string[];
    /** The number of folders removed from the start of their paths. */
    strip: number;
}

/** A file of a zip archive that is downloaded by itself: where its bytes are in the archive and where it goes. */
export interface ZipFileRange {
    /** Where it goes, relative to the folder the libraries are downloaded into. */
    path: string;
    /** Where its bytes start in the archive. */
    start: number;
    /** Number of its bytes in the archive. */
    length: number;
    /** How they are stored: 0 as they are, 8 compressed with deflate. */
    method: number;
    /** SHA-256 of the file (once unpacked), in lowercase hex. */
    sha256: string;
    /** The AMD chips whose cards need it; absent if every card needs it. */
    chips?: string[];
}

/** The server's answer to `GET /api/engines/setup`, which the page asks for when it opens: whether this computer can
 *  run an engine on its graphics card, and if not, what to download. */
export interface EngineSetupCheck {
    /** True if an engine for the card can start. */
    ready: boolean;
    /** True if the reader declined the downloads ("Not now") since the server started, so that the page does not
     *  ask again until the next start. */
    declined?: boolean;
    /** The downloads that would make it ready, each with the site it comes from. */
    downloads: EngineDownload[];
    /** Why no downloads can be offered although it is not ready (no NVIDIA or AMD card, no release has engines for
     *  it, GitHub could not be asked, or the app's data folder is too deep for AMD's libraries). */
    problem?: string;
    /** Set, with `problem`, when the problem is that the folder AMD's libraries would go in is too deep for them. */
    pathTooLong?: PathTooLong;
    /** Set, with `problem`, when the problem is one that the page explains in the reader's language: releases have
     *  engines for the card, but none that fit this app (APP_CONTRACT); or the chip of the AMD card, which picks
     *  AMD's libraries, could not be found (`problem` says why). */
    cause?: SetupProblemCause;
    /** True if the server runs from a source checkout, whose Build-engine script can build the engines instead. */
    canBuild: boolean;
}

/** EngineSetupCheck.cause. */
export type SetupProblemCause = 'no-fitting-release' | 'unknown-chip';

/** A folder of AMD's libraries in which some file's path would be too long for them (gpu-library-paths.ts'
 *  MAX_AMD_PATH). */
export interface PathTooLong {
    folder: string;
    /** The number of characters of the longest path in it. */
    length: number;
    /** The most characters a path may have. */
    limit: number;
}

/** One download of EngineSetupCheck. */
export interface EngineDownload {
    title: string;
    /** The site it comes from, for readers (`GitHub`, `NVIDIA`). */
    source: string;
    /** Its size in bytes: for AMD's libraries before the card's chip is known, of the files every card needs. */
    size: number;
    /** For AMD's libraries before the card's chip is known: the smallest and largest size of one chip's files, which
     *  come on top of `size` once the chip is found. */
    chipSizes?: { min: number; max: number };
}

/** Describes an EngineDownload for readers: "AMD's ROCm 10.2.0 libraries (58 MiB, plus 20 MiB–240 MiB for your
 *  card's chip, from AMD)". */
export function describeEngineDownload(d: EngineDownload): string {
    const values = { name: d.title, size: formatBytes(d.size), source: d.source };
    if (!d.chipSizes)
        return t('{name} ({size}, from {source})', values);
    const [min, max] = [formatBytes(d.chipSizes.min), formatBytes(d.chipSizes.max)];
    return t('{name} ({size}, plus {chipSize} for your card\'s chip, from {source})',
        { ...values, chipSize: min === max ? max : `${min}–${max}` });
}

/** The file of a prebuilt engine package that describes it. */
export const ENGINE_MANIFEST = 'strataq-engine.json';

/** The server's answer to `POST /api/engines/:name/build`: the command of the window that builds the engine, or the
 *  tools the build needs that the computer lacks, each with what to install, and the script that installs them
 *  (Install-build-tools.cmd on Windows). */
export type EngineBuildStart = { command: string } | { missing: string[]; installer?: string };

/** The server's answer to the model configuration editor's `POST /api/engines/check`. */
export interface EngineCheck {
    /** The configured model's file (the first one of a split model), `arch` and the types of its weights that its
     *  engine cannot run (findUnsupportedTypes), or why it cannot be read; absent if no model is named. */
    model?: { file: string; arch: string; unsupportedTypes?: string[] } | { error: string };
    /** The `arch` of the model in a Strata-era model configuration's pack folder; null if the folder does not look
     *  like a pack Strataq knows; absent if the model configuration names no pack. */
    packArch?: string | null;
    /** The first GGUF file a Strata-era model configuration's pack was made from (findPackGguf), which the editor
     *  makes the model configuration's `model`; absent if not found. */
    packGguf?: string;
    /** The newest build of each engine program, by name; absent for one that is not built. */
    builds: Partial<Record<string, EngineBuild>>;
    /** True if the server runs from a source checkout, whose Build-engine script can build a missing engine. */
    canBuild: boolean;
    /** The add-ons that Strataq can download for the model configuration's model, and whether it has each; absent if
     *  the model cannot be read or Strataq downloads nothing for its family. */
    addons?: ModelAddon[];
}

/** Gets the engine program that runs a model configuration's model: the one its executable name names if that one
 *  runs its `arch`, else the first that runs its `arch`, else the one its executable name names, else its family's
 *  main engine. */
export function getEngine(config: ModelConfig): EngineProgram {
    const family = getFamily(config);
    const named = config.exe ? findEngineOfProgram(config.exe) : undefined;
    const runs = (e: EngineProgram) =>
        config.arch !== undefined && [e.arch, ...e.otherArchs ?? []].includes(config.arch);
    return (named && runs(named) ? named : undefined)
        ?? ENGINES.find(runs)
        ?? named
        ?? ENGINES.find(e => getFamily({ arch: e.arch }) === family)!;
}

/** Finds the engine program that the file `exe` (a path) is a build of, from its file name: the program's name or
 *  one of its former names, or the program that replaced the one it names. */
export function findEngineOfProgram(exe: string): EngineProgram | undefined {
    const name = getProgramName(exe);
    return ENGINES.find(e => e.name === name || e.formerNames?.includes(name) || e.replacedNames?.includes(name));
}

/** Tells whether the file `exe` (a path) is a build of an engine program that another one replaced. */
export function isReplacedProgram(exe: string): boolean {
    return findEngineOfProgram(exe)?.replacedNames?.includes(getProgramName(exe)) === true;
}

/** Gets the path `exe` with an engine program's former file name replaced by its current one (`strata-q38.exe`
 *  becomes `strata-qwen4.exe` in the same folder), or `exe` itself if its file name is not a former name. */
export function getRenamedProgram(exe: string): string {
    const name = getProgramName(exe), engine = findEngineOfProgram(exe);
    const at = exe.toLowerCase().lastIndexOf(name);
    return engine?.formerNames?.includes(name) ? exe.slice(0, at) + engine.name + exe.slice(at + name.length) : exe;
}

/** Gets the `arch` of the model in a pack folder from the names of the files in it, or undefined if the folder
 *  does not look like a pack of any engine. */
export function getPackArch(fileNames: readonly string[]): string | undefined {
    return ENGINES.find(e => e.packFiles.some(f => fileNames.includes(f)))?.arch;
}

/** Gets the file name of the program `exe` (a path) without `.exe`. */
function getProgramName(exe: string): string {
    // lower case: Windows file names ignore it, and the programs' names have none
    return exe.split(/[\\/]/).at(-1)!.replace(/\.exe$/i, '').toLowerCase();
}

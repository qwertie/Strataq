import { type ModelAddon } from './downloads.ts';
import { getFamily, type ModelConfig } from './model-configs.ts';

/** One of Strataq's engine programs and the model it runs. */
export interface EngineProgram {
    /** File name without `.exe`, which is also its CMake target. */
    name: string;
    /** File names the program had before, without `.exe`, which older model configurations may still give in `exe`. */
    formerNames?: readonly string[];
    /** The model configuration `arch` value of its model. */
    arch: string;
    /** Short name of its model, for readers. */
    model: string;
    /** Files of which a model pack for this engine has at least one; empty if the engine takes no pack. */
    packFiles: readonly string[];
}

/** The engine programs. A family's main engine comes before its others: `getEngine` picks the first of a family. */
export const ENGINES: readonly EngineProgram[] = [
    { name: 'strata-qwen4', formerNames: ['strata-q38'], arch: 'qwen4exp', model: 'Qwen3.8 and Qwen4',
        packFiles: ['native_experts.txt', 'index.txt'] },
    { name: 'strata-ds41', arch: 'deepseek41', model: 'DeepSeek V4.1', packFiles: ['ds4.txt'] },
    // Qwen3.6 takes a GGUF through --model, so a pack folder cannot identify it.
    { name: 'strata-q36', arch: 'qwen35moe', model: 'Qwen3.6', packFiles: [] },
];

/** A built engine program that the server found on its computer. */
export interface EngineBuild {
    /** Full path of the program. */
    exe: string;
    /** When the program was built, in milliseconds since 1970. */
    builtAt: number;
    /** `hip` if it was built for AMD cards. */
    backend?: 'hip';
    /** Folders of the libraries it needs that are not beside it (the ROCm folder of a HIP build). */
    libDirs: string[];
    /** True if it was built in a source checkout whose engine source changed after the build (by an update, say),
     *  so that it may lack the changes. */
    isOlderThanSource?: boolean;
}

/** What `strataq-engine.json` (ENGINE_MANIFEST) beside the programs of a prebuilt engine package says about them. */
export interface EngineManifest {
    /** The release the package belongs to (`v0.4.0`). */
    release: string;
    /** The kind of graphics card the programs are built for. */
    backend: 'cuda' | 'hip';
}

/** The file of a prebuilt engine package that describes it. */
export const ENGINE_MANIFEST = 'strataq-engine.json';

/** The server's answer to `POST /api/engines/:name/build`: the command of the window that builds the engine, or the
 *  tools the build needs that the computer lacks, each with what to install, and the script that installs them
 *  (Install-build-tools.cmd on Windows). */
export type EngineBuildStart = { command: string } | { missing: string[]; installer?: string };

/** The server's answer to the model configuration editor's `POST /api/engines/check`. */
export interface EngineCheck {
    /** The configured model's file (the first one of a split model) and `arch`, or why it cannot be read; absent
     *  if no model is named. */
    model?: { file: string; arch: string } | { error: string };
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

/** Gets the engine program that runs a model configuration's model: from its `arch` or executable name, else its
 *  family's main engine. */
export function getEngine(config: ModelConfig): EngineProgram {
    const family = getFamily(config);
    return ENGINES.find(e => e.arch === config.arch)
        ?? (config.exe ? findEngineOfProgram(config.exe) : undefined)
        ?? (!config.arch && /q36|qwen3\.?6/i.test(config.exe ?? '') ? ENGINES.find(e => e.arch === 'qwen35moe')
            : undefined)
        ?? ENGINES.find(e => getFamily({ arch: e.arch }) === family)!;
}

/** Finds the engine program that the file `exe` (a path) is a build of, from its file name: the program's name or
 *  one of its former names. */
export function findEngineOfProgram(exe: string): EngineProgram | undefined {
    const name = getProgramName(exe);
    return ENGINES.find(e => e.name === name || e.formerNames?.includes(name));
}

/** Gets the path `exe` with an engine program's former file name replaced by its current one (`strata-q38.exe`
 *  becomes `strata-qwen4.exe` in the same folder), or `exe` itself if its file name is not a former name. */
export function getRenamedProgram(exe: string): string {
    const name = getProgramName(exe), engine = findEngineOfProgram(exe);
    const at = exe.lastIndexOf(name);
    return engine && engine.name !== name ? exe.slice(0, at) + engine.name + exe.slice(at + name.length) : exe;
}

/** Gets the `arch` of the model in a pack folder from the names of the files in it, or undefined if the folder
 *  does not look like a pack of any engine. */
export function getPackArch(fileNames: readonly string[]): string | undefined {
    return ENGINES.find(e => e.packFiles.some(f => fileNames.includes(f)))?.arch;
}

/** Gets the file name of the program `exe` (a path) without `.exe`. */
function getProgramName(exe: string): string {
    return exe.split(/[\\/]/).at(-1)!.replace(/\.exe$/i, '');
}

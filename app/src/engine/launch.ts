import { readdir, readFile, stat } from 'node:fs/promises';
import path from 'node:path';

import { getEngine, getPackArch, type EngineBuild, type EngineCheck } from '../base/engines.ts';
import { getArg, setArg, type PresetEntry } from '../base/presets.ts';
import { findModelFile, getModelArgs, preparePack, readModelArch } from '../packs/packs.ts';
import { findEngineBuild } from './builds.ts';
import { type EngineCommand } from './engine.ts';

/** Gets a preset that names its model's files the way the engine takes them: for a preset with a `model`, its pack
 *  (made first if needed; `log` gets a line for each step), the arguments that name its files (getModelArgs), its
 *  tokenizer folder and its `arch`. The result is for starting the engine, not for saving. */
export async function prepareModel(entry: PresetEntry, log: (line: string) => void = () => {})
    : Promise<PresetEntry> {
    const p = entry.preset;
    if (!p.model)
        return entry;
    const file = await findModelFile(path.resolve(getWorkingFolder(entry), p.model));
    const prepared = await preparePack(file, log);
    let args = p.args ?? [];
    for (const flag of ['--pack', '--model', '--native', '--ple-gguf'])
        args = setArg(args, flag, undefined);
    return { ...entry, preset: { ...p, arch: p.arch ?? prepared.arch,
        tokenizer: p.tokenizer ?? path.join(prepared.pack, 'tokenizer'),
        args: [...getModelArgs(file, prepared, args), ...args] } };
}

/** Gets the command that starts the engine of a preset (one that prepareModel returned, if it has a `model`): its
 *  `exe`, or the newest build of its model's engine.
 *  Relative paths in the preset start from its `cwd`, which starts from the preset file's folder; the engine's own
 *  arguments are relative to `cwd` too, since the engine runs there. */
export function getEngineCommand(entry: PresetEntry, logsFolder: string): EngineCommand {
    const p = entry.preset;
    const cwd = getWorkingFolder(entry);
    const program: Omit<EngineBuild, 'builtAt'> = p.exe ? { exe: path.resolve(cwd, p.exe), libDirs: [] }
        : getEngineBuild(entry);
    const env: NodeJS.ProcessEnv = { ...process.env, ...p.env };
    const libDirs = [...(p.lib_dirs ?? []).map(d => path.resolve(cwd, d)), ...program.libDirs];
    if (libDirs.length) {
        // On Windows the variable may be spelled "Path", and a copied environment is case-sensitive
        const name = process.platform === 'win32'
            ? Object.keys(env).find(k => k.toUpperCase() === 'PATH') ?? 'PATH' : 'LD_LIBRARY_PATH';
        env[name] = [...libDirs, env[name]].filter(Boolean).join(path.delimiter);
    }
    if (p.gpu != null) {
        const gpus = Array.isArray(p.gpu) ? p.gpu.join(',') : String(p.gpu);
        if ((p.backend ?? program.backend) === 'hip') {
            env.HIP_VISIBLE_DEVICES = gpus;
        } else {
            env.CUDA_DEVICE_ORDER = 'PCI_BUS_ID';
            env.CUDA_VISIBLE_DEVICES = gpus;
        }
    }
    return {
        exe: program.exe, args: p.args ?? [], cwd, env,
        logFile: p.log ? path.resolve(cwd, p.log) : path.join(logsFolder, `${entry.name}.log`),
    };
}

/** Gets the folder of a preset's tokenizer and chat template (for a preset that prepareModel returned, if it has a
 *  `model`): its `tokenizer`, or the pack's `tokenizer` folder. */
export function getTokenizerFolder(entry: PresetEntry): string {
    const pack = getPackFolder(entry);
    if (entry.preset.tokenizer)
        return path.resolve(getWorkingFolder(entry), entry.preset.tokenizer);
    if (!pack)
        throw new Error(`The preset "${entry.name}" names neither a tokenizer folder nor a model pack (--pack).`);
    return path.join(pack, 'tokenizer');
}

/** Finds the model a preset names (its `model`) and its `arch`, or why they cannot be found; undefined if the
 *  preset names no model. */
export async function findModel(entry: PresetEntry): Promise<EngineCheck['model']> {
    if (!entry.preset.model)
        return undefined;
    try {
        const file = await findModelFile(path.resolve(getWorkingFolder(entry), entry.preset.model));
        return { file, arch: await readModelArch(file) };
    } catch (e) {
        return { error: (e as Error).message };
    }
}

/** Finds the `arch` of the model in a preset's pack folder from the folder's files. Returns undefined if the preset
 *  names no pack, and null if the folder cannot be read or does not look like a pack of any engine. */
export async function findPackArch(entry: PresetEntry): Promise<string | null | undefined> {
    const pack = getPackFolder(entry);
    return pack === undefined ? undefined : getPackArch(await readdir(pack).catch(() => [])) ?? null;
}

/**
 *  Finds the first GGUF file a preset's pack was made from, so that a Strata-era preset can name its model instead
 *  of its pack. A DeepSeek pack's ds4.txt and tensors.txt name the folder and the first file. A Qwen3.8 pack's
 *  conversions.json names its files and their sizes, and a file of that name and size is looked for within three
 *  folders below the pack's grandparent (in a Strata data folder: the pack itself, and models/<quant>/). Returns
 *  undefined if the pack names no such file or it was not found.
 */
export async function findPackGguf(entry: PresetEntry): Promise<string | undefined> {
    const pack = getPackFolder(entry);
    if (!pack)
        return undefined;
    const read = (name: string) => readFile(path.join(pack, name), 'utf8').catch(() => '');
    const folder = /^model_dir (.+)$/m.exec(await read('ds4.txt'))?.[1].trim();
    const firstFile = /^file 0 (.+)$/m.exec(await read('tensors.txt'))?.[1].trim();
    if (folder && firstFile) {
        const file = path.resolve(getWorkingFolder(entry), folder, firstFile);
        return stat(file).then(info => info.isFile() ? file : undefined, () => undefined);
    }
    const conversions = await read('conversions.json')
        .then(text => JSON.parse(text) as { source_shards?: SourceFile[] }).catch(() => undefined);
    const first = conversions?.source_shards?.[0];
    return first ? findSourceFile(path.dirname(path.dirname(pack)), first, 3) : undefined;
}

/** Gets the folder a preset's engine runs in, which relative paths in the preset start from. */
export function getWorkingFolder(entry: PresetEntry): string {
    return path.resolve(path.dirname(entry.file), entry.preset.cwd ?? '.');
}

/** Gets the full path of a preset's model pack (`--pack`), if it names one. */
function getPackFolder(entry: PresetEntry): string | undefined {
    const pack = getArg(entry.preset.args, '--pack');
    return typeof pack === 'string' ? path.resolve(getWorkingFolder(entry), pack) : undefined;
}

/** Gets the newest build of the engine that runs a preset's model; throws if there is none. */
function getEngineBuild(entry: PresetEntry): EngineBuild {
    const engine = getEngine(entry.preset);
    const build = findEngineBuild(engine.name);
    if (!build)
        throw new Error(`The engine for ${engine.model} (${engine.name}) is not built yet. Edit the preset `
            + `"${entry.name}" on the Models tab and click "Build it".`);
    return build;
}

/** A file a pack was made from, as its conversions.json lists it. */
interface SourceFile {
    name: string;
    size: number;
}

/** Finds a file of `file`'s name and size in `folder` or up to `depth` levels of subfolders below it. */
async function findSourceFile(folder: string, file: SourceFile, depth: number): Promise<string | undefined> {
    const entries = await readdir(folder, { withFileTypes: true }).catch(() => []);
    for (const e of entries) {
        const full = path.join(folder, e.name);
        if (e.isFile() && e.name === file.name && (await stat(full)).size === file.size)
            return full;
    }
    for (const e of entries) {
        if (!e.isDirectory() || depth === 0)
            continue;
        const found = await findSourceFile(path.join(folder, e.name), file, depth - 1);
        if (found)
            return found;
    }
    return undefined;
}

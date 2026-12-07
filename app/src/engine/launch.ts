import { readdir, readFile, stat } from 'node:fs/promises';
import path from 'node:path';

import { getEngine, getPackArch, type EngineBuild } from '../base/engines.ts';
import { getArg, getFamily, setArg, type Preset, type PresetEntry } from '../base/presets.ts';
import { findEngineBuild } from './builds.ts';
import { type EngineCommand } from './engine.ts';

/** Gets the command that starts the engine of a preset: its `exe`, or the newest build of its model's engine.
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
        exe: program.exe, args: getEngineArgs(p), cwd, env,
        logFile: p.log ? path.resolve(cwd, p.log) : path.join(logsFolder, `${entry.name}.log`),
    };
}

/** Gets the folder of a preset's tokenizer and chat template: its `tokenizer`, or the pack's `tokenizer`
 *  folder. */
export function getTokenizerFolder(entry: PresetEntry): string {
    const pack = getPackFolder(entry);
    if (entry.preset.tokenizer)
        return path.resolve(getWorkingFolder(entry), entry.preset.tokenizer);
    if (!pack)
        throw new Error(`The preset "${entry.name}" names neither a tokenizer folder nor a model pack (--pack).`);
    return path.join(pack, 'tokenizer');
}

/** Finds the `arch` of the model in a preset's pack folder from the folder's files. Returns undefined if the preset
 *  names no pack, and null if the folder cannot be read or does not look like a pack of any engine. */
export async function findPackArch(entry: PresetEntry): Promise<string | null | undefined> {
    const pack = getPackFolder(entry);
    return pack === undefined ? undefined : getPackArch(await readdir(pack).catch(() => [])) ?? null;
}

/**
 *  Finds the first GGUF file a preset's pack was made from, which Qwen3.8's engine takes as --native: the pack's
 *  conversions.json names its files and their sizes, and a file of that name and size is looked for within three
 *  folders below the pack's grandparent (in a Strata data folder: the pack itself, and models/<quant>/). Returns
 *  undefined if the pack names no such file or it was not found.
 */
export async function findPackGguf(entry: PresetEntry): Promise<string | undefined> {
    const pack = getPackFolder(entry);
    if (!pack)
        return undefined;
    const conversions = await readFile(path.join(pack, 'conversions.json'), 'utf8')
        .then(text => JSON.parse(text) as { source_shards?: SourceFile[] }, () => undefined);
    const first = conversions?.source_shards?.[0];
    return first ? findSourceFile(path.dirname(path.dirname(pack)), first, 3) : undefined;
}

/** Gets a preset's engine arguments as its engine takes them: its `args`, then the engine options its
 *  `layer_split` and `parallel` keys stand for, with its `mtp` and `drafting` keys applied. A preset keeps
 *  `--vision` as a switch, as the Qwen engines take it; DeepSeek's engine reads a value after it. */
function getEngineArgs(p: Preset): string[] {
    const args = getArgsWithoutDrafterIfOff(p, [...p.args ?? [], ...getLayerSplitArgs(p), ...getParallelArgs(p)]);
    if (getFamily(p) !== 'deepseek41')
        return args;
    return args.flatMap((arg, i) => arg === '--vision' && (!args[i + 1] || args[i + 1].startsWith('--'))
        ? [arg, 'on'] : [arg]);
}

/** Gets `--layer-split` for a preset whose `gpu` names several cards, unless its `args` already split the layers
 *  or give the later cards another job (`--peer-device`, which the engine refuses beside a layer split). Throws if
 *  `layer_split` is neither "auto" nor one rising first layer, from 2 up, for each card after the first. */
function getLayerSplitArgs(p: Preset): string[] {
    const gpuCount = p.gpu == null ? 0 : String(p.gpu).split(',').filter(g => g.trim()).length;
    if (gpuCount < 2 || getArg(p.args, '--layer-split') !== undefined || getArg(p.args, '--peer-device') !== undefined)
        return [];
    const value = p.layer_split;
    if (value == null || typeof value === 'string' && /^\s*(auto)?\s*$/i.test(value))
        return ['--layer-split', 'auto'];
    const firsts = (Array.isArray(value) ? value : String(value).split(',')).map(x => String(x).trim());
    if (firsts.length !== gpuCount - 1 || firsts.some(x => !/^\+?\d+$/.test(x) || !Number.isSafeInteger(Number(x)))
        || Number(firsts[0]) < 2
        || firsts.some((x, i) => i > 0 && Number(x) <= Number(firsts[i - 1]))) {
        const example = Array.from({ length: gpuCount - 1 }, (_, i) => Math.round(48 * (i + 1) / gpuCount)).join(',');
        throw new RangeError(`The preset's "layer_split" is ${JSON.stringify(value)}, but it must be the first layer `
            + `of each GPU after the first: ${gpuCount - 1} rising number(s) from 2 up for ${gpuCount} GPUs, not `
            + `a count of layers per card. For example, "${example}" shares 48 layers evenly; "auto" places them `
            + 'by each card\'s free memory.');
    }
    return ['--layer-split', firsts.map(Number).join(',')];
}

/** Gets `--batch` for a preset whose `parallel` lets several requests decode together, unless its `args` set the
 *  engine's batch themselves. A `parallel` that is not a whole number is ignored. */
function getParallelArgs(p: Preset): string[] {
    const n = p.parallel;
    return typeof n === 'number' && Number.isInteger(n) && n > 1 && getArg(p.args, '--batch') === undefined
        && getArg(p.args, '--slots') === undefined ? ['--batch', String(n)] : [];
}

/** Gets `args` without the model's drafter if the preset turns it off (`"mtp": false` or `"drafting": "off"`),
 *  whatever `args` say: no draft layer options, and the paged engines load no drafter and, unless a lookup in the
 *  conversation still drafts, check no drafted tokens. */
function getArgsWithoutDrafterIfOff(p: Preset, args: string[]): string[] {
    if (p.mtp !== false && p.drafting !== 'off')
        return args;
    let out = ['--mtp', '--spec-min-p', '--batch-mtp'].reduce((kept, flag) => setArg(kept, flag, undefined), args);
    if (getEngine(p).name === 'strata-q36')
        return out;
    out = setArg(out, '--drafter', 'off');
    if (p.drafting === 'off' || !['--suffix-draft', '--lookup-chain'].some(flag => Number(getArg(out, flag)) > 0))
        out = setArg(out, '--lookahead', '0');
    return getFamily(p) === 'deepseek41' ? setArg(out, '--dspark', 'none') : out;
}

/** Gets the folder a preset's engine runs in. */
function getWorkingFolder(entry: PresetEntry): string {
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

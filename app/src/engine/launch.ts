import { existsSync } from 'node:fs';
import { readdir, readFile, stat } from 'node:fs/promises';
import path from 'node:path';

import { getEngine, getPackArch, getRenamedProgram, isReplacedProgram, type EngineBuild, type EngineCheck }
    from '../base/engines.ts';
import { getArg, getFamily, setArg, type ModelConfig, type ModelConfigEntry } from '../base/model-configs.ts';
import { getUsableLibDir } from '../base/gpu-library-paths.ts';
import { findPictureReaderWeights } from '../packs/companions.ts';
import {
    findModelFile, getModelArgs, preparePack, readModelArch, readUnsupportedTypes, upgradeLegacyDrafter,
} from '../packs/packs.ts';
import { findEngineBuild, type EngineFolders } from './builds.ts';
import { type EngineCommand } from './engine.ts';
import { type PictureReaderCommand } from './picture-reader.ts';

/** Gets a model configuration that names its model's files the way the engine takes them: for a model configuration
 *  with a `model`, its pack (made first if needed; `log` gets a line for each step), the arguments that name its files
 *  (getModelArgs), its tokenizer folder and its `arch`. The result is for starting the engine, not for saving. */
export async function prepareModel(entry: ModelConfigEntry, log: (line: string) => void = () => {})
    : Promise<ModelConfigEntry> {
    const p = getMigratedConfig(entry.config);
    const cwd = getWorkingFolder(entry);
    let config = p;
    let modelFile: string | undefined;
    if (p.model) {
        modelFile = await findModelFile(path.resolve(cwd, p.model));
        const prepared = await preparePack(modelFile, log);
        let args = p.args ?? [];
        for (const flag of ['--pack', '--model', '--native', '--ple-gguf'])
            args = setArg(args, flag, undefined);
        const withArch = { ...p, arch: p.arch ?? prepared.arch };
        config = { ...withArch, tokenizer: p.tokenizer ?? path.join(prepared.pack, 'tokenizer'),
            args: [...getModelArgs(modelFile, prepared, args, getEngine(withArch).name), ...args] };
    } else {
        const argModel = getArg(p.args, '--model') ?? getArg(p.args, '--native');
        if (typeof argModel === 'string')
            modelFile = path.resolve(cwd, argModel);
    }
    const mtpArg = getArg(config.args, '--mtp');
    if (!isDrafterOff(config) && typeof mtpArg === 'string') {
        const resolved = path.resolve(cwd, mtpArg);
        const upgraded = await upgradeLegacyDrafter(resolved, modelFile, log);
        if (upgraded !== resolved)
            config = { ...config, args: setArg(config.args ?? [], '--mtp', upgraded) };
    }
    return { ...entry, config };
}

/** strata-q36's options that strata-qwen4, which replaced it, does not take (`--mtp` there was a draft count). */
const RETIRED_Q36_FLAGS = ['--cpu-threads', '--draft-vocab', '--emb', '--expert-slots', '--expert-vram', '--greedy',
    '--hybrid-rows', '--max-new', '--mtp', '--no-graph', '--no-token-graph', '--no-warmup', '--pool-workers'];

/** Gets model configuration `p` for the engine program that replaced the one its `exe` names (strata-q36): no `exe`,
 *  its model from its `--model` argument if it has no `model`, and without the options the new program does not take.
 *  Returns `p` itself for any other configuration. */
export function getMigratedConfig(p: ModelConfig): ModelConfig {
    if (!p.exe || !isReplacedProgram(p.exe))
        return p;
    const model = p.model ?? getArg(p.args, '--model');
    let args = p.args ?? [];
    for (const flag of RETIRED_Q36_FLAGS)
        args = setArg(args, flag, undefined);
    const { exe: _replaced, ...rest } = p;
    return { ...rest, ...typeof model === 'string' ? { model } : {}, args };
}

/** Gets the command that starts the engine of a model configuration (one that prepareModel returned, if it has a
 *  `model`): its `exe`, or the newest build of its model's engine among `engines` if it has none or it names a
 *  replaced engine program (strata-q36). Its log goes in `logsFolder` unless
 *  it names its own. Relative paths in the model configuration start from its `cwd`, which starts from the model
 *  configuration file's folder; the engine's own arguments are relative to `cwd` too, since the engine runs there. */
export function getEngineCommand(entry: ModelConfigEntry, logsFolder: string, engines: EngineFolders): EngineCommand {
    const p = entry.config;
    const cwd = getWorkingFolder(entry);
    const program: Omit<EngineBuild, 'builtAt'> = p.exe && !isReplacedProgram(p.exe)
        ? { exe: findProgram(path.resolve(cwd, p.exe)), libDirs: [] } : getEngineBuild(entry, engines);
    const env = addLibDirs({ ...process.env, ...p.env },
        [...(p.lib_dirs ?? []).map(d => path.resolve(cwd, d)), ...program.libDirs]);
    const backend = p.backend ?? program.backend;
    if (p.gpu != null) {
        const gpus = Array.isArray(p.gpu) ? p.gpu.join(',') : String(p.gpu);
        if (backend === 'hip') {
            env.HIP_VISIBLE_DEVICES = gpus;
        } else {
            env.CUDA_DEVICE_ORDER = 'PCI_BUS_ID';
            env.CUDA_VISIBLE_DEVICES = gpus;
        }
    }
    return {
        exe: program.exe, args: getEngineArgs(p), cwd, env, backend,
        logFile: p.log ? path.resolve(cwd, p.log) : path.join(logsFolder, `${entry.name}.log`),
    };
}

/** How a loaded model reads the pictures in requests, or why it cannot: Qwen and Mistral models through the picture
 *  reader that the first of `readers` that starts runs, DeepSeek V4.1 through its engine's own vision tower, which its
 *  `pack` describes. */
export type PictureSetup = { readers: PictureReaderCommand[] } | { pack: string } | { off: string };

/** Finds how the model in `entry` (from prepareModel) reads pictures; `engine` is the
 *  command that starts its engine. Pictures are on unless the model configuration says `--vision off`. A Qwen or
 *  Mistral model needs its picture reader's weights (an mmproj file beside the model, findPictureReaderWeights) and the
 *  picture reader program (findReaderPrograms, which looks among `engines` too), which a Strata-era model
 *  configuration's `vision` section may name instead. */
export async function findPictureSetup(entry: ModelConfigEntry, engine: EngineCommand, engines: EngineFolders)
    : Promise<PictureSetup> {
    const p = entry.config;
    if (getArg(p.args, '--vision') === 'off')
        return { off: 'The model configuration turns pictures off (--vision off).' };
    if (getFamily(p) === 'deepseek41') {
        const pack = getPackFolder(entry);
        return pack ? { pack } : { off: 'The model configuration names no model pack.' };
    }
    const old = (p.vision ?? {}) as StrataVisionSection;
    const resolve = (file: unknown) => (typeof file === 'string' ? path.resolve(getWorkingFolder(entry), file)
        : undefined);
    const model = resolve(getArg(p.args, '--model') ?? getArg(p.args, '--native') ?? old.model);
    const mmproj = resolve(old.mmproj) ?? (model && await findPictureReaderWeights(model));
    if (!model || !mmproj)
        return { off: "The picture reader's weights for this model (an mmproj file) are not beside the model." };
    const programs = old.exe ? [{ exe: resolve(old.exe)!, gpu: old.gpu === true, libDirs: [] },
        ...old.cpu_exe ? [{ exe: resolve(old.cpu_exe)!, gpu: false, libDirs: [] }] : []]
        : findReaderPrograms(engine.exe, engine.backend === 'hip', engines);
    if (!programs.length)
        return { off: 'The picture reader (strata-vision) was not found.' + (engines.checkout
            ? ' Run Build-engine.cmd strata-vision (Windows) or ./Build-engine.sh strata-vision (Linux) in '
                + `"${engines.checkout}".`
            : ' Choose a picture reader program in the model configuration\'s vision section, or install it beside '
                + 'the engine.') };
    return { readers: programs.map(r => ({
        exe: r.exe, gpu: r.gpu, env: addLibDirs(engine.env, r.libDirs),
        args: ['--mmproj', mmproj, '--model', model, ...r.gpu ? ['--gpu'] : [],
            '--max-tokens', String(old.max_tokens ?? (r.gpu ? GPU_READER_TOKENS : CPU_READER_TOKENS))],
    })) };
}

/** Gets the folder of a model configuration's tokenizer and chat template (for a model configuration that prepareModel
 *  returned, if it has a `model`): its `tokenizer`, or the pack's `tokenizer` folder. */
export function getTokenizerFolder(entry: ModelConfigEntry): string {
    const pack = getPackFolder(entry);
    if (entry.config.tokenizer)
        return path.resolve(getWorkingFolder(entry), entry.config.tokenizer);
    if (!pack)
        throw new Error(`The model configuration "${entry.name}" names neither a tokenizer folder nor a model pack `
            + '(--pack).');
    return path.join(pack, 'tokenizer');
}

/** Finds the file and architecture of `entry.config.model`, and the types of its weights that its engine cannot run,
 *  or why they cannot be found; undefined if it is absent. */
export async function findModel(entry: ModelConfigEntry): Promise<EngineCheck['model']> {
    if (!entry.config.model)
        return undefined;
    try {
        const file = await findModelFile(path.resolve(getWorkingFolder(entry), entry.config.model));
        const arch = await readModelArch(file);
        // (a model with missing shards is said to be so when it loads)
        const unsupportedTypes = await readUnsupportedTypes(file, arch).catch(() => []);
        return { file, arch, ...unsupportedTypes.length && { unsupportedTypes } };
    } catch (e) {
        return { error: (e as Error).message };
    }
}

/** Finds the `arch` of the model in a model configuration's pack folder from the folder's files. Returns undefined if
 *  the model configuration names no pack, and null if the folder cannot be read or does not look like a pack of any
 *  engine. */
export async function findPackArch(entry: ModelConfigEntry): Promise<string | null | undefined> {
    const pack = getPackFolder(entry);
    return pack === undefined ? undefined : getPackArch(await readdir(pack).catch(() => [])) ?? null;
}

/**
 *  Finds the first GGUF file a model configuration's pack was made from, so that a Strata-era model configuration can
 *  name its model instead of its pack. A DeepSeek pack's ds4.txt and tensors.txt name the folder and the first file. A
 *  Qwen3.8 pack's conversions.json names its files and their sizes, and a file of that name and size is looked for
 *  within three folders below the pack's grandparent (in a Strata data folder: the pack itself, and models/<quant>/).
 *  Returns undefined if the pack names no such file or it was not found.
 */
export async function findPackGguf(entry: ModelConfigEntry): Promise<string | undefined> {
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

/** Gets a model configuration's engine arguments as its engine takes them: its `args`, then the engine options its
 *  `layer_split` and `parallel` keys stand for, with its `mtp` and `drafting` keys applied. A model configuration
 *  keeps `--vision` as a switch, as the Qwen engines take it; DeepSeek's engine reads a value after it. */
function getEngineArgs(p: ModelConfig): string[] {
    const args = getArgsWithoutDrafterIfOff(p, [...p.args ?? [], ...getLayerSplitArgs(p), ...getParallelArgs(p)]);
    if (getFamily(p) !== 'deepseek41')
        return args;
    return args.flatMap((arg, i) => arg === '--vision' && (!args[i + 1] || args[i + 1].startsWith('--'))
        ? [arg, 'on'] : [arg]);
}

/** Gets `--layer-split` for a model configuration whose `gpu` names several cards, unless its `args` already split the
 *  layers or give the later cards another job (`--peer-device`, which the engine refuses beside a layer split). Throws
 *  if `layer_split` is neither "auto" nor one rising first layer, from 2 up, for each card after the first. */
function getLayerSplitArgs(p: ModelConfig): string[] {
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
        throw new RangeError(`The model configuration's "layer_split" is ${JSON.stringify(value)}, but it must be `
            + `the first layer of each GPU after the first: ${gpuCount - 1} rising number(s) from 2 up `
            + `for ${gpuCount} GPUs, not `
            + `a count of layers per card. For example, "${example}" shares 48 layers evenly; "auto" places them `
            + 'by each card\'s free memory.');
    }
    return ['--layer-split', firsts.map(Number).join(',')];
}

/** Gets `--batch` for a model configuration whose `parallel` lets several requests decode together, unless its `args`
 *  set the engine's batch themselves. A `parallel` that is not a whole number is ignored. */
function getParallelArgs(p: ModelConfig): string[] {
    const n = p.parallel;
    return typeof n === 'number' && Number.isInteger(n) && n > 1 && getArg(p.args, '--batch') === undefined
        && getArg(p.args, '--slots') === undefined ? ['--batch', String(n)] : [];
}

/** Gets `args` without the model's drafter if the model configuration turns it off (`"mtp": false` or `"drafting":
 *  "off"`), whatever `args` say: no draft layer options, and the paged engines load no drafter and, unless a lookup in
 *  the conversation still drafts, check no drafted tokens. */
function getArgsWithoutDrafterIfOff(p: ModelConfig, args: string[]): string[] {
    if (p.mtp !== false && p.drafting !== 'off')
        return args;
    let out = ['--mtp', '--spec-min-p', '--batch-mtp'].reduce((kept, flag) => setArg(kept, flag, undefined), args);
    out = setArg(out, '--drafter', 'off');
    if (p.drafting === 'off' || !['--suffix-draft', '--lookup-chain'].some(flag => Number(getArg(out, flag)) > 0))
        out = setArg(out, '--lookahead', '0');
    return getFamily(p) === 'deepseek41' ? setArg(out, '--dspark', 'none') : out;
}

/** Gets the folder the engine runs in, where relative paths in `entry.config` start. */
export function getWorkingFolder(entry: ModelConfigEntry): string {
    return path.resolve(path.dirname(entry.file), entry.config.cwd ?? '.');
}

/** Gets the full path of the pack named by `entry.config.args` (`--pack`), if present. */
function getPackFolder(entry: ModelConfigEntry): string | undefined {
    const pack = getArg(entry.config.args, '--pack');
    return typeof pack === 'string' ? path.resolve(getWorkingFolder(entry), pack) : undefined;
}

/** Most image tokens a picture becomes on a GPU picture reader, and on a CPU reader, which takes seconds for each
 *  picture (Strata's setup chose these). */
const GPU_READER_TOKENS = 1024, CPU_READER_TOKENS = 300;

/** The picture reader section of a Strata-era model configuration, which Strata's setup wrote; paths start from the
 *  model configuration's `cwd`. */
interface StrataVisionSection {
    /** The reader program. */
    exe?: string;
    /** The CPU reader, to fall back on when the reader `exe` (a GPU reader) does not start. */
    cpu_exe?: string;
    /** True if `exe` runs on the GPU. */
    gpu?: boolean;
    /** The reader's weights. */
    mmproj?: string;
    /** The text model's (first) GGUF file. */
    model?: string;
    /** Most image tokens a picture becomes. */
    max_tokens?: number;
}

/** Gets the picture reader programs for an engine, best first, with the folders of the libraries each one's build
 *  needs: for AMD cards the GPU reader strata-vision-hip, then the CPU reader strata-vision; otherwise strata-vision
 *  on the GPU (a build without GPU support reads on the CPU), then on the CPU. Each is looked for beside the engine
 *  program (as in an engine package), then among `engines`. */
function findReaderPrograms(engineExe: string, hip: boolean, engines: EngineFolders)
    : { exe: string; gpu: boolean; libDirs: string[] }[] {
    return [{ name: hip ? 'strata-vision-hip' : 'strata-vision', gpu: true }, { name: 'strata-vision', gpu: false }]
        .flatMap(({ name, gpu }) => {
            const beside = path.join(path.dirname(engineExe), name + (process.platform === 'win32' ? '.exe' : ''));
            const build = existsSync(beside) ? { exe: beside, libDirs: [] } : findEngineBuild(name, engines);
            return build ? [{ exe: build.exe, gpu, libDirs: build.libDirs }] : [];
        });
}

/** Gets an environment with `libDirs` first on the library search path: PATH on Windows, LD_LIBRARY_PATH on Linux.
 *  On Windows a folder too deep for AMD's libraries goes on it by its short name (getUsableLibDir). */
export function addLibDirs(env: NodeJS.ProcessEnv, libDirs: readonly string[]): NodeJS.ProcessEnv {
    if (!libDirs.length)
        return env;
    // On Windows the variable may be spelled "Path", and a copied environment is case-sensitive
    const name = process.platform === 'win32'
        ? Object.keys(env).find(k => k.toUpperCase() === 'PATH') ?? 'PATH' : 'LD_LIBRARY_PATH';
    return { ...env, [name]: [...libDirs.map(getUsableLibDir), env[name]].filter(Boolean).join(path.delimiter) };
}

/** Finds the newest strataq-util among the engine builds that can run (the GPU libraries it needs are on the
 *  computer), and the environment to run it in. It describes the GPUs (`--list-devices`) and reads them for the
 *  Activity page (`--hardware-monitor`). */
export function findUtilProgram(engines: EngineFolders): { exe: string; env: NodeJS.ProcessEnv } | undefined {
    const util = findEngineBuild('strataq-util', engines, true);
    return util ? { exe: util.exe, env: addLibDirs(process.env, util.libDirs) } : undefined;
}

/** Gets the newest build of the engine that runs a model configuration's model; throws if there is none. */
function getEngineBuild(entry: ModelConfigEntry, engines: EngineFolders): EngineBuild {
    const engine = getEngine(entry.config);
    const build = findEngineBuild(engine.name, engines);
    if (!build || build.missingLibraries)
        throw new Error(`The engine for ${engine.model} (${engine.name}) `
            + (build ? `needs ${build.missingLibraries}, which this computer lacks` : 'is not on this computer yet')
            + `. Edit the model configuration "${entry.name}" on the Models page, which offers to get them.`);
    return build;
}

/** Gets the program a model configuration's `exe` (a full path) names: the renamed engine program beside it if the
 *  file name is that program's former name and the renamed one exists (a model configuration written before the
 *  rename), else `exe` itself, so that a build left under its old name (an A/B run's) still runs. */
function findProgram(exe: string): string {
    const renamed = getRenamedProgram(exe);
    return renamed !== exe && existsSync(renamed) ? renamed : exe;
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

/** Tells whether `config` disables the drafter, matching the engine's precedence (`mtp: false`, `drafting: 'off'`,
 *  effective `--drafter off`, or effective `--lookahead 0`). */
function isDrafterOff(config: ModelConfig): boolean {
    if (config.mtp === false || config.drafting === 'off')
        return true;
    if (getEffectiveSetting(config, '--drafter', 'STRATA_DRAFTER') === 'off')
        return true;
    const lookahead = getEffectiveSetting(config, '--lookahead', 'STRATA_LOOKAHEAD');
    return lookahead !== undefined && /^[+-]?0+$/.test(lookahead.trim());
}

/** Gets the effective text value of an engine setting from `config`'s flags, then `config.env`, then `process.env`,
 *  matching engine precedence (CLI flags beat environment variables, and empty strings count as unset). */
function getEffectiveSetting(config: ModelConfig, flag: string, envName: string): string | undefined {
    const arg = getArg(config.args, flag);
    if (typeof arg === 'string')
        return arg || undefined;
    const raw = config.env && envName in config.env ? config.env[envName] : process.env[envName];
    return raw || undefined;
}

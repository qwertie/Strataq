/**
 *  Model packs: the folder each paged engine reads beside a model's GGUF files (its tensor index, its small float
 *  tensors, its tokenizer). Readers choose only the model; Strataq makes its pack the first time the model loads, in
 *  a `strataq-packs` folder beside the model's files, so that every copy of Strataq on the computer shares it, and
 *  makes it again when the model's files or the pack format change.
 */
import { copyFile, readdir, readFile, realpath, rm, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';

import { describeUnsupportedTypes, findUnsupportedTypes, hasTypeLimits } from '../base/engine-tensor-types.ts';
import { describePreparing } from '../base/load-steps.ts';
import { getArg } from '../base/model-configs.ts';
import { ProblemError } from '../base/problems.ts';
import { STRATAQ_FOLDER } from '../engine/builds.ts';
import { findCompanion, findDrafterFile, getDrafterFolders } from './companions.ts';
import { buildDeepSeekPack, findDeepSeekFiles } from './deepseek-pack.ts';
import { findDrafterTensors, makeDrafterGguf } from './drafter-gguf.ts';
import { buildDrafter, buildInFileDrafter, DRAFTER_ARCH, hasInFileDrafter } from './drafter-pack.ts';
import { getShardPaths, readFileRange, readGguf, readGgufModel, type GgufModel, type GgufValue } from './gguf.ts';
import { buildQwen38Pack, getTrunkLayerCount } from './qwen38-pack.ts';

/** A model whose pack is ready. */
export interface PreparedModel {
    /** The model's architecture (`general.architecture` of its GGUF), which is a model configuration's `arch`. */
    arch: string;
    /** Full path of the pack folder. */
    pack: string;
    /** Full path of the drafter folder in the pack (Qwen3.8 with its drafter file beside it, or a model whose GGUF
     *  holds its MTP block; drafter-pack.ts). */
    drafter?: string;
    /** Full path of the ranking of a Qwen model's experts by use that its engine starts from: the one the engine
     *  learned from this computer's use (LEARNED_PROFILE in the pack), else one in Strataq's `data` folder, whichever
     *  is for the model's layer and expert counts first; none for a model that has neither (Qwen4-35B-A3B before its
     *  first use). */
    expertProfile?: string;
}

/** Pack format version of each model architecture Strataq runs. Raising one makes every pack of that architecture
 *  made before be made again. */
const PACK_VERSIONS: Readonly<Record<string, number>> = { qwen4exp: 2, deepseek41: 1, qwen35moe: 2 };

/** The file in a pack that records what it was made from; written last, so a pack without it is unfinished. */
const SOURCE_FILE = 'strataq-source.json';

/** The file in a Qwen model's pack where its engine keeps the experts' use when it stops (`--expert-profile-save`),
 *  ranked for the next start. It is not part of the pack's outputs, and survives the pack being made again. */
const LEARNED_PROFILE = 'expert-profile.bin';

/** The folder beside a model's files that holds the packs Strataq makes for them. */
const PACKS_FOLDER = 'strataq-packs';

/** GGUF files that belong to a model without being one: picture readers, drafters and DeepSeek's Engram tables. */
const COMPANION_FILE = /^(mmproj|dspark|mtp)|engram/i;

/** Packs being made in this server, by folder. Separate server processes can still race when rebuilding a pack. */
const building = new Map<string, Promise<PreparedModel>>();

/** Finds the model a model configuration names: the GGUF file itself, or the one model in a folder (the first file
 *  of a split model). Throws a `RangeError` if there is none or the folder holds several. */
export async function findModelFile(fileOrFolder: string): Promise<string> {
    const info = await stat(fileOrFolder).catch(() => undefined);
    if (!info)
        throw new RangeError(`There is no file or folder called ${fileOrFolder}.`);
    if (info.isFile())
        return fileOrFolder;
    const candidates = (await readdir(fileOrFolder)).filter(isModelFileName);
    const firsts = (await Promise.all(candidates.map(async name =>
        await readModelArch(path.join(fileOrFolder, name)).catch(() => undefined) === DRAFTER_ARCH
            ? undefined : name))).filter(name => name !== undefined);
    if (firsts.length === 1)
        return path.join(fileOrFolder, firsts[0]);
    throw new RangeError(firsts.length
        ? `The folder holds several models (${firsts.join(', ')}); choose the file of one of them.`
        : 'The folder holds no model (.gguf) file.');
}

/** Finds the models in `folder` and in its folders down to `depth` levels below it, by their file names: the single
 *  or first GGUF file of each model whose files are all there. The packs Strataq makes are skipped. */
export async function findModelFiles(folder: string, depth: number): Promise<string[]> {
    const entries = await readdir(folder, { withFileTypes: true }).catch(() => []);
    const files = entries.filter(e => e.isFile() && isModelFileName(e.name)).map(e => path.join(folder, e.name));
    const complete = await Promise.all(files.map(async file =>
        (await Promise.all(getShardPaths(file).map(shard => stat(shard).then(() => true, () => false))))
            .every(Boolean)));
    const below = depth <= 0 ? [] : await Promise.all(entries.filter(e => e.isDirectory() && e.name !== PACKS_FOLDER)
        .map(e => findModelFiles(path.join(folder, e.name), depth - 1)));
    return [...files.filter((_, i) => complete[i]), ...below.flat()];
}

/** Tells whether `name` is that of a model's single or first GGUF file, rather than a companion's or a later
 *  shard's. */
function isModelFileName(name: string): boolean {
    return /\.gguf$/i.test(name) && !COMPANION_FILE.test(name)
        && (!/-\d{5}-of-\d{5}\.gguf$/i.test(name) || /-00001-of-\d{5}\.gguf$/i.test(name));
}

/** Reads the types of the weights of the model whose (first) file is `file`, of architecture `arch`, that its
 *  engine cannot run (findUnsupportedTypes) from the headers of its files; none for an engine without type limits
 *  (hasTypeLimits). */
export async function readUnsupportedTypes(file: string, arch: string): Promise<string[]> {
    return hasTypeLimits(arch) ? getUnsupportedTypes(await readGgufModel(file), arch) : [];
}

/** Gets the types of the weights of `model`, of architecture `arch`, that its engine cannot run
 *  (findUnsupportedTypes), its MTP blocks apart. */
export function getUnsupportedTypes(model: GgufModel, arch: string): string[] {
    return findUnsupportedTypes(arch, model.tensors.values(), getTrunkLayerCount(model.files[0].metadata));
}

/** Reads a model's architecture from its GGUF file's header. */
export async function readModelArch(file: string): Promise<string> {
    return getModelArch(file, (await readGguf(file)).metadata);
}

/** Reads a model's name (`general.name`) from its GGUF file's header; undefined if it has none. */
export async function readModelName(file: string): Promise<string | undefined> {
    const name = (await readGguf(file)).metadata['general.name'];
    return typeof name === 'string' ? name : undefined;
}

/** Gets a model's architecture from `metadata`, the header of its GGUF file `file`. */
function getModelArch(file: string, metadata: Record<string, GgufValue>): string {
    const arch = metadata['general.architecture'];
    if (typeof arch !== 'string')
        throw new RangeError(`${path.basename(file)} does not say which model it is (general.architecture).`);
    return arch;
}

/** Gets the folder of the pack Strataq makes for the model whose (first) file is `file`. */
export function getPackFolder(file: string): string {
    return path.join(path.dirname(file), PACKS_FOLDER, getModelBaseName(file));
}

/** Gets the engine arguments that name a prepared model's files for the engine program `engine`, which go before a
 *  model configuration's own arguments: its pack and its file, and for strata-qwen4, its expert ranking, where to
 *  save what it learns of its experts' use and its drafter, unless the model configuration's `args` choose others. */
export function getModelArgs(file: string, { pack, drafter, expertProfile }: PreparedModel, args: readonly string[],
    engine: string): string[] {
    if (engine !== 'strata-qwen4')
        return ['--pack', pack];
    return ['--pack', pack, '--model', file,
        ...expertProfile && getArg(args, '--expert-profile') === undefined ? ['--expert-profile', expertProfile] : [],
        ...getArg(args, '--expert-profile-save') === undefined
            ? ['--expert-profile-save', path.join(pack, LEARNED_PROFILE)] : [],
        ...getArg(args, '--expert-cache') === undefined ? ['--expert-cache', 'auto'] : [],
        ...drafter && getArg(args, '--mtp') === undefined ? ['--mtp', drafter] : []];
}

/** Gets a model's file name without the shard number and extension (`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`). */
export function getModelBaseName(file: string): string {
    return path.basename(file).replace(/(-\d{5}-of-\d{5})?\.gguf$/i, '');
}

/** Makes the pack of the model whose (first) file is `file`, unless one made from the same files in the current
 *  format exists. `log` gets a line for each step. Throws a `RangeError` for a model Strataq does not run. */
export async function preparePack(file: string, log: (line: string) => void): Promise<PreparedModel> {
    // Only the folder is resolved: Hugging Face's cache links each file to a blob named by its hash, which loses the
    // shard names
    const first = getShardPaths(file)[0];
    file = path.join(await realpath(path.dirname(first)), path.basename(first));
    const pack = getPackFolder(file);
    const key = process.platform === 'win32' ? pack.toLowerCase() : pack;
    let work = building.get(key);
    if (!work) {
        work = preparePackCore(file, pack, log).finally(() => building.delete(key));
        building.set(key, work);
    }
    return work;
}

/** Does preparePack's work for a model whose pack is not being made already. */
async function preparePackCore(file: string, pack: string, log: (line: string) => void): Promise<PreparedModel> {
    const { metadata } = await readGguf(file);
    const arch = getModelArch(file, metadata);
    const version = PACK_VERSIONS[arch];
    if (!version)
        throw new RangeError(`${path.basename(file)} is a "${arch}" model, which Strataq does not run.`);
    // Before the pack, which may be current already: the engine would refuse the model as it starts
    const unsupportedTypes = await readUnsupportedTypes(file, arch);
    if (unsupportedTypes.length)
        throw new ProblemError({ message: describeUnsupportedTypes(unsupportedTypes), unsupportedTypes });
    const deepSeekFiles = arch === 'deepseek41' ? await findDeepSeekFiles(file) : undefined;
    const drafter = await findDrafterSource(file, arch);
    const sources = deepSeekFiles
        ? [...deepSeekFiles.shards, deepSeekFiles.engram, deepSeekFiles.engramMeta, deepSeekFiles.dspark,
            deepSeekFiles.mmproj].filter(f => f !== undefined)
        : [...getShardPaths(file), ...drafter ? [...drafter.files,
            path.join(STRATAQ_FOLDER, 'data', 'draft_vocab.bin')] : []];
    const source = JSON.stringify({ version, arch, files: await Promise.all(sources.map(describeFile)) });
    const isQwen = arch === 'qwen4exp' || arch === 'qwen35moe';
    const expertProfile = isQwen ? await findExpertProfile(pack, metadata) : undefined;
    const prepared = { arch, pack, ...drafter && { drafter: path.join(pack, 'mtp') },
        ...expertProfile && { expertProfile } };
    if (await isPackCurrent(pack, source))
        return prepared;
    log(describePreparing());

    // The engine's record of the user's routings stays, even if making the pack fails
    const learned = isQwen ? path.join(pack, LEARNED_PROFILE) : undefined;
    await Promise.all((await readdir(pack).catch(() => [])).map(name => path.join(pack, name))
        .filter(entry => entry !== learned).map(entry => rm(entry, { recursive: true, force: true })));
    if (deepSeekFiles) {
        await buildDeepSeekPack(deepSeekFiles, pack, log);
        // The engine starts its RAM store with the experts this ranking puts first
        await copyFile(path.join(STRATAQ_FOLDER, 'data', 'dsv41', getDeepSeekProfile(file)),
            path.join(pack, 'expert-profile.bin'));
    }
    else {
        await buildQwen38Pack(file, pack, log);
        if (prepared.drafter)
            await drafter!.build(prepared.drafter, log);
    }
    const outputs = (await readdir(pack, { recursive: true, withFileTypes: true }))
        .filter(entry => entry.isFile()).map(entry => path.join(entry.parentPath, entry.name))
        .filter(output => output !== learned);
    await writeFile(path.join(pack, SOURCE_FILE), JSON.stringify({ source,
        outputs: await Promise.all(outputs.map(describeFile)) }));
    return prepared;
}

/** Finds the ranking of a Qwen model's experts by use that its engine starts from (PreparedModel.expertProfile):
 *  the one learned in its pack `pack`, else Qwen3.8's or its Coder's (ISTA-DASLab's, of 256 experts a layer) in
 *  Strataq's `data` folder, the first that ranks as many layers and experts as the model has: the engine refuses one
 *  for other counts. `metadata` is the header of the model's file. */
async function findExpertProfile(pack: string, metadata: Record<string, GgufValue>): Promise<string | undefined> {
    for (const profile of [path.join(pack, LEARNED_PROFILE), ...['expert-profile.bin', 'expert-profile-coder.bin']
        .map(name => path.join(STRATAQ_FOLDER, 'data', name))]) {
        // The header: "STRP", then the version, the layer count and the expert count as 32-bit integers
        const header = await readFileRange(profile, 0, 16).catch(() => undefined);
        if (header && header.toString('ascii', 0, 4) === 'STRP' && header.readUInt32LE(4) === 1
            && header.readUInt32LE(8) === getTrunkLayerCount(metadata)
            && header.readUInt32LE(12) === metadata[`${metadata['general.architecture']}.expert_count`])
            return profile;
    }
    return undefined;
}

/** Upgrades an explicit `--mtp` drafter folder `mtpDir` if it uses the retired legacy S2 format (has `experts.bin`
 *  and `dense.bin`, lacks `experts.txt`). Searches nearby folders (and the model's companion folders if `modelFile` is
 *  given) for `mtp-q2_0.gguf` or the full-precision drafter `.safetensors`, rebuilds into a cached sibling
 *  `${mtpDir}-native` folder, and returns its path. Returns `mtpDir` unchanged if it is not a legacy S2 folder.
 *  Throws an actionable error if it is legacy S2 and no source drafter can be found. */
export async function upgradeLegacyDrafter(mtpDir: string, modelFile: string | undefined,
    log: (line: string) => void): Promise<string> {
    const hasFile = (name: string) => stat(path.join(mtpDir, name)).then(s => s.isFile(), () => false);
    if (!await hasFile('experts.bin') || !await hasFile('dense.bin') || await hasFile('experts.txt'))
        return mtpDir;
    const folders = await getLegacyDrafterSearchFolders(mtpDir, modelFile);
    const found = await findDrafterInFolders(folders);
    if (!found) {
        throw new RangeError(`The drafter folder "${mtpDir}" uses the retired legacy S2 format (no experts.txt) `
            + 'and cannot be loaded by this engine. Strataq looked for a Qwen3.8 drafter source (mtp-q2_0.gguf or '
            + `full-precision .safetensors) in: ${folders.join(', ')}. Re-download the Qwen3.8 Drafter add-on on the `
            + 'Models page, put mtp-q2_0.gguf or the drafter .safetensors files in one of those folders, or disable '
            + 'drafting with --drafter off.');
    }
    const target = `${mtpDir}-native`;
    const vocab = path.join(STRATAQ_FOLDER, 'data', 'draft_vocab.bin');
    const source = JSON.stringify({ version: PACK_VERSIONS.qwen4exp,
        files: await Promise.all([...found.files, vocab].map(describeFile)) });
    if (await isPackCurrent(target, source))
        return target;
    log(`Upgrading legacy drafter "${mtpDir}" to native format in "${target}".`);
    await rm(target, { recursive: true, force: true });
    await found.build(target, log);
    const outputs = (await readdir(target, { withFileTypes: true }))
        .filter(e => e.isFile()).map(e => path.join(target, e.name));
    await writeFile(path.join(target, SOURCE_FILE), JSON.stringify({ source,
        outputs: await Promise.all(outputs.map(describeFile)) }));
    return target;
}

/** Finds what the drafter of a model of architecture `arch` can be made from: the model's own GGUF if it holds its
 *  MTP block (Qwen4-35B-A3B, Qwen3.6-35B-A3B), else, for `qwen4exp`, in its drafter folders (the model's own first),
 *  Qwen3.8's drafter GGUF file, else safetensors files that hold the drafter's tensors (Qwen's full-precision
 *  release, or the file of them that Strataq downloads), which are converted to such a file first (minutes). Returns
 *  the files the drafter is made from besides the model's and a function that makes the engine's drafter folder from
 *  them, or undefined if there are none. */
export async function findDrafterSource(file: string, arch: string)
    : Promise<{ files: string[]; build(out: string, log: (line: string) => void): Promise<void> } | undefined> {
    if (arch !== 'qwen4exp' && arch !== 'qwen35moe')
        return undefined;
    if (await hasInFileDrafter(file))
        return { files: [], build: (out, log) => buildInFileDrafter(file, out, log) };
    if (arch !== 'qwen4exp')
        return undefined;
    const drafterFile = await findDrafterFile(file);
    if (drafterFile)
        return { files: [drafterFile], build: out => buildDrafter(drafterFile, out) };
    let tensors;
    for (const folder of await getDrafterFolders(path.dirname(file))) {
        tensors ??= await findDrafterTensors(folder);
    }
    return tensors && makeSafetensorsDrafterSource(tensors);
}

/** Checks the source fingerprint and generated file sizes, so an incomplete folder is rebuilt. */
async function isPackCurrent(pack: string, source: string): Promise<boolean> {
    try {
        const saved = JSON.parse(await readFile(path.join(pack, SOURCE_FILE), 'utf8')) as {
            source: string; outputs: { file: string; size: number }[];
        };
        return saved.source === source && saved.outputs.length > 0
            && (await Promise.all(saved.outputs.map(async output => {
                const info = await stat(output.file);
                return info.isFile() && info.size === output.size;
            }))).every(Boolean);
    } catch {
        return false;
    }
}

/** Gets the file name of the expert ranking (in data/dsv41) for a DeepSeek model: Strata's setup chose it by the
 *  ISTA-DAS set, and used the 2.00 set's for the other low-bit sets. */
function getDeepSeekProfile(file: string): string {
    const name = getModelBaseName(file);
    return /coder/i.test(name) ? 'profile-coder.bin' : /IQ2_XS\b/i.test(name) ? 'profile-2.25.bin' : 'profile-2.00.bin';
}

/** Gets what identifies one of a model's files for SOURCE_FILE: a replaced or re-downloaded file differs in size or
 *  time. */
async function describeFile(file: string) {
    const info = await stat(file);
    return { file, size: info.size, modified: info.mtimeMs };
}

/** Collects deduplicated candidate folders where upstream Strata or Strataq may have left a Qwen3.8 drafter GGUF or
 *  full-precision `.safetensors` files for `mtpDir` (and optional `modelFile`). */
async function getLegacyDrafterSearchFolders(mtpDir: string, modelFile: string | undefined): Promise<string[]> {
    const parent = path.dirname(mtpDir), grand = path.dirname(parent);
    const siblings = (await readdir(parent, { withFileTypes: true }).catch(() => []))
        .filter(e => e.isDirectory() && path.join(parent, e.name) !== mtpDir && !e.name.endsWith('-native'))
        .map(e => path.join(parent, e.name)).sort();
    const grandKids = (await readdir(grand, { withFileTypes: true }).catch(() => []))
        .filter(e => e.isDirectory() && (/^mtp/i.test(e.name) || e.name.endsWith('-shared')))
        .map(e => path.join(grand, e.name)).sort();
    const modelFolders = modelFile ? await getDrafterFolders(path.dirname(modelFile)) : [];
    const seen = new Set<string>(), out: string[] = [];
    for (const folder of [mtpDir, parent, ...siblings, grand, ...grandKids, ...modelFolders]) {
        const key = process.platform === 'win32' ? folder.toLowerCase() : folder;
        if (!seen.has(key)) {
            seen.add(key);
            out.push(folder);
        }
    }
    return out;
}

/** Finds a Qwen3.8 drafter GGUF or full-precision `.safetensors` drafter across `folders`. */
async function findDrafterInFolders(folders: string[])
    : Promise<{ files: string[]; build(out: string, log: (line: string) => void): Promise<void> } | undefined> {
    const drafterFile = await findCompanion(folders,
        n => /\.gguf$/i.test(n) && !/-\d{5}-of-\d{5}\.gguf$/i.test(n),
        g => g.metadata['general.architecture'] === DRAFTER_ARCH);
    if (drafterFile)
        return { files: [drafterFile], build: out => buildDrafter(drafterFile, out) };
    for (const folder of folders) {
        const tensors = await findDrafterTensors(folder).catch(() => undefined);
        if (tensors)
            return makeSafetensorsDrafterSource(tensors);
    }
    return undefined;
}

/** Wraps full-precision drafter `tensors` as a source that converts them to Q2_0 GGUF then builds the drafter
 *  folder. */
function makeSafetensorsDrafterSource(tensors: NonNullable<Awaited<ReturnType<typeof findDrafterTensors>>>) {
    return {
        files: [...new Set(tensors.map(t => t.file))],
        build: async (out: string, log: (line: string) => void) => {
            log('Converting the full-precision drafter (this takes a few minutes).');
            const converted = path.join(path.dirname(out), 'mtp-q2_0.gguf');
            try {
                await makeDrafterGguf(tensors, converted, log);
                await buildDrafter(converted, out);
            } finally {
                await rm(converted, { force: true });
            }
        },
    };
}

/**
 *  The models Strataq can download, as `data/downloadable-models.json` lists them, and the server's downloads as the
 *  Get models page sees them. Downloading a model is separate from model configurations: a download fills a folder of
 *  the models folder, and a model configuration then names the model's file.
 */

/** The models Strataq can download: `data/downloadable-models.json`. */
export interface DownloadableModels {
    families: DownloadFamily[];
}

/** A model family (Qwen3.8-Flash-Next, …): its packs, each a quantization of the whole model, and its add-ons,
 *  which every pack can use and which can be downloaded with a pack or later. */
export interface DownloadFamily {
    /** Name of the family's folder in the models folder, which also identifies it (`Qwen3.8-Flash-Next`). */
    id: string;
    /** Name shown to the reader (`Qwen3.8-Flash-Next`). */
    title: string;
    /** `general.architecture` of its GGUF files, which is a model configuration's `arch` (`qwen4exp`). */
    arch: string;
    /** Matches the model's file name or GGUF general.name instead of `id`. Include the checkpoint when `id`
     *  alone would match other checkpoints too: `DeepSeek-V4.1-Flash-1017` prevents offering 1017's add-ons
     *  to `DeepSeek-V4.1-Flash-1214`. */
    modelName?: string;
    /** One sentence about the model, for the reader. */
    about: string;
    packs: DownloadPack[];
    addons: DownloadAddon[];
}

/** One quantization of a model: the files a model configuration's `model` names. */
export interface DownloadPack {
    /** Name of the pack's folder in its family's folder, which also identifies it in its family (`IQ3_S`). */
    id: string;
    /** Who made the files (`ISTA-DASLab`, `Unsloth`, `Gyro`); the Get models page recommends ISTA-DASLab first, then
     *  Unsloth, then Gyro (MAKERS). */
    maker: string;
    /** One sentence about the pack for the reader, if there is something to say (`fastest`). */
    about?: string;
    /** True for a pack made for coding (with half of the experts), which is not recommended for other work. */
    forCoding?: boolean;
    /** True for a pack that has not been tried with Strataq yet, which is not recommended. */
    untested?: boolean;
    /** Memory the model's weights take when all of them are in RAM and graphics memory, in GB (10^9 bytes): every
     *  tensor of the pack's GGUF files but the table the engine reads from the SSD (Qwen3.8's and Qwen4's per-layer
     *  embedding table, DeepSeek's Engram). app/scripts/pin-downloads.ts reads it from the files' headers. With less memory,
     *  the engine reads some experts from the SSD, which is slower. */
    memoryGB: number;
    files: DownloadFile[];
}

/** Something that every pack of a family can use, kept in the family's shared folder (`<family>-shared`, beside the
 *  packs' folders), where the server finds it by its contents (packs/companions.ts). */
export interface DownloadAddon {
    /** What it is: the picture reader's weights (an mmproj file), or a drafter that writes faster. */
    kind: 'pictures' | 'drafter';
    /** Name shown to the reader (`Picture reader`). */
    title: string;
    /** One sentence about what it does, for the reader. */
    about: string;
    /** Files downloaded whole. */
    files?: DownloadFile[];
    /** Tensors downloaded from a larger release's safetensors files by byte ranges, into one safetensors file. */
    tensors?: TensorDownload;
    /** What a model's first load turns the add-on into, if it converts it (Qwen3.8's drafter, into a folder of each
     *  pack): the bytes that takes, and how, for the reader. An add-on without it is used as downloaded. */
    conversion?: { size: number; about: string };
}

/** A file of a Hugging Face repository at a fixed commit. */
export interface DownloadFile {
    /** Repository (`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`). */
    repo: string;
    /** Commit the file is taken at: a full Git hash, so that the file and its hash cannot change. */
    revision: string;
    /** Path of the file in the repository, which is also its name on disk (without its folders). */
    path: string;
    /** Size in bytes. */
    size: number;
    /** SHA-256 of the contents, in lowercase hex. */
    sha256: string;
    /** True for a pack's file that several packs share (DeepSeek's Engram table): it goes in the family's shared
     *  folder, where the server finds it as a companion file, and is downloaded once. */
    shared?: boolean;
    /** For files of several packs that hold the same tensors, under their own names and with headers that differ
     *  (Unsloth's DeepSeek Engram tables, which differ in split.no and split.count): a name for those tensors. A
     *  file with the same name and size on disk becomes this file too, as a hard link (DownloadQueue).
     *  Why not simpler: the SHA-256 that links identical files differs with the headers; `shared` does not fit,
     *  as each pack finds its split's files by its own file names; and a pack that used another pack's file
     *  in place would break when that pack is deleted, while a hard link keeps the bytes. The cost is that the
     *  linked file's header names the other pack's split, which isEngramTable (packs/deepseek-pack.ts) allows. */
    sameTensors?: string;
}

/** Tensors taken from a repository's safetensors files (whose `model.safetensors.index.json` says which file holds
 *  each tensor) by byte ranges, and written into one safetensors file: Qwen3.8's drafter, which is 31 `mtp.*`
 *  tensors of Qwen's 131-file release. */
export interface TensorDownload {
    repo: string;
    revision: string;
    /** Start of the names of the tensors to take (`mtp.`). */
    prefix: string;
    /** Name of the file written in the family's folder (`Qwen3.8-Flash-Next-drafter.safetensors`). */
    file: string;
    /** Size of the tensors' data in bytes, for the reader and the free-space check. */
    size: number;
}

/** The state of one download, as `GET /api/downloads` reports it. */
export interface DownloadState {
    /** Identifies the download in the routes that pause, resume or remove it. */
    id: string;
    /** What it downloads, for the reader (`Qwen3.8-Flash-Next IQ3_S`, `Qwen3.8-Flash-Next picture reader`). */
    title: string;
    /** Folder the files go in. */
    folder: string;
    status: 'queued' | 'downloading' | 'paused' | 'waiting' | 'done' | 'failed';
    /** Bytes of all its files, and bytes downloaded so far. */
    totalBytes: number;
    doneBytes: number;
    /** Bytes a second over the last few seconds, while downloading. */
    speed?: number;
    /** Why it failed, or why it waits (the connection dropped; it tries again by itself). */
    message?: string;
    /** For a finished pack, its (first) model file, which a new model configuration can name. */
    modelFile?: string;
}

/** What `POST /api/downloads` asks for: a pack and the add-ons to get with it, or add-ons alone for a model on the
 *  computer (its first file, `modelFile`). Add-ons go in the family's shared folder for downloaded packs, or the
 *  model's own folder otherwise. */
export interface DownloadRequest {
    family: string;
    pack?: string;
    addons: DownloadAddon['kind'][];
    /** The models folder to put a pack in (default: the server's); unused for add-ons of a model on the computer. */
    folder?: string;
    /** The model whose add-ons to get. */
    modelFile?: string;
}

/** An add-on of a model on the computer (a model configuration's), and whether the model has it. */
export interface ModelAddon {
    /** The catalog's family of the model, which a download request names. */
    family: string;
    kind: DownloadAddon['kind'];
    title: string;
    about: string;
    /** Bytes to download. */
    size: number;
    /** Where the server found the add-on (it looks beside the model, in the folder above and in the `*-shared`
     *  folders beside it): its file, or the model's for a drafter inside it. Undefined if it did not. */
    foundAt?: string;
}

/** Gets the bytes that downloading an add-on takes. */
export function getAddonSize(addon: DownloadAddon): number {
    return (addon.files ?? []).reduce((sum, f) => sum + f.size, 0) + (addon.tensors?.size ?? 0);
}

/** The server's answer to `GET /api/downloads`. */
export interface DownloadsOverview {
    catalog: DownloadableModels;
    downloads: DownloadState[];
    /** The server's models folder, where packs go unless the reader chooses another. */
    modelsFolder: string;
    /** RAM of the server's computer that the system reports, in GB (10^9 bytes). */
    ramGB: number;
    /** Memory of the computer's graphics cards in GB: a card's own, or the part of the RAM an APU's settings set aside
     *  for it, which `ramGB` leaves out; 0 if none was found. */
    graphicsGB: number;
}

/** How well a pack fits a computer's memory: with room to spare for the system, other programs and conversations
 *  (`fits`), with little room (`tight`), or not at all (`too-big`: the engine reads some experts from the SSD). */
export type PackFit = 'fits' | 'tight' | 'too-big';

/** The makers whose packs are recommended, most preferred first; others come after them. */
export const MAKERS: readonly string[] = ['ISTA-DASLab', 'Unsloth', 'Gyro'];

/** Gets how well `pack` fits a computer with `memoryGB` of RAM and graphics memory together. Room to spare is 8 GB
 *  plus a tenth of the memory, for the system, other programs and the engine's conversations. */
export function getPackFit(pack: DownloadPack, memoryGB: number): PackFit {
    return pack.memoryGB + 8 + memoryGB / 10 <= memoryGB ? 'fits' : pack.memoryGB <= memoryGB ? 'tight' : 'too-big';
}

/** Finds the pack of `family` to recommend for a computer with `memoryGB` of RAM and graphics memory together: of
 *  the most preferred maker (MAKERS) with a pack that fits with room to spare, the largest such pack, since a maker's
 *  larger packs keep more of the model's quality. Packs for coding and untested packs are left out. Returns undefined
 *  if none fits. */
export function findRecommendedPack(family: DownloadFamily, memoryGB: number): DownloadPack | undefined {
    const fitting = family.packs.filter(x => !x.forCoding && !x.untested && getPackFit(x, memoryGB) === 'fits');
    const rank = (maker: string) => MAKERS.includes(maker) ? MAKERS.indexOf(maker) : MAKERS.length;
    const maker = fitting.map(x => x.maker).sort((a, b) => rank(a) - rank(b))[0];
    return fitting.filter(x => x.maker === maker).sort((a, b) => b.memoryGB - a.memoryGB)[0];
}

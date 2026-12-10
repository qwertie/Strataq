/**
 *  The models Strataq can download, as `data/downloadable-models.json` lists them, and the server's downloads as the
 *  Models tab sees them. Downloading a model is separate from model configurations: a download fills a folder of the
 *  models folder, and a model configuration then names the model's file.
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
    /** One sentence about the model, for the reader. */
    about: string;
    packs: DownloadPack[];
    addons: DownloadAddon[];
}

/** One quantization of a model: the files a model configuration's `model` names. */
export interface DownloadPack {
    /** Name of the pack's folder in its family's folder, which also identifies it in its family (`IQ3_S`). */
    id: string;
    /** Who made the files (`ISTA-DASLab`, `Unsloth`, `Gyro`); the Models tab recommends ISTA-DASLab first, then
     *  Unsloth, then Gyro. */
    maker: string;
    /** One sentence about the pack for the reader, if there is something to say (`fastest`). */
    about?: string;
    /** Memory the model's weights take, RAM and graphics memory together, in GB (10^9 bytes), where a document
     *  states it; unknown if absent. */
    memoryGB?: number;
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
    /** True if the server finds the add-on where it looks for the model's. */
    present: boolean;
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
    /** RAM of the server's computer, in GB (10^9 bytes). */
    ramGB: number;
}

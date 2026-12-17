/**
 *  Turning what the reader asks to download (a pack of a model in the catalog, data/downloadable-models.json, and
 *  its add-ons) into the files the download queue gets, and where they go: a pack in
 *  `<models folder>/<family>/<pack>`, the add-ons and the files that packs share in
 *  `<models folder>/<family>/<family>-shared`, where the server finds them for every pack (packs/companions.ts).
 */
import { readFile } from 'node:fs/promises';
import path from 'node:path';

import {
    type DownloadableModels, type DownloadFamily, type DownloadFile, type DownloadRequest,
} from '../base/downloads.ts';
import { type DownloadItem, type NewDownload } from './queue.ts';
import { getHuggingFaceUrl } from './transfer.ts';

/** Reads the catalog of downloadable models from its file. */
export async function readCatalog(file: string): Promise<DownloadableModels> {
    return JSON.parse(await readFile(file, 'utf8')) as DownloadableModels;
}

/** Finds the catalog's family of the model whose (first) file is `modelFile`, of architecture `arch`. Families can
 *  share an architecture (Qwen3.8-Flash-Next and Qwen4-35B-A3B), so the first of these that fits wins:
 *  1. the family with a file of that name;
 *  2. the family whose name (its `modelName`, else its id) the model's own name (`modelName`, its header's
 *     `general.name`) holds;
 *  3. the family whose name the file name holds;
 *  4. the architecture's only family.
 *  Where several names fit, the longest wins (`Qwen4-35B-A3B` over `Qwen4`). Returns undefined if none fits. */
export function findModelFamily(catalog: DownloadableModels, modelFile: string, arch: string, modelName?: string)
    : DownloadFamily | undefined {
    const families = catalog.families.filter(f => f.arch === arch);
    const fileName = path.basename(modelFile);
    return families.find(f => f.packs.some(p => p.files.some(file => path.posix.basename(file.path) === fileName)))
        ?? findNamedFamily(modelName ?? '') ?? findNamedFamily(fileName)
        ?? (families.length === 1 ? families[0] : undefined);

    function findNamedFamily(name: string): DownloadFamily | undefined {
        const simple = simplifyName(name);
        return families.filter(f => simple.includes(getName(f)))
            .sort((a, b) => getName(b).length - getName(a).length)[0];
    }

    function getName(family: DownloadFamily): string {
        return simplifyName(family.modelName ?? family.id);
    }
}

/** Gets the downloads that `request` asks for, `modelsFolder` being the server's models folder: the pack first,
 *  then each add-on as a download of its own. Throws a RangeError for a family, pack or add-on the catalog lacks. */
export function planDownloads(catalog: DownloadableModels, request: DownloadRequest, modelsFolder: string)
    : NewDownload[] {
    const family = catalog.families.find(f => f.id === request.family);
    if (!family)
        throw new RangeError(`Strataq cannot download a model called "${request.family}".`);
    const familyFolder = path.join(path.resolve(request.folder ?? modelsFolder), family.id);
    const sharedFolder = path.join(familyFolder, `${family.id}-shared`);
    const addonFolder = request.modelFile ? getAddonFolder(request.modelFile, family) : sharedFolder;
    return [...request.pack ? [planPack(family, request.pack, familyFolder, sharedFolder)] : [],
        ...request.addons.map(kind => planAddon(family, kind, addonFolder))];
}

/** Keeps later add-ons shared when a model configuration names a pack in the catalog's folder layout. */
function getAddonFolder(modelFile: string, family: DownloadFamily): string {
    const folder = path.dirname(path.resolve(modelFile));
    const parent = path.dirname(folder);
    return path.basename(parent) === family.id && family.packs.some(p => p.id === path.basename(folder))
        ? path.join(parent, `${family.id}-shared`) : folder;
}

/** Gets the download of a pack of `family` into its folder in `familyFolder`; the files that packs share go in
 *  `sharedFolder`. */
function planPack(family: DownloadFamily, id: string, familyFolder: string, sharedFolder: string): NewDownload {
    const pack = family.packs.find(p => p.id === id);
    if (!pack)
        throw new RangeError(`${family.title} has no pack called "${id}".`);
    const folder = path.join(familyFolder, pack.id);
    const items = pack.files.map(source => getItem(source, source.shared ? sharedFolder : folder));
    // The model's file is its only GGUF file of the pack's own, or the first of a split model's
    const modelFile = items.map(i => i.file).find(f => path.dirname(f) === folder && /\.gguf$/i.test(f)
        && (!/-\d{5}-of-\d{5}\.gguf$/i.test(f) || /-00001-of-\d{5}\.gguf$/i.test(f)));
    return { title: `${family.title} ${pack.id}`, folder, items, modelFile };
}

/** Gets the download of the add-on of `family` of this kind into `folder`. */
function planAddon(family: DownloadFamily, kind: string, folder: string): NewDownload {
    const addon = family.addons.find(a => a.kind === kind);
    if (!addon)
        throw new RangeError(`${family.title} has no ${kind} add-on.`);
    const items: DownloadItem[] = [
        ...(addon.files ?? []).map(source => getItem(source, folder)),
        ...addon.tensors ? [{ tensors: addon.tensors, file: path.join(folder, addon.tensors.file) }] : []];
    return { title: `${family.title} ${addon.title.toLowerCase()}`, folder, items };
}

/** Gets the download of a catalog file into `folder`, under its own name. */
function getItem(source: DownloadFile, folder: string): DownloadItem {
    return { file: path.join(folder, path.posix.basename(source.path)),
        link: { url: getHuggingFaceUrl(source.repo, source.revision, source.path), size: source.size,
            sha256: source.sha256, ...source.sameTensors && { sameTensors: source.sameTensors } } };
}

/** Gets a model's name in lowercase letters and digits only, so that `Qwen3.8-Flash-Next GSQ-RCO` holds
 *  `Qwen3.8-Flash-Next`'s. */
function simplifyName(name: string): string {
    return name.toLowerCase().replace(/[^a-z0-9]/g, '');
}

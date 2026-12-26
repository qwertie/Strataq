/**
 *  Whether a model on the computer has its add-ons (data/downloadable-models.json's): the picture reader's weights
 *  and a drafter, which the model configuration editor offers to download when they are missing.
 */
import { type DownloadAddon } from '../base/downloads.ts';
import { findMistralDrafterFile, findPictureReaderWeights } from './companions.ts';
import { findDeepSeekFiles } from './deepseek-pack.ts';
import { findDrafterSource } from './packs.ts';

/** Finds the add-on of this kind of the model whose (first) file is `modelFile`, of architecture `arch`, where the
 *  server looks for it: its file, or `modelFile` for a drafter inside the model's file. Undefined if there is none; a
 *  model whose files cannot be read has none. */
export async function findAddon(modelFile: string, arch: string, kind: DownloadAddon['kind'])
    : Promise<string | undefined> {
    try {
        if (arch === 'deepseek41') {
            const files = await findDeepSeekFiles(modelFile);
            return kind === 'pictures' ? files.mmproj : files.dspark;
        }
        if (arch === 'muse-glimmer')   // (its engine has neither a drafter nor a picture reader yet)
            return undefined;
        if (arch === 'nemochonk')   // (its engine does not read pictures yet)
            return kind === 'pictures' ? undefined : await findMistralDrafterFile(modelFile);
        if (kind === 'pictures')
            return await findPictureReaderWeights(modelFile);
        const drafter = await findDrafterSource(modelFile, arch);
        return drafter && (drafter.files[0] ?? modelFile);
    } catch {
        return undefined;
    }
}

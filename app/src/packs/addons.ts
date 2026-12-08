/**
 *  Whether a model on the computer has its add-ons (data/downloadable-models.json's): the picture reader's weights
 *  and a drafter, which the model configuration editor offers to download when they are missing.
 */
import { type DownloadAddon } from '../base/downloads.ts';
import { findPictureReaderWeights } from './companions.ts';
import { findDeepSeekFiles } from './deepseek-pack.ts';
import { findDrafterSource } from './packs.ts';

/** Tells whether the model whose (first) file is `modelFile`, of architecture `arch`, has the add-on of this kind
 *  where the server looks for it. A model whose files cannot be read has none. */
export async function hasAddon(modelFile: string, arch: string, kind: DownloadAddon['kind']): Promise<boolean> {
    try {
        if (arch === 'deepseek41') {
            const files = await findDeepSeekFiles(modelFile);
            return !!(kind === 'pictures' ? files.mmproj : files.dspark);
        }
        return !!await (kind === 'pictures' ? findPictureReaderWeights(modelFile) : findDrafterSource(modelFile));
    } catch {
        return false;
    }
}

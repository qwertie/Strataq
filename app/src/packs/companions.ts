/**
 *  Finding a model's companion files: GGUF files that belong to a model without being one (picture readers,
 *  drafters, DeepSeek's Engram tables), which setups put beside the model's files or in a folder near them.
 */
import { readdir } from 'node:fs/promises';
import path from 'node:path';

import { DRAFTER_ARCH } from './drafter-pack.ts';
import { readGguf, type GgufFile } from './gguf.ts';

/** Names the file of a picture reader's weights (llama.cpp's "mmproj" file). */
export const PICTURE_READER_FILE = /^mmproj.*\.gguf$/i;

/** Finds the weights of the picture reader (strata-vision) for the Qwen model whose (first) file is `modelFile`: an
 *  mmproj file among its companion folders whose output rows are as wide as the model's own, so that one Qwen
 *  model's reader is not taken for another's. Returns undefined if there is none. */
export async function findPictureReaderWeights(modelFile: string): Promise<string | undefined> {
    const model = (await readGguf(modelFile)).metadata;
    const width = model[`${model['general.architecture']}.embedding_length`];
    return findCompanion(await getCompanionFolders(path.dirname(modelFile)), n => PICTURE_READER_FILE.test(n),
        g => g.metadata['clip.has_vision_encoder'] === true && g.metadata['clip.vision.projection_dim'] === width);
}

/** Finds the drafter of the Qwen3.8 model whose (first) file is `modelFile`: a GGUF file in the model's folder whose
 *  header says it is one (DRAFTER_ARCH; Strata named it mtp-q2_0.gguf). Returns undefined if there is none. */
export async function findDrafterFile(modelFile: string): Promise<string | undefined> {
    return findCompanion([path.dirname(modelFile)],
        n => /\.gguf$/i.test(n) && !/-\d{5}-of-\d{5}\.gguf$/i.test(n),
        g => g.metadata['general.architecture'] === DRAFTER_ARCH);
}

/** Gets the folders a model's companion files may be in: the model's own, the one above it, and the `*-shared`
 *  folders beside the model's (setup downloaded the files the sets share to one). */
export async function getCompanionFolders(folder: string) {
    const parent = path.dirname(folder);
    const shared = (await readdir(parent, { withFileTypes: true }).catch(() => []))
        .filter(e => e.isDirectory() && e.name.endsWith('-shared')).map(e => path.join(parent, e.name)).sort();
    return [folder, parent, ...shared];
}

/** Finds the first file, in `folders` order and by name, whose name passes `isNamed` and whose header passes
 *  `test`. */
export async function findCompanion(folders: string[], isNamed: (name: string) => boolean,
    test: (g: GgufFile) => boolean = () => true) {
    for (const folder of folders) {
        for (const n of (await readdir(folder).catch(() => [])).filter(isNamed).sort()) {
            const file = path.join(folder, n);
            if (await readGguf(file).then(test, () => false))
                return file;
        }
    }
    return undefined;
}

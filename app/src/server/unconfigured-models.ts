/**
 *  The downloaded models that no model configuration names yet, which the Models page lists so that the reader can set
 *  them up: the models in the models folder (in its family and pack folders) and those of finished downloads
 *  elsewhere.
 */
import { stat } from 'node:fs/promises';
import path from 'node:path';

import { type DownloadState } from '../base/downloads.ts';
import { type ModelConfigEntry } from '../base/model-configs.ts';
import { findPackGguf, getWorkingFolder } from '../engine/launch.ts';
import { findModelFile, findModelFiles } from '../packs/packs.ts';

/** How many folders below the models folder a model is looked for: `<family>/<pack>/<file>` is two. */
const SEARCH_DEPTH = 3;

/** Finds the models in `modelsFolder` and the finished `downloads` that none of the model configurations `entries`
 *  names: the full path of each one's single or first GGUF file. */
export async function findUnconfiguredModels(modelsFolder: string, downloads: DownloadState[],
    entries: ModelConfigEntry[]): Promise<string[]> {
    const downloaded = downloads.flatMap(d => d.status === 'done' && d.modelFile ? [path.resolve(d.modelFile)] : []);
    const present = await Promise.all(downloaded.map(f => stat(f).then(() => [f], () => [])));
    const files = [...await findModelFiles(path.resolve(modelsFolder), SEARCH_DEPTH), ...present.flat()];
    const unnamed = new Map(files.map(f => [getPathKey(f), f]));
    for (const named of await Promise.all(entries.map(findNamedModel))) {
        if (named)
            unnamed.delete(getPathKey(named));
    }
    return [...unnamed.values()];
}

/** Finds the model file a model configuration names: its `model`, or the file its Strata-era pack was made from.
 *  Returns undefined if there is none. */
async function findNamedModel(entry: ModelConfigEntry): Promise<string | undefined> {
    return entry.config.model
        ? findModelFile(path.resolve(getWorkingFolder(entry), entry.config.model)).catch(() => undefined)
        : findPackGguf(entry);
}

/** Gets what identifies the file at the full path `file`: the path, in lower case on Windows, whose file names
 *  ignore case. */
function getPathKey(file: string): string {
    return process.platform === 'win32' ? file.toLowerCase() : file;
}

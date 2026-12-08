import { access, mkdir, readdir, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import path from 'node:path';

import {
    getModelConfigFileName, getModelConfigWithSettingsAsArgs, isReservedFileName,
    type ModelConfig, type ModelConfigEntry,
} from '../base/model-configs.ts';
import { findModel, findPackArch } from '../engine/launch.ts';

/** Reads and writes the model configuration files (`<name>.json`) of one folder. A model configuration read without
 *  `arch` gets the model family of its model file or legacy pack folder, so that the model decides the engine. Engine
 *  settings in a model configuration's `env` are read and written as flags in its `args`
 *  (getModelConfigWithSettingsAsArgs). */
export class ModelConfigStore {
    readonly folder: string;

    constructor(folder: string) {
        this.folder = folder;
    }

    /** Lists the folder's model configurations by name; a file that cannot be read is listed with its error. */
    async list(): Promise<ModelConfigEntry[]> {
        await mkdir(this.folder, { recursive: true });
        const names = (await readdir(this.folder))
            .filter(f => f.endsWith('.json') && !isReservedFileName(f)).sort();
        return Promise.all(names.map(async f => {
            const entry: ModelConfigEntry = { name: path.basename(f, '.json'), file: path.join(this.folder, f),
                config: {} };
            try {
                entry.config = await readModelConfig(entry);
            } catch (e) {
                entry.error = (e as Error).message;
            }
            return entry;
        }));
    }

    async get(name: string): Promise<ModelConfigEntry> {
        const entry = (await this.list()).find(e => e.name === name);
        if (!entry)
            throw new RangeError(`There is no model configuration called "${name}".`);
        if (entry.error)
            throw new RangeError(`The model configuration "${name}" cannot be read: ${entry.error}`);
        return entry;
    }

    /** Gets the model configuration called `nameOrFile` in the folder, or, for a name ending in `.json`, the model
     *  configuration in that file (for the developer tools in app/scripts). */
    async getByNameOrFile(nameOrFile: string): Promise<ModelConfigEntry> {
        if (!nameOrFile.endsWith('.json'))
            return this.get(nameOrFile);
        const entry: ModelConfigEntry = { name: path.basename(nameOrFile, '.json'), file: path.resolve(nameOrFile),
            config: {} };
        return { ...entry, config: await readModelConfig(entry) };
    }

    /** Writes a model configuration, replacing the file safely (a crash leaves the old or the new file, never half of
     *  one). `oldName` is its name before editing (none for a new one). Throws a `RangeError` rather than replace a
     *  different configuration called `name`. */
    async save(name: string, config: ModelConfig, oldName?: string): Promise<ModelConfigEntry> {
        const file = path.join(this.folder, getModelConfigFileName(name));
        if (name !== oldName && await access(file).then(() => true, () => false))
            throw new RangeError(`There is already a model configuration called "${name}".`);
        const temp = `${file}.tmp`;
        const saved = getModelConfigWithSettingsAsArgs(config);
        await writeFile(temp, JSON.stringify(saved, null, 1) + '\n');
        await rename(temp, file);
        if (oldName && oldName !== name)
            await unlink(path.join(this.folder, getModelConfigFileName(oldName)));
        return { name, file, config: saved };
    }

    async delete(name: string) {
        await unlink(path.join(this.folder, getModelConfigFileName(name)));
    }
}

/** Reads the model configuration file of `entry`, with the settings of its `env` as flags, filling in a missing `arch`
 *  from its model's file (findModel) or, in a Strata-era model configuration, its pack folder (findPackArch). */
async function readModelConfig(entry: ModelConfigEntry): Promise<ModelConfig> {
    // (Notepad and PowerShell 5 save UTF-8 with a byte-order mark, which JSON.parse refuses)
    const text = (await readFile(entry.file, 'utf8')).replace(/^\uFEFF/, '');
    const config = getModelConfigWithSettingsAsArgs(JSON.parse(text));
    if (!config.arch) {
        const model = await findModel({ ...entry, config });
        config.arch = (model && 'arch' in model ? model.arch : await findPackArch({ ...entry, config })) ?? undefined;
    }
    return config;
}

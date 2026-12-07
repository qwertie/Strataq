import { access, mkdir, readdir, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import path from 'node:path';

import { getPresetFileName, getPresetWithSettingsAsArgs, type Preset, type PresetEntry } from '../base/presets.ts';
import { findModel, findPackArch } from '../engine/launch.ts';

/** Reads and writes the preset files (`strata-<name>.json`) of one folder. A preset read without `arch` gets the
 *  model family of its model file or legacy pack folder, so that the model decides the engine. Engine settings in a
 *  preset's `env` are read and written as flags in its `args` (getPresetWithSettingsAsArgs). */
export class PresetStore {
    readonly folder: string;

    constructor(folder: string) {
        this.folder = folder;
    }

    /** Lists the folder's presets by name; a file that cannot be read is listed with its error. */
    async list(): Promise<PresetEntry[]> {
        await mkdir(this.folder, { recursive: true });
        const names = (await readdir(this.folder)).filter(f => /^strata-.+\.json$/.test(f)).sort();
        return Promise.all(names.map(async f => {
            const entry: PresetEntry = { name: f.slice('strata-'.length, -'.json'.length),
                file: path.join(this.folder, f), preset: {} };
            try {
                entry.preset = await readPreset(entry);
            } catch (e) {
                entry.error = (e as Error).message;
            }
            return entry;
        }));
    }

    async get(name: string): Promise<PresetEntry> {
        const entry = (await this.list()).find(e => e.name === name);
        if (!entry)
            throw new RangeError(`There is no preset called "${name}".`);
        if (entry.error)
            throw new RangeError(`The preset "${name}" cannot be read: ${entry.error}`);
        return entry;
    }

    /** Gets the preset called `nameOrFile` in the folder, or, for a name ending in `.json`, the preset in that file
     *  (for the developer tools in app/scripts). */
    async getByNameOrFile(nameOrFile: string): Promise<PresetEntry> {
        if (!nameOrFile.endsWith('.json'))
            return this.get(nameOrFile);
        const entry: PresetEntry = { name: path.basename(nameOrFile, '.json').replace(/^strata-/, ''),
            file: path.resolve(nameOrFile), preset: {} };
        return { ...entry, preset: await readPreset(entry) };
    }

    /** Writes a preset, replacing the file safely (a crash leaves the old or the new file, never half of one).
     *  `oldName` is the name of the preset being edited (none for a new one); the preset is renamed from it.
     *  Throws a `RangeError` rather than replace a different preset called `name`. */
    async save(name: string, preset: Preset, oldName?: string): Promise<PresetEntry> {
        const file = path.join(this.folder, getPresetFileName(name));
        if (name !== oldName && await access(file).then(() => true, () => false))
            throw new RangeError(`There is already a preset called "${name}".`);
        const temp = `${file}.tmp`;
        const saved = getPresetWithSettingsAsArgs(preset);
        await writeFile(temp, JSON.stringify(saved, null, 1) + '\n');
        await rename(temp, file);
        if (oldName && oldName !== name)
            await unlink(path.join(this.folder, getPresetFileName(oldName)));
        return { name, file, preset: saved };
    }

    async delete(name: string) {
        await unlink(path.join(this.folder, getPresetFileName(name)));
    }
}

/** Reads the preset file of `entry`, with the settings of its `env` as flags, filling in a missing `arch` from its
 *  model's file (findModel) or, in a Strata-era preset, its pack folder (findPackArch). */
async function readPreset(entry: PresetEntry): Promise<Preset> {
    // (Notepad and PowerShell 5 save UTF-8 with a byte-order mark, which JSON.parse refuses)
    const text = (await readFile(entry.file, 'utf8')).replace(/^\uFEFF/, '');
    const preset = getPresetWithSettingsAsArgs(JSON.parse(text));
    if (!preset.arch) {
        const model = await findModel({ ...entry, preset });
        preset.arch = (model && 'arch' in model ? model.arch : await findPackArch({ ...entry, preset })) ?? undefined;
    }
    return preset;
}

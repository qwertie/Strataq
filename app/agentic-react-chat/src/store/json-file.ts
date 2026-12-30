import { decodeText, encodeText } from './encoding.js';
import type { StoreFiles } from './store-files.js';

/** Ends the name of a file that was set aside because it couldn't be read. */
const DAMAGED = '.damaged';

/** Reads a JSON file in `folder`, if it exists. If it's damaged, so that `isValid` rejects its
 *  contents, it is set aside by renaming it, since a new one may be written, and `undefined` is
 *  returned. */
export async function readJsonFile<T>(
    files: StoreFiles,
    folder: string,
    name: string,
    isValid: (value: unknown) => value is T,
): Promise<T | undefined> {
    const path = `${folder}/${name}`;
    const bytes = await files.read(path);
    if (!bytes) {
        return undefined;
    }
    const value = tryParseJson(bytes);
    if (!isValid(value)) {
        await files.write(path + DAMAGED, bytes);
        await files.remove(path);
        return undefined;
    }
    return value;
}

export function writeJsonFile(files: StoreFiles, folder: string, name: string, value: unknown): Promise<void> {
    return files.write(`${folder}/${name}`, encodeText(JSON.stringify(value)));
}

/** Gets the original names of files that `readJsonFile` set aside, from the names in their folder. */
export function getDamagedNames(names: readonly string[]): string[] {
    return names.filter(name => name.endsWith(DAMAGED)).map(name => name.slice(0, -DAMAGED.length));
}

/** Parses JSON, giving `undefined` if it's invalid. */
export function tryParseJson(bytes: Uint8Array): unknown {
    try {
        return JSON.parse(decodeText(bytes));
    } catch {
        return undefined;
    }
}

export function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Whether `value` is an object with strings under `keys`. */
export function hasStrings<K extends string>(
    value: unknown,
    ...keys: K[]
): value is Record<string, unknown> & Record<K, string> {
    return isRecord(value) && keys.every(key => typeof value[key] === 'string');
}

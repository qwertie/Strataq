import type { ImageAttachment } from '../types.js';
import { decodeDataUrl, encodeDataUrl, hashText } from './encoding.js';
import { hasStrings } from './json-file.js';
import type { StoreFiles } from './store-files.js';
import { mapStrings } from './stored-strings.js';

/** Pictures smaller than this stay in the data, as a file would take a block of disk space (4 KB
 *  on most file systems) anyway. */
const MIN_FILE_CHARS = 5500;
/** Starts the URL of a picture that is in a file; the file's name follows. */
const FILE_URL = 'picture-file:';

/** Copies `value` for saving, with each big picture in it (a data URL) moved to a file in `folder`
 *  that is named by its content, so a picture used twice is stored once. */
export async function savePictures<T>(files: StoreFiles, folder: string, value: T): Promise<T> {
    const pictures = new Map<string, Uint8Array>();
    const saved = mapStrings(value, text => {
        const data = text.length >= MIN_FILE_CHARS && text.startsWith('data:image/') ? decodeDataUrl(text) : undefined;
        if (!data) {
            return text;
        }
        // "svg+xml" becomes "svg", which `loadPictures` reverses
        const name = `${hashText(text)}.${data.type.slice('image/'.length).replace('+xml', '')}`;
        pictures.set(name, data.bytes);
        return FILE_URL + name;
    });
    const existing = pictures.size > 0 ? await files.list(folder) : [];
    for (const [name, bytes] of pictures) {
        if (!existing.includes(name)) {
            await files.write(`${folder}/${name}`, bytes);
        }
    }
    return saved;
}

/** Reverses `savePictures`. A picture whose file was deleted keeps a URL that `isLostPicture`
 *  recognizes. */
export async function loadPictures<T>(files: StoreFiles, folder: string, value: T): Promise<T> {
    const urls = new Map<string, string>();
    mapStrings(value, text => {
        if (text.startsWith(FILE_URL)) {
            urls.set(text, text);
        }
        return text;
    });
    for (const url of urls.keys()) {
        const name = url.slice(FILE_URL.length);
        const bytes = /^\w+\.\w[\w.-]*$/.test(name) ? await files.read(`${folder}/${name}`) : undefined;
        if (bytes) {
            const type = name.slice(name.indexOf('.') + 1).replace(/^svg$/, 'svg+xml');
            urls.set(url, encodeDataUrl(`image/${type}`, bytes));
        }
    }
    return urls.size > 0 ? mapStrings(value, text => urls.get(text) ?? text) : value;
}

/** Whether `value` can be a list of pictures, or their absence. */
export function areOptionalPictures(value: unknown): value is ImageAttachment[] | undefined {
    return value === undefined || (Array.isArray(value) && value.every(picture => hasStrings(picture, 'url')));
}

/** Whether `url` is that of a picture whose file was deleted. */
export function isLostPicture(url: string): boolean {
    return url.startsWith(FILE_URL);
}

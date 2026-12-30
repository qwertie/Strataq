/** Where `makeFolderStore` keeps conversations: files on disk, or something that acts like them.
 *  Paths are relative and separated by `/`, and folders exist while they contain files. */
export interface StoreFiles {
    /** The path of the root folder, if the user can open it. */
    root?: string;
    /** Lists the names of the files and folders in `folder` (`''` is the root). */
    list(folder: string): Promise<string[]>;
    /** Reads the bytes from `start` to `end` of a file (default: all), or fewer if it is shorter.
     *  Gives `undefined` if there is no such file. */
    read(path: string, start?: number, end?: number): Promise<Uint8Array | undefined>;
    /** Creates or replaces a file, never leaving half of it. */
    write(path: string, data: Uint8Array): Promise<void>;
    /** Adds `data` to the end of a file, creating it if necessary, and returns where it starts. */
    append(path: string, data: Uint8Array): Promise<number>;
    /** Shortens a file to `size` bytes. */
    truncate(path: string, size: number): Promise<void>;
    /** Moves a folder. */
    move(from: string, to: string): Promise<void>;
    /** Deletes a file, or a folder with all it contains, if it exists. */
    remove(path: string): Promise<void>;
    /** Runs `task` while no one else (e.g. another browser tab) uses the files. `isStale` tells
     *  whether someone else did since the last call, so that what was read before may be outdated.
     *  Without this method, the files must have only one user. */
    lock?<T>(task: (isStale: boolean) => Promise<T>): Promise<T>;
}

/** Makes `StoreFiles` that are kept in memory. */
export function makeMemoryFiles(): StoreFiles {
    const files = new Map<string, Uint8Array>();
    return {
        async list(folder) {
            const prefix = folder && `${folder}/`;
            const inside = [...files.keys()].filter(path => path.startsWith(prefix));
            return [...new Set(inside.map(path => path.slice(prefix.length).split('/')[0]))];
        },
        read: async (path, start, end) => files.get(path)?.slice(start, end),
        async write(path, data) {
            files.set(path, data);
        },
        async append(path, data) {
            const old = files.get(path) ?? new Uint8Array();
            files.set(path, concatBytes([old, data]));
            return old.length;
        },
        async truncate(path, size) {
            files.set(path, files.get(path)?.slice(0, size) ?? new Uint8Array());
        },
        async move(from, to) {
            for (const [path, data] of [...files]) {
                if (path.startsWith(`${from}/`)) {
                    files.delete(path);
                    files.set(to + path.slice(from.length), data);
                }
            }
        },
        async remove(target) {
            for (const path of [...files.keys()]) {
                if (path === target || path.startsWith(`${target}/`)) {
                    files.delete(path);
                }
            }
        },
    };
}

/** Joins byte arrays into one. */
export function concatBytes(arrays: readonly Uint8Array[]): Uint8Array<ArrayBuffer> {
    const all = new Uint8Array(arrays.reduce((size, array) => size + array.length, 0));
    let offset = 0;
    for (const array of arrays) {
        all.set(array, offset);
        offset += array.length;
    }
    return all;
}

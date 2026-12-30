// How a string names a folder that may be on another machine: `C:\project @ Desktop`. Anything that
// takes a working folder can take one, and the user can type it.

/** A folder and the machine it is on (`undefined`: the one that runs the agent). */
export interface FolderRef {
    path: string;
    machine?: string;
}

/** Splits the name of a folder into its path and machine. */
export function parseFolder(folder: string): FolderRef {
    const match = /^(.*\S) @ ([^@\\/]+)$/.exec(folder.trim());
    return match ? { path: match[1], machine: match[2].trim() } : { path: folder.trim() };
}

/** Reverses `parseFolder`. */
export function formatFolder({ path, machine }: FolderRef): string {
    return machine ? `${path} @ ${machine}` : path;
}

/** Whether two names of folders mean the same one, apart from slashes (and case, on Windows). */
export function isSameFolder(a: string, b: string): boolean {
    return normalize(a) === normalize(b);
}

/** Whether `path`, relative to `folder` or absolute, stays inside it. */
export function isPathInside(folder: string, path: string): boolean {
    const slashed = path.replace(/\\/g, '/');
    if (/^[a-z]:(?!\/)/i.test(slashed)) {
        return false;
    }
    if (/^([a-z]:)?\//i.test(slashed)) {
        const root = normalize(parseFolder(folder).path);
        const full = normalize(path);
        return !!root && `${full}/`.startsWith(root.endsWith('/') ? root : `${root}/`)
            && !full.split('/').includes('..');
    }
    let depth = 0;
    return slashed.split('/').every(part => {
        depth += part === '..' ? -1 : part === '.' || !part ? 0 : 1;
        return depth >= 0;
    });
}

/** Makes a short name for `folder`, like `project` or `Desktop-project`, that isn't in `taken`. */
export function makeFolderName(folder: string, taken: readonly string[] = []): string {
    const { path, machine } = parseFolder(folder);
    const base = path.split(/[\\/]+/).findLast(part => part && !part.endsWith(':')) ?? 'folder';
    const name = machine ? `${machine}-${base}` : base;
    let unique = name;
    for (let i = 2; taken.includes(unique); i++) {
        unique = `${name}${i}`;
    }
    return unique;
}

function normalize(folder: string): string {
    const { path, machine } = parseFolder(folder);
    const slashed = path.replace(/\\/g, '/').replace(/(.)\/+$/, '$1');
    return formatFolder({ path: /^[a-z]:|^\/\//i.test(slashed) ? slashed.toLowerCase() : slashed, machine });
}

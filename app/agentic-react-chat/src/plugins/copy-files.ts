import type { FileStat, RemoteWorkspaceTransport } from './remote-workspace.js';

const CHUNK_BYTES = 1 << 20;
/** How many files are copied at once, as small files mostly wait for the other machine. */
const MAX_PARALLEL = 8;

/** A path in a folder, which may be on another machine (`parseFolder`). */
export interface CopyEnd {
    folder: string;
    path: string;
}

/** Copies the file or folder `from` to be `to`, in chunks that pass through this machine. Files that
 *  exist at `to` are replaced one by one, each once its copy is complete. */
export async function copyFiles(
    transport: Partial<RemoteWorkspaceTransport>, from: CopyEnd, to: CopyEnd, signal: AbortSignal,
): Promise<{ files: number; bytes: number }> {
    const { stat, listTree, readChunk, writeChunk } = transport;
    if (!stat || !listTree || !readChunk || !writeChunk) {
        throw new Error('This workspace can\'t copy files.');
    }
    const start = await stat(from.path, from.folder);
    if (!start) {
        throw new Error(`${from.path}: not found`);
    }
    const files = start.isFolder ? await listTree(from.path, from.folder) : [{ ...start, path: '' }];
    const queue = [...files];
    let bytes = 0;
    let failed = false;
    const results = await Promise.allSettled(Array.from({ length: MAX_PARALLEL }, async () => {
        for (let file = queue.shift(); file; file = queue.shift()) {
            const [source, target] = [from, to].map(end => (file?.path ? `${end.path}/${file.path}` : end.path));
            try {
                await copyFile(source, target, file);
            } catch (error) {
                failed = true;
                queue.length = 0;
                throw error;
            }
        }
    }));
    for (const result of results) {
        if (result.status === 'rejected') {
            throw result.reason;
        }
    }
    return { files: files.length, bytes };

    async function copyFile(source: string, target: string, file: FileStat): Promise<void> {
        const id = crypto.randomUUID();
        let completed = false;
        try {
            for (let offset = 0; !completed;) {
                checkCancelled();
                const length = Math.min(CHUNK_BYTES, file.size - offset);
                const data = await readChunk!(source, offset, length, from.folder);
                if (getDecodedLength(data) !== length) {
                    throw new Error(`${source}: changed while being copied.`);
                }
                checkCancelled();
                const finish = offset + length === file.size;
                if (finish && (await stat!(source, from.folder))?.size !== file.size) {
                    throw new Error(`${source}: changed while being copied.`);
                }
                checkCancelled();
                await writeChunk!(target, offset, data, { id, finish, mode: file.mode }, to.folder);
                offset += length;
                bytes += length;
                completed = finish;
            }
        } finally {
            if (!completed) {
                await writeChunk!(target, 0, '', { id, cancel: true }, to.folder);
            }
        }
    }

    function checkCancelled(): void {
        if (signal.aborted || failed) {
            throw new Error('Cancelled.');
        }
    }
}

function getDecodedLength(base64: string): number {
    return base64.length / 4 * 3 - (base64.endsWith('==') ? 2 : base64.endsWith('=') ? 1 : 0);
}

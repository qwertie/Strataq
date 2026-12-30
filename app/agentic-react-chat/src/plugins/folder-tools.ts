import { formatFolder, isSameFolder } from '../folder-ref.js';
import type { ToolCallResult, ToolDefinition } from '../types.js';
import { copyFiles } from './copy-files.js';
import type { RemoteWorkspaceOptions } from './remote-workspace.js';
import { findFolder, getMachine } from './run-tools.js';

/** Makes the tools for folders besides the working folder: `openFolder` and `closeFolder`, and `copy`
 *  if the transport supports it. */
export function makeFolderTools({ transport, machines }: RemoteWorkspaceOptions): ToolDefinition[] {
    const string = { type: 'string' };
    const tools: ToolDefinition[] = [{
        name: 'openFolder',
        description: 'Opens a folder outside the working folder, so that tools can use it by the name `shortcut`.',
        parameters: {
            type: 'object',
            properties: {
                folder: { type: 'string', description: 'Its absolute path.' },
                ...machines && {
                    machine: { type: 'string', description: 'Its machine, if not the working folder\'s.' },
                },
                shortcut: { type: 'string', description: 'A short name to call it by.' },
            },
            required: ['folder', 'shortcut'],
        },
        execute: (args, ctx) => tryTool(async () => {
            const path = String(args.folder ?? '').trim();
            const name = String(args.shortcut ?? '').trim();
            if (!name || !/^([a-z]:)?[\\/]/i.test(path)) {
                throw new Error('Give an absolute path and a shortcut.');
            }
            const folder = formatFolder({ path, machine: getMachine(args.machine, ctx, machines?.ownName) });
            const [working, ...opened] = ctx.folders;
            const taken = ctx.folders.find(item => item.name === name);
            if (taken && !isSameFolder(taken.folder, folder)) {
                throw new Error(`"${name}" is already the name of ${taken.folder}. Choose another.`);
            }
            if (transport?.stat && !(await transport.stat('.', folder))?.isFolder) {
                throw new Error(`There is no folder ${folder}.`);
            }
            if (!isSameFolder(working.folder, folder)) {
                ctx.setOpenFolders([...opened.filter(item => !isSameFolder(item.folder, folder)), { folder, name }]);
                return `Opened ${folder} as ${name}.`;
            }
            return `This is the working folder, ${working.name}.`;
        }),
    }, {
        name: 'closeFolder',
        description: 'Closes a folder that `openFolder` opened, once it is no longer needed.',
        parameters: { type: 'object', properties: { folder: string }, required: ['folder'] },
        execute: (args, ctx) => tryTool(async () => {
            const closed = findFolder(args.folder, '.', ctx);
            const [working, ...opened] = ctx.folders;
            if (closed.name === working.name) {
                throw new Error('The working folder stays open.');
            }
            ctx.setOpenFolders(opened.filter(item => item.name !== closed.name));
            return `Closed ${closed.name}.`;
        }),
    }];
    if (transport?.readChunk) {
        tools.push({
            name: 'copy',
            description: 'Copies a file, or a folder with all it holds, within or between open folders, also on '
                + 'different machines. `toPath` is what the copy will be called; files that exist there are replaced.',
            parameters: {
                type: 'object',
                properties: { fromFolder: string, fromPath: string, toFolder: string, toPath: string },
                required: ['fromFolder', 'fromPath', 'toFolder', 'toPath'],
            },
            execute: (args, ctx) => tryTool(async () => {
                const [fromPath, toPath] = [String(args.fromPath ?? '.'), String(args.toPath ?? '.')];
                const from = { path: fromPath, folder: findFolder(args.fromFolder, fromPath, ctx).folder };
                const to = { path: toPath, folder: findFolder(args.toFolder, toPath, ctx).folder };
                const { files, bytes } = await copyFiles(transport, from, to, ctx.signal);
                return `Copied ${files} file${files === 1 ? '' : 's'}, ${formatSize(bytes)}.`;
            }),
        });
    }
    return tools;
}

async function tryTool(action: () => Promise<string>): Promise<ToolCallResult> {
    try {
        return { ok: true, text: await action() };
    } catch (error) {
        return { ok: false, text: error instanceof Error ? error.message : String(error) };
    }
}

function formatSize(bytes: number): string {
    return bytes < 1000 ? `${bytes} bytes` : bytes < 1e6 ? `${(bytes / 1e3).toFixed(1)} KB`
        : bytes < 1e9 ? `${(bytes / 1e6).toFixed(1)} MB` : `${(bytes / 1e9).toFixed(1)} GB`;
}

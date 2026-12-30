import { formatFolder, isPathInside, isSameFolder, parseFolder } from '../folder-ref.js';
import type {
    OpenFolder, ToolCallResult, ToolDefinition, ToolExecutionContext, WorkspaceTools,
} from '../types.js';
import { applyEdit } from './workspace-helpers.js';

/** A language that the `run` tool runs code in. The tool takes the code in an argument named after
 *  the language (e.g. `js`), so a host can add one (e.g. `py`) next to a workspace's own. */
export interface RunLanguage {
    /** Describes the language and where its code runs, for the tool's schema. */
    description: string;
    /** Executes source code for one tool call. */
    run(code: string, options: RunCodeOptions, ctx: ToolExecutionContext): Promise<ToolCallResult>;
}

/** Options of one `run` call. */
export interface RunCodeOptions {
    /** Execution timeout in milliseconds; when omitted, the runner chooses its default. */
    timeoutMs?: number;
    /** The machine to run on (`parseFolder`), if there are several. */
    machine?: string;
}

/** Makes the `run` tool, which runs code in one of `languages`, keyed by the name of the argument
 *  that carries the code. With `machines`, code can run on another one that has an open folder. */
export function makeRunTool(
    languages: Readonly<Record<string, RunLanguage>>, machines?: { ownName: string },
): ToolDefinition {
    const names = Object.keys(languages);
    const usage = `Pass the code in exactly one of: ${names.join(', ')}.`;
    const properties: Record<string, unknown> = {};
    for (const name of names) {
        properties[name] = { type: 'string', description: languages[name].description };
    }
    if (machines) {
        const description = 'The machine to run on, if not the working folder\'s.';
        properties.machine = { type: 'string', description };
    }
    properties.timeout_ms = { type: 'number', description: 'Optional timeout in milliseconds.' };
    return {
        name: 'run',
        description: `Runs code. ${usage}`,
        parameters: { type: 'object', properties },
        async execute(args, ctx) {
            const given = names.filter(name => typeof args[name] === 'string');
            const code = given.length === 1 ? String(args[given[0]]) : '';
            if (!code.trim()) {
                return { ok: false, text: given.length === 1 ? 'The code is empty.' : usage };
            }
            const timeout = args.timeout_ms;
            const isTimeout = typeof timeout === 'number' && Number.isFinite(timeout) && timeout > 0;
            const machine = getMachine(args.machine, ctx, machines?.ownName);
            return languages[given[0]].run(code, { timeoutMs: isTimeout ? timeout : undefined, machine }, ctx);
        },
    };
}

/** Makes the `write` and `edit` tools, which change files in `workspace` with literal text. They
 *  take text in flat string arguments, which some models' tool-call formats send without escaping.
 *  With `hasFolders`, they also take the open folder that the path is in. */
export function makeFileTools(workspace: WorkspaceTools, hasFolders = false): ToolDefinition[] {
    const folder = hasFolders ? { folder: { type: 'string', description: 'The name of an open folder.' } } : {};
    const required = hasFolders ? ['folder', 'path'] : ['path'];
    return [
        {
            name: 'write',
            description: 'Creates or replaces the file `path` with `content`.',
            parameters: {
                type: 'object',
                properties: { ...folder, path: { type: 'string' }, content: { type: 'string' } },
                required: [...required, 'content'],
            },
            execute: (args, ctx) => changeFile(args, ctx, ['content'], path => ({
                content: String(args.content),
                done: `wrote ${path}`,
            })),
        },
        {
            name: 'edit',
            description: 'Replaces `old` with `new` in the file `path`. `old` must occur exactly once unless `all` '
                + 'is true.',
            parameters: {
                type: 'object',
                properties: {
                    ...folder,
                    path: { type: 'string' },
                    old: { type: 'string' },
                    new: { type: 'string' },
                    all: { type: 'boolean' },
                },
                required: [...required, 'old', 'new'],
            },
            execute: (args, ctx) => changeFile(args, ctx, ['old', 'new'], async (path, workingFolder) => {
                const file = (await workspace.readFiles([path], workingFolder))[path];
                if (!file || file.error) {
                    throw new Error(file?.error ?? 'not found');
                }
                if (file.encoding === 'base64') {
                    throw new Error('binary');
                }
                const edited = applyEdit(file.content, String(args.old), String(args.new), args.all === true);
                const count = `${edited.count} replacement${edited.count === 1 ? '' : 's'}`;
                return { content: edited.text, done: `edited ${path} (${count})` };
            }),
        },
    ];

    /** Writes `args.path` with the content that `change` gives, reporting `done` or the error. */
    async function changeFile(
        args: Record<string, unknown>,
        ctx: ToolExecutionContext,
        textArgs: readonly string[],
        change: (path: string, workingFolder?: string) => FileChange | Promise<FileChange>,
    ): Promise<ToolCallResult> {
        const path = typeof args.path === 'string' ? args.path : '';
        if (!path) {
            return { ok: false, text: 'A "path" is required.' };
        }
        const missing = textArgs.find(name => typeof args[name] !== 'string');
        if (missing) {
            return { ok: false, text: `A "${missing}" string is required.` };
        }
        try {
            const workingFolder = hasFolders ? findFolder(args.folder, path, ctx).folder : ctx.workingFolder;
            const { content, done } = await change(path, workingFolder);
            const written = (await workspace.writeFiles([{ path, content }], workingFolder))[path];
            if (written?.ok === false) {
                throw new Error(written.error ?? 'not written');
            }
            return { ok: true, text: done };
        } catch (error) {
            return { ok: false, text: `${path}: ${error instanceof Error ? error.message : String(error)}` };
        }
    }
}

/** Finds the open folder that an argument of a tool names, checking that `path` is in it. */
export function findFolder(given: unknown, path: string, ctx: ToolExecutionContext): OpenFolder {
    // By its path (and machine) too, as a model may prefer that
    const wanted = Array.isArray(given) ? formatFolder({ path: String(given[0]), machine: given[1] as string })
        : String(given ?? '');
    const found = ctx.folders.find(({ name, folder }) => name === wanted || isSameFolder(folder, wanted));
    if (!found) {
        throw new Error(`"${wanted}" is not an open folder. These are open: `
            + `${ctx.folders.map(({ name }) => name).join(', ')}. Open others with openFolder.`);
    }
    if (!isPathInside(found.folder, path)) {
        throw new Error(`outside the folder ${found.name}. Open the folder it is in with openFolder.`);
    }
    return found;
}

/** Gets the machine that an argument of a tool names, by default the working folder's (`undefined`:
 *  the one called `ownName`). */
export function getMachine(given: unknown, ctx: ToolExecutionContext, ownName?: string): string | undefined {
    const machine = typeof given === 'string' && given.trim() || parseFolder(ctx.workingFolder ?? '').machine;
    return machine === ownName ? undefined : machine;
}

/** New content for a file, and what to report once it's written. */
interface FileChange {
    content: string;
    done: string;
}

import { parseFolder } from '../folder-ref.js';
import type { RpcMethods } from '../rpc.js';
import type { RemoteScriptInput, RemoteScriptResult, RemoteWorkspaceTransport } from './remote-workspace.js';

/** The methods other than `runScript`, each with the index of its `workingFolder` argument. */
const PLAIN_METHODS = {
    listFiles: 1, readFiles: 1, writeFiles: 1, deleteFile: 1, searchWorkspace: 1, getBranch: 0,
    stat: 1, listTree: 1, readChunk: 3, writeChunk: 4,
} as const;
type PlainMethod = keyof typeof PLAIN_METHODS;

/** Calls a method on another computer (`RpcClient.call`). */
type Call = <T>(method: string, args?: readonly unknown[], signal?: AbortSignal) => Promise<T>;

/** Makes the methods, for `serveRpc`, through which a `makeRpcWorkspace` elsewhere uses `workspace`. */
export function getWorkspaceMethods(workspace: RemoteWorkspaceTransport): RpcMethods {
    const plain = getPlainMethods().map(name => [`workspace.${name}`, workspace[name]]);
    return {
        ...Object.fromEntries(plain) as RpcMethods,
        'workspace.runScript'(this: AbortSignal, input: RemoteScriptInput) {
            return workspace.runScript?.({ ...input, signal: this });
        },
    };
}

/** Makes the transport of a `makeRemoteWorkspacePlugin` whose folders are on another computer, which
 *  serves `getWorkspaceMethods`. */
export function makeRpcWorkspace(call: Call): RemoteWorkspaceTransport {
    return makeTransport(
        (name, args) => call(`workspace.${name}`, args),
        ({ signal, ...input }) => call<RemoteScriptResult>('workspace.runScript', [input], signal),
    );
}

/** Makes a transport that does each call with the workspace that `getWorkspace` gives for the
 *  machine of its working folder (`parseFolder`; `undefined` if the folder names none). */
export function makeRoutedWorkspace(
    getWorkspace: (machine: string | undefined) => RemoteWorkspaceTransport,
): RemoteWorkspaceTransport {
    return makeTransport(
        async (name, args) => {
            const index = PLAIN_METHODS[name];
            const { path, machine } = parseFolder(String(args[index] ?? ''));
            const method = getWorkspace(machine)[name] as (...given: unknown[]) => Promise<unknown>;
            return method(...args.slice(0, index), path || undefined);
        },
        async input => {
            const { path, machine } = parseFolder(input.workingFolder ?? '');
            const { runScript } = getWorkspace(machine);
            return runScript?.({ ...input, workingFolder: path || undefined })
                ?? { ok: false, error: 'Scripts can\'t run there.' };
        },
    );
}

function makeTransport(
    callPlain: (name: PlainMethod, args: unknown[]) => Promise<unknown>,
    runScript: NonNullable<RemoteWorkspaceTransport['runScript']>,
): RemoteWorkspaceTransport {
    const plain = Object.fromEntries(getPlainMethods().map(name => (
        [name, (...args: unknown[]) => callPlain(name, args)]
    ))) as Pick<RemoteWorkspaceTransport, PlainMethod>;
    return { ...plain, runScript };
}

function getPlainMethods(): PlainMethod[] {
    return Object.keys(PLAIN_METHODS) as PlainMethod[];
}

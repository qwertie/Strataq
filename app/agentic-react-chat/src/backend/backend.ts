import os from 'node:os';
import path from 'node:path';

import type { BackendMethods, OpenMethods } from '../core/backend-protocol.js';
import { LocalEngine, type LocalEngineOptions } from '../core/LocalEngine.js';
import { serveEngine, TERMINAL_CHANNEL } from '../core/serve-engine.js';
import { makeRemoteWorkspacePlugin } from '../plugins/remote-workspace.js';
import { getWorkspaceMethods, makeRoutedWorkspace } from '../plugins/rpc-workspace.js';
import { makeChannel, type RpcMethods } from '../rpc.js';
import type { MessageSocket } from '../socket.js';
import { makeFileStore } from '../store/file-store.js';
import { makeDevices } from './devices.js';
import { makeFileSettingsStorage } from './file-settings.js';
import { makeMachines, type Machines, type MachinesOptions } from './machines.js';
import { makeMirror, type Mirror } from './mirror.js';
import { makeNodeWorkspace } from './node-workspace.js';
import { makeTerminalHost, type TerminalHostOptions } from './terminal-host.js';

/** Options for `makeBackend`: those of its `LocalEngine`, and where things are. */
export interface BackendOptions extends LocalEngineOptions {
    /** Folder for the conversations (`conversations/`), settings (`settings.json`), paired devices
     *  (`devices.json`) and other machines (`machines.json`). Only one process should use it at a
     *  time. */
    dataDir: string;
    /** Working folder of conversations that name none. */
    defaultFolder: string;
    /** What this machine is called, also on others, so no two of them may share a name (default: its
     *  host name). */
    name?: string;
    terminals?: TerminalHostOptions;
    /** Opens a socket to another machine's backend (default: a `WebSocket`). */
    connectMachine?: MachinesOptions['connect'];
    /** Other methods to serve, for `RemoteEngine.call`. */
    methods?: RpcMethods;
}

/** Keeps conversations and runs their agents on this computer, for the apps that connect to it. */
export interface Backend {
    readonly engine: LocalEngine;
    /** The other machines whose backends this one can use. */
    readonly machines: Machines;
    /** Keeps copies of the conversations on other machines, if the user wants that. */
    readonly mirror: Mirror;
    /** Serves one connection of a `RemoteEngine` or another backend until it closes. The device at
     *  the other end must be paired (`makePairingCode`), unless `isTrusted`: then it can run any
     *  command on this computer, so trust only e.g. an app's own page on this computer. */
    serve(socket: MessageSocket, options?: { isTrusted?: boolean }): void;
    /** Makes a code that pairs one device, for the user to type there. */
    makePairingCode(): string;
    /** Stops the agents and ends the terminals. Close the sockets yourself. */
    close(): Promise<void>;
}

/** Makes a backend, whose agents can use the files of this computer through a workspace plugin,
 *  besides `options.plugins`. Accept WebSocket connections with any server (e.g. the `ws` package)
 *  and pass each to `serve`. */
export function makeBackend(options: BackendOptions): Backend {
    const {
        dataDir, defaultFolder, name = os.hostname(), terminals, connectMachine, methods, ...engineOptions
    } = options;
    const machines = makeMachines({
        file: path.join(dataDir, 'machines.json'), ownName: name, connect: connectMachine,
    });
    const ownWorkspace = makeNodeWorkspace({ defaultFolder });
    const workspace = makeRoutedWorkspace(machine => (
        machine === undefined || machine === name ? ownWorkspace : machines.getWorkspace(machine)));
    const engine = new LocalEngine({
        store: makeFileStore(path.join(dataDir, 'conversations')),
        settingsStorage: makeFileSettingsStorage(path.join(dataDir, 'settings.json')),
        ...engineOptions,
        plugins: [makeRemoteWorkspacePlugin({
            transport: workspace,
            machines: { ownName: name, list: () => machines.list().map(machine => machine.name) },
        }), ...options.plugins ?? []],
    });
    const mirror = makeMirror({ engine, machines, ownName: name, file: path.join(dataDir, 'mirror.json') });
    const terminalHost = makeTerminalHost({ cwd: defaultFolder, ...terminals });
    const devices = makeDevices(path.join(dataDir, 'devices.json'));
    /** The connections of paired devices, by device id. */
    const connections = new Map<string, Set<MessageSocket>>();
    const backendMethods: BackendMethods = {
        listDevices: () => devices.list(),
        makePairingCode: () => devices.makeCode(),
        async removeDevice(id) {
            await devices.remove(id);
            for (const socket of connections.get(id) ?? []) {
                socket.close();
            }
        },
        listMachines: () => machines.list(),
        addMachine: (...args) => machines.add(...args),
        removeMachine: machineName => machines.remove(machineName),
    };
    // Failures show in the apps that connect, as they wait for this too
    void engine.init().then(() => mirror.syncAll()).catch(() => undefined);
    return { engine, machines, mirror, serve, makePairingCode: () => devices.makeCode().code, close };

    function serve(socket: MessageSocket, { isTrusted = false }: { isTrusted?: boolean } = {}): void {
        let isAllowed = false;
        const openMethods: OpenMethods = {
            pair: async (code, deviceName) => ({ ...await devices.pair(code, deviceName), machine: name }),
            async signIn(token) {
                const id = devices.findByToken(token);
                if (id === undefined) {
                    throw new Error('This device is not paired with the backend (anymore).');
                }
                const sockets = connections.get(id) ?? new Set();
                connections.set(id, sockets.add(socket));
                socket.addEventListener('close', () => sockets.delete(socket));
                allow();
            },
        };
        serveEngine(engine, socket, {
            methods: {
                ...methods, ...getWorkspaceMethods(workspace), ...mirror.methods, ...backendMethods, ...openMethods,
            },
            isAllowed: method => isAllowed || Object.hasOwn(openMethods, method),
        });
        if (isTrusted) {
            allow();
        }

        function allow(): void {
            if (!isAllowed) {
                isAllowed = true;
                terminalHost.serve(makeChannel(socket, TERMINAL_CHANNEL));
                machines.relay(socket);
            }
        }
    }

    async function close(): Promise<void> {
        mirror.close();
        terminalHost.close();
        machines.close();
        await engine.dispose();
    }
}

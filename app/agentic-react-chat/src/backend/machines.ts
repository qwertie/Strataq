import { readFileSync } from 'node:fs';
import path from 'node:path';

import {
    getMachineChannel, parseMachineChannel, type MachineInfo, type OpenMethods, type PairingResult,
} from '../core/backend-protocol.js';
import { ENGINE_CHANNEL } from '../core/serve-engine.js';
import type { RemoteWorkspaceTransport } from '../plugins/remote-workspace.js';
import { makeRpcWorkspace } from '../plugins/rpc-workspace.js';
import { makeChannel, makeRpcClient, parseChannelMessage, type RpcClient } from '../rpc.js';
import { openWebSocket, type MessageSocket } from '../socket.js';
import { makeDiskFiles } from '../store/file-store.js';

/** The other machines whose backends a backend can use, as a paired device of theirs. */
export interface Machines {
    list(): MachineInfo[];
    /** Pairs with the backend at `url`. Its machine goes by its own name here. */
    add(url: string, code: string): Promise<void>;
    remove(name: string): Promise<void>;
    /** Gets what uses the files of the machine `name`, which is connected when needed. */
    getWorkspace(name: string): RemoteWorkspaceTransport;
    /** Calls a method of the machine's backend. */
    call<T = void>(name: string, method: string, args?: readonly unknown[], signal?: AbortSignal): Promise<T>;
    /** Lets the client at `socket` use the backends of the machines, over the channels
     *  `getMachineChannel(name)`. */
    relay(socket: MessageSocket): void;
    close(): void;
}

/** Options for `makeMachines`. */
export interface MachinesOptions {
    /** JSON file that keeps the machines, with the tokens that let this one use them. */
    file: string;
    /** What this machine is called on the others. */
    ownName: string;
    /** Opens a socket to a backend (default: a `WebSocket`, which Node has since version 22). */
    connect?(url: string): Promise<MessageSocket>;
}

interface StoredMachine {
    name: string;
    url: string;
    token: string;
}

interface Connection {
    socket: MessageSocket;
    client: RpcClient;
}

export function makeMachines(options: MachinesOptions): Machines {
    const { file, ownName, connect = url => openWebSocket(url, 'backend') } = options;
    const files = makeDiskFiles(path.dirname(file));
    let machines = load(file);
    const connections = new Map<string, Promise<Connection>>();
    const connected = new Set<string>();
    const relays = new Map<MessageSocket, Map<string, Promise<Connection>>>();
    return {
        list: () => machines.map(({ name, url }) => ({ name, url, isConnected: connected.has(name) })),
        async add(url, code) {
            const { socket, client } = await open(url);
            try {
                const args: Parameters<OpenMethods['pair']> = [code, ownName];
                const { token, machine: name } = await client.call<PairingResult>('pair', args);
                if (name === ownName) {
                    throw new Error(`Both machines are called ${name}. Start one of them with another name.`);
                }
                // Adding it again replaces its address and token
                machines = [...machines.filter(machine => machine.name !== name), { name, url, token }];
                disconnect(name);
                await save();
            } finally {
                socket.close();
            }
        },
        async remove(name) {
            machines = machines.filter(machine => machine.name !== name);
            disconnect(name);
            await save();
        },
        getWorkspace(name) {
            findMachine(name);
            return makeRpcWorkspace((...args) => call(name, ...args));
        },
        call,
        relay,
        close() {
            for (const name of machines.map(machine => machine.name)) {
                disconnect(name);
            }
        },
    };

    async function call<T>(name: string, method: string, args?: readonly unknown[], signal?: AbortSignal): Promise<T> {
        let connection = connections.get(name);
        if (!connection) {
            connection = signIn(name);
            connections.set(name, connection);
            const forget = () => {
                if (connections.get(name) === connection) {
                    connections.delete(name);
                    connected.delete(name);
                }
            };
            connection.then(({ socket }) => {
                connected.add(name);
                socket.addEventListener('close', forget);
            }, forget);
        }
        return (await connection).client.call<T>(method, args, signal);
    }

    function relay(socket: MessageSocket): void {
        const links = new Map<string, Promise<Connection>>();
        relays.set(socket, links);
        socket.addEventListener('message', ({ data }) => {
            const message = parseChannelMessage(data);
            const name = message && parseMachineChannel(message.channel);
            if (name === undefined) {
                return;
            }
            if (message?.isClosed) {
                end(name);
                return;
            }
            const link = links.get(name) ?? startLink(name);
            link.then(({ socket: far }) => far.send(String(message?.data))).catch(() => undefined);
        });
        socket.addEventListener('close', () => {
            [...links.keys()].forEach(end);
            relays.delete(socket);
        });

        /** Opens a connection to the machine `name` for the client alone. */
        function startLink(name: string): Promise<Connection> {
            const link = signIn(name);
            links.set(name, link);
            const channel = makeChannel(socket, getMachineChannel(name));
            const lose = () => {
                if (links.get(name) === link) {
                    links.delete(name);
                    channel.close();
                }
            };
            link.then(({ socket: far }) => {
                far.addEventListener('message', ({ data }) => {
                    if (links.get(name) === link) {
                        channel.send(String(data));
                    }
                });
                far.addEventListener('close', lose);
            }, lose);
            return link;
        }

        function end(name: string): void {
            links.get(name)?.then(({ socket: far }) => far.close()).catch(() => undefined);
            links.delete(name);
        }
    }

    async function signIn(name: string): Promise<Connection> {
        const { url, token } = findMachine(name);
        const connection = await open(url);
        try {
            await connection.client.call('signIn', [token]);
            return connection;
        } catch (error) {
            connection.socket.close();
            throw error;
        }
    }

    async function open(url: string): Promise<Connection> {
        const socket = await connect(url);
        return { socket, client: makeRpcClient(makeChannel(socket, ENGINE_CHANNEL), () => {}) };
    }

    function disconnect(name: string): void {
        for (const [socket, links] of relays) {
            const link = links.get(name);
            if (link) {
                links.delete(name);
                makeChannel(socket, getMachineChannel(name)).close();
                link.then(({ socket: far }) => far.close()).catch(() => undefined);
            }
        }
        connections.get(name)?.then(({ socket }) => socket.close()).catch(() => undefined);
        connections.delete(name);
        connected.delete(name);
    }

    function findMachine(name: string): StoredMachine {
        const machine = machines.find(item => item.name === name);
        if (!machine) {
            const names = machines.map(item => `"${item.name}"`).join(', ');
            throw new Error(`There is no machine "${name}" (the others are: ${names || 'none'}).`);
        }
        return machine;
    }

    function save(): Promise<void> {
        return files.write(path.basename(file), new TextEncoder().encode(JSON.stringify(machines, null, 2)));
    }
}

function load(file: string): StoredMachine[] {
    try {
        return JSON.parse(readFileSync(file, 'utf8')) as StoredMachine[];
    } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
            console.warn(`No other machine can be used, because ${file} can't be read.`, error);
        }
        return [];
    }
}

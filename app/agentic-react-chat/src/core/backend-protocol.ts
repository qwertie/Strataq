// What a backend serves besides its engine (`engine-protocol.ts`): who may use it, and the other
// machines that it is connected to.

const MACHINE_CHANNEL_PREFIX = 'machine:';

/** Methods that a backend serves to any connection. Until a device signed in, it can use nothing
 *  else, unless the app trusts the connection (`Backend.serve`). */
export interface OpenMethods {
    /** Pairs the calling device, called `name`, with a code from `makePairingCode`. */
    pair(code: string, name: string): Promise<PairingResult>;
    /** Lets the connection use everything. */
    signIn(token: string): Promise<void>;
}

/** Methods that a backend serves to signed-in and trusted connections. */
export interface BackendMethods {
    listDevices(): DeviceInfo[];
    makePairingCode(): PairingCode;
    /** Unpairs a device, ending its connections. */
    removeDevice(id: string): Promise<void>;
    listMachines(): MachineInfo[];
    /** Connects this backend to the one at `url`, as a paired device of that one. */
    addMachine(url: string, code: string): Promise<void>;
    removeMachine(name: string): Promise<void>;
}

/** A device that may use a backend. */
export interface DeviceInfo {
    id: string;
    name: string;
    pairedAt: number;
}

/** A code that pairs a device while it is valid. */
export interface PairingCode {
    code: string;
    expiresAt: number;
}

export interface PairingResult {
    /** The device's id at the backend. */
    id: string;
    /** What the device signs in with. */
    token: string;
    /** What the backend's machine is called. */
    machine: string;
}

/** Another machine whose backend this one can use. */
export interface MachineInfo {
    name: string;
    url: string;
    /** Whether it is connected now; it is connected when needed. */
    isConnected: boolean;
}

/** Gets the name of the channel (`makeChannel`) through which a backend passes on a connection to the
 *  backend of its machine `name`. */
export function getMachineChannel(name: string): string {
    return MACHINE_CHANNEL_PREFIX + name;
}

/** Gets the machine's name from what `getMachineChannel` returned, or `undefined` for other channels. */
export function parseMachineChannel(channel: string): string | undefined {
    return channel.startsWith(MACHINE_CHANNEL_PREFIX) ? channel.slice(MACHINE_CHANNEL_PREFIX.length) : undefined;
}

/** Gets the key of the setting that has the machine `name` keep copies of the conversations. */
export function getMirrorSetting(name: string): string {
    return `mirrorTo:${name}`;
}

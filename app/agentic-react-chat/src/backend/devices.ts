import { createHash, randomBytes, randomInt, timingSafeEqual } from 'node:crypto';
import { readFileSync } from 'node:fs';
import path from 'node:path';

import type { DeviceInfo, PairingCode, PairingResult } from '../core/backend-protocol.js';
import { makeDiskFiles } from '../store/file-store.js';

/** How long a pairing code works. */
const CODE_LIFETIME_MS = 5 * 60_000;
/** Wrong codes after which the right one stops working, so that it can't be guessed. */
const MAX_WRONG_CODES = 5;

/** The devices that may use a backend. The user pairs a device by typing a code there, which a
 *  device that may already use the backend shows. The device then gets a token to sign in with. */
export interface Devices {
    list(): DeviceInfo[];
    /** Makes a code that pairs one device, ending the previous code. */
    makeCode(): PairingCode;
    /** Pairs a device called `name` if `code` is right. */
    pair(code: string, name: string): Promise<Omit<PairingResult, 'machine'>>;
    /** Gets the id of the paired device that has `token`, or `undefined` if there is none. */
    findByToken(token: string): string | undefined;
    remove(id: string): Promise<void>;
}

interface StoredDevice extends DeviceInfo {
    /** The hash of its token, so that the file doesn't let anyone in. */
    tokenHash: string;
}

/** Makes the list of devices kept in the JSON file `file`. */
export function makeDevices(file: string): Devices {
    const files = makeDiskFiles(path.dirname(file));
    let devices = load(file);
    let current: (PairingCode & { wrongCount: number }) | undefined;
    return {
        list: () => devices.map(({ tokenHash: _secret, ...info }) => info),
        makeCode() {
            const code = String(randomInt(1e8)).padStart(8, '0');
            current = { code, expiresAt: Date.now() + CODE_LIFETIME_MS, wrongCount: 0 };
            return { code, expiresAt: current.expiresAt };
        },
        async pair(code, name) {
            if (!current || current.expiresAt < Date.now() || current.wrongCount >= MAX_WRONG_CODES) {
                throw new Error('There is no pairing code now. Make one on a device that is already connected.');
            }
            if (!isSame(hash(code.replace(/\D/g, '')), hash(current.code))) {
                current.wrongCount++;
                throw new Error('The pairing code is wrong.');
            }
            current = undefined;
            const token = randomBytes(32).toString('base64url');
            const id = randomBytes(8).toString('hex');
            devices = [...devices, { id, name, pairedAt: Date.now(), tokenHash: hash(token) }];
            await save();
            return { id, token };
        },
        findByToken(token) {
            const tokenHash = hash(token);
            return devices.find(device => isSame(device.tokenHash, tokenHash))?.id;
        },
        async remove(id) {
            devices = devices.filter(device => device.id !== id);
            await save();
        },
    };

    function save(): Promise<void> {
        return files.write(path.basename(file), new TextEncoder().encode(JSON.stringify(devices, null, 2)));
    }
}

function load(file: string): StoredDevice[] {
    try {
        return JSON.parse(readFileSync(file, 'utf8')) as StoredDevice[];
    } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
            console.warn(`No device can sign in, because ${file} can't be read.`, error);
        }
        return [];
    }
}

function hash(text: string): string {
    return createHash('sha256').update(text).digest('hex');
}

function isSame(a: string, b: string): boolean {
    return timingSafeEqual(Buffer.from(a), Buffer.from(b));
}

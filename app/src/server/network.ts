import { randomBytes } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { isIP } from 'node:net';
import os from 'node:os';
import path from 'node:path';

import { type NetworkExposure } from '../base/network.ts';

/** The command line's choices about use from other computers (main.ts). They win over the saved ones: `host` over
 *  everything, then `exposure`, then the saved choice, and `auto` when there is none. */
export interface NetworkOptions {
    /** Address to listen on (`--host`), which alone decides who can reach the server. */
    host?: string;
    /** `--network-exposed`: whether other computers may use the server. */
    exposure?: NetworkExposure;
    /** `--auto-expose`: makes `auto` mean yes. The "Strataq in browser" launchers pass it. */
    autoExpose?: boolean;
    /** Key that clients on other computers must send (`--api-key` or `STRATAQ_API_KEY`). Clients on this computer
     *  need none. Without it, the saved key is used (ServerSettings). */
    apiKey?: string;
}

/** The server's own settings, which the Connect section changes, saved in the user data folder's
 *  SERVER_SETTINGS_FILE_NAME. */
export interface ServerSettings {
    exposure?: NetworkExposure;
    /** Key that other computers send, made when the server is first exposed (createApiKey). */
    apiKey?: string;
    /** False if other computers may use the server without the key (trusted home networks); default true. */
    requireApiKey?: boolean;
}

/** Where the server listens and why. */
export interface ListenPlan {
    /** Address to listen on: `--host`'s, else 127.0.0.1 for this computer only or ALL_ADDRESSES. */
    host: string;
    /** True if other computers can reach that address. */
    exposed: boolean;
    /** The option that decided instead of the saved setting (`--host 0.0.0.0`); absent if none did. */
    fixedBy?: string;
}

/** Address that listens on all of the computer's IPv4 networks. */
const ALL_ADDRESSES = '0.0.0.0';

/** Decides where the server listens, by the precedence of NetworkOptions. */
export function planListening(options: NetworkOptions, saved: ServerSettings): ListenPlan {
    if (options.host)
        return { host: options.host, exposed: !isLoopback(options.host), fixedBy: `--host ${options.host}` };
    const exposure = options.exposure ?? saved.exposure ?? 'auto';
    const exposed = exposure === 'yes' || (exposure === 'auto' && !!options.autoExpose);
    return { host: exposed ? ALL_ADDRESSES : '127.0.0.1', exposed,
        fixedBy: options.exposure && `--network-exposed ${options.exposure}` };
}

/** Gets the key that clients on other computers must send: the command line's, else the saved one unless the reader
 *  turned the requirement off. Undefined if they need none. */
export function getRequiredKey(options: NetworkOptions, saved: ServerSettings): string | undefined {
    return options.apiKey ?? (saved.requireApiKey === false ? undefined : saved.apiKey);
}

/** Gets `saved` with a new random API key if other computers can reach the server as `plan` says and no key is
 *  set; otherwise `saved` itself. */
export function addApiKeyIfNeeded(plan: ListenPlan, options: NetworkOptions, saved: ServerSettings): ServerSettings {
    return plan.exposed && !options.apiKey && !saved.apiKey
        ? { ...saved, apiKey: randomBytes(24).toString('base64url') } : saved;
}

/** Reads the server settings file; a missing file gives no settings. */
export async function readServerSettings(file: string): Promise<ServerSettings> {
    try {
        return JSON.parse((await readFile(file, 'utf8')).replace(/^﻿/, '')) as ServerSettings;
    } catch (e) {
        if ((e as NodeJS.ErrnoException).code === 'ENOENT')
            return {};
        throw new Error(`${file} could not be read: ${(e as Error).message}`);
    }
}

/** Writes the server settings file. */
export async function saveServerSettings(file: string, settings: ServerSettings) {
    await mkdir(path.dirname(file), { recursive: true });
    await writeFile(file, `${JSON.stringify(settings, null, 4)}\n`);
}

/** Gets this computer's addresses that other computers on its networks can reach: IPv4, not loopback or
 *  self-assigned (169.254.x.x). */
export function findLanAddresses(): string[] {
    return Object.values(os.networkInterfaces()).flatMap(list => list ?? [])
        .filter(a => a.family === 'IPv4' && !a.internal && !a.address.startsWith('169.254.'))
        .map(a => a.address);
}

/** Tells whether a request came from this computer, by its address: a loopback one or one of the computer's own. */
export function isFromThisComputer(address = '') {
    const ip = address.replace(/^::ffff:/, '');
    return isLoopback(ip) || Object.values(os.networkInterfaces()).some(list => list?.some(a => a.address === ip));
}

/** Tells whether a request names the server as a page on this computer may: by `localhost` or an address. A web page
 *  of another site can make the browser send requests here under its own name by changing what its name points to
 *  (DNS rebinding); such requests carry that name. */
export function isAddressOrLocalhost(hostName: string) {
    return hostName === 'localhost' || isIP(hostName) !== 0;
}

/** Tells whether `address` is one that listens on all of the computer's networks: ALL_ADDRESSES, or its IPv6 kin. */
export function isAllAddresses(address: string) {
    return address === ALL_ADDRESSES || address === '::';
}

/** Tells whether `address` (an IP address or `localhost`) is this computer's own loopback address. */
export function isLoopback(address = '') {
    const ip = address.replace(/^::ffff:/, '');
    return address === 'localhost' || ip === '::1' || (isIP(ip) === 4 && ip.startsWith('127.'));
}

import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { AppServer } from '../src/server/app.ts';
import {
    addApiKeyIfNeeded, decideAccess, getRequiredKey, isAddressOrLocalhost, isLoopback, planListening,
    type ListenPlan, type RequestFacts
} from '../src/server/network.ts';
import { getFolders } from '../src/server/user-folders.ts';

describe('planListening', () => {
    it('lets --host decide alone', () => {
        expect(planListening({ host: '0.0.0.0', exposure: 'no' }, { exposure: 'no' }))
            .toEqual({ host: '0.0.0.0', exposed: true, fixedBy: '--host 0.0.0.0' });
        expect(planListening({ host: 'localhost', autoExpose: true }, { exposure: 'yes' }))
            .toEqual({ host: 'localhost', exposed: false, fixedBy: '--host localhost' });
    });

    it('does not treat a DNS name beginning with 127 as a loopback address', () => {
        expect(isLoopback('127.attacker.example')).toBe(false);
        expect(planListening({ host: '127.attacker.example' }, {})).toMatchObject({ exposed: true });
        expect(isLoopback('127.0.0.2')).toBe(true);
        expect(isLoopback('::ffff:127.0.0.1')).toBe(true);
    });

    it('lets --network-exposed win over the saved choice', () => {
        expect(planListening({ exposure: 'no', autoExpose: true }, { exposure: 'yes' }))
            .toEqual({ host: '127.0.0.1', exposed: false, fixedBy: '--network-exposed no' });
        expect(planListening({ exposure: 'yes' }, { exposure: 'no' }))
            .toEqual({ host: '0.0.0.0', exposed: true, fixedBy: '--network-exposed yes' });
    });

    it('follows the saved choice, and auto follows --auto-expose', () => {
        expect(planListening({ autoExpose: true }, { exposure: 'no' })).toMatchObject({ exposed: false });
        expect(planListening({}, { exposure: 'yes' })).toMatchObject({ host: '0.0.0.0', exposed: true });
        expect(planListening({}, {})).toEqual({ host: '127.0.0.1', exposed: false, fixedBy: undefined });
        expect(planListening({ autoExpose: true }, {})).toMatchObject({ host: '0.0.0.0', exposed: true });
        expect(planListening({ autoExpose: true }, { exposure: 'auto' })).toMatchObject({ exposed: true });
    });
});

describe('API keys', () => {
    const exposed: ListenPlan = { host: '0.0.0.0', exposed: true };

    it('makes a key once, when other computers can first reach the server', () => {
        expect(addApiKeyIfNeeded({ host: '127.0.0.1', exposed: false }, {}, {})).toEqual({});
        const made = addApiKeyIfNeeded(exposed, {}, { exposure: 'yes' });
        expect(made.apiKey).toMatch(/^[\w-]{32}$/);
        expect(made.exposure).toBe('yes');
        expect(addApiKeyIfNeeded(exposed, {}, made)).toBe(made);
        expect(addApiKeyIfNeeded(exposed, { apiKey: 'given' }, {})).toEqual({});
    });

    it('requires the command line key even when the saved setting says not to', () => {
        expect(getRequiredKey({ apiKey: 'given' }, { apiKey: 'saved', requireApiKey: false })).toBe('given');
        expect(getRequiredKey({}, { apiKey: 'saved' })).toBe('saved');
        expect(getRequiredKey({}, { apiKey: 'saved', requireApiKey: false })).toBeUndefined();
        expect(getRequiredKey({}, {})).toBeUndefined();
    });

    it('accepts only addresses and localhost as names from this computer', () => {
        for (const name of ['localhost', 'LOCALHOST', '127.0.0.1', '::1', '192.168.1.20'])
            expect(isAddressOrLocalhost(name)).toBe(true);
        for (const name of ['attacker.example', 'localhost.attacker.example', ''])
            expect(isAddressOrLocalhost(name)).toBe(false);
    });
});

describe('decideAccess', () => {
    const SITE = 'http://evil.example';
    /** Gets the refusal's status for a request (0: served) and whether it gets CORS headers. */
    const decide = (facts: Partial<RequestFacts>) => {
        const d = decideAccess({ method: 'POST', path: '/v1/chat/completions', host: '127.0.0.1:8080',
            fromThisComputer: true, ...facts });
        return [d.refusal?.status ?? 0, d.crossOrigin];
    };

    it('keeps the rules for programs and the own page: the key only from other computers', () => {
        for (const origin of [undefined, 'http://127.0.0.1:8080']) {
            expect(decide({ origin, requiredKey: 'k' })).toEqual([0, false]);
            expect(decide({ origin, requiredKey: 'k', fromThisComputer: false })).toEqual([401, false]);
            expect(decide({ origin, requiredKey: 'k', fromThisComputer: false, sentKey: 'k' })).toEqual([0, false]);
            expect(decide({ origin, fromThisComputer: false })).toEqual([0, false]);
            expect(decide({ origin, path: '/api/model-configs/a', method: 'PUT' })).toEqual([0, false]);
        }
        expect(decide({ origin: 'http://localhost:5173', host: 'localhost:5173', path: '/api/unload' }))
            .toEqual([0, false]);
    });

    it('needs the key from pages of other sites, even on this computer, and refuses them without one', () => {
        expect(decide({ origin: SITE })).toEqual([403, false]);
        expect(decide({ origin: SITE, requiredKey: 'k' })).toEqual([401, true]);
        expect(decide({ origin: SITE, requiredKey: 'k', sentKey: 'wrong' })).toEqual([401, true]);
        expect(decide({ origin: SITE, requiredKey: 'k', sentKey: 'k' })).toEqual([0, true]);
        // Another port or scheme is another site; so is a sandboxed page's "null"
        for (const origin of ['http://127.0.0.1:9999', 'https://127.0.0.1:8080', 'null'])
            expect(decide({ origin, requiredKey: 'k' })).toEqual([401, true]);
    });

    it('compares origins with case, default ports and bracketed IPv6 hosts', () => {
        expect(decide({ origin: 'http://LOCALHOST:8080', host: 'LOCALHOST:8080' })).toEqual([0, false]);
        expect(decide({ origin: 'http://127.0.0.1', host: '127.0.0.1:80' })).toEqual([0, false]);
        expect(decide({ origin: 'http://[::1]:8080', host: '[::1]:8080' })).toEqual([0, false]);
        expect(decide({ origin: 'http://[::1]:9999', host: '[::1]:8080' })).toEqual([403, false]);
        expect(decide({ origin: 'http://127.0.0.1:8080@evil.example' })).toEqual([403, false]);
    });

    it('answers preflights without the key, unless the server has none', () => {
        expect(decide({ origin: SITE, method: 'OPTIONS', requiredKey: 'k' })).toEqual([0, true]);
        expect(decide({ origin: SITE, method: 'OPTIONS', requiredKey: 'k', fromThisComputer: false }))
            .toEqual([0, true]);
        expect(decide({ origin: SITE, method: 'OPTIONS' })).toEqual([403, false]);
    });

    it('keeps the page API to the own page, for every method', () => {
        for (const method of ['GET', 'POST', 'OPTIONS'])
            expect(decide({ origin: SITE, method, path: '/api/network', requiredKey: 'k', sentKey: 'k' }))
                .toEqual([403, false]);
    });

    it('serves the page files to all, without CORS headers, and refuses other names from this computer', () => {
        expect(decide({ origin: SITE, method: 'GET', path: '/', fromThisComputer: false, requiredKey: 'k' }))
            .toEqual([0, false]);
        expect(decide({ host: 'evil.example:8080', method: 'GET', path: '/' })).toEqual([403, false]);
        expect(decide({ host: 'my-pc:8080', fromThisComputer: false })).toEqual([0, false]);
    });
});

describe('AppServer network settings', () => {
    let folder: string;
    let server: AppServer;
    let url: string;
    beforeEach(async () => {
        folder = await mkdtemp(path.join(tmpdir(), 'strataq-network-'));
        await writeFile(path.join(folder, 'server-settings.json'), '{"exposure": "no", "apiKey": "saved"}');
        server = new AppServer({ port: 0, autoExpose: true, folders: getFolders({ userData: folder, appData: path.join(folder, 'app-data') }),
            webRoot: folder });
        url = await server.listen();
    });
    afterEach(async () => {
        await rm(folder, { recursive: true, force: true });
    });

    it('stays on this computer when the saved setting says no, despite --auto-expose', async () => {
        expect(url).toMatch(/^http:\/\/127\.0\.0\.1:\d+$/);
        expect(await (await fetch(`${url}/api/network`)).json()).toMatchObject({
            exposure: 'no', autoExpose: true, exposed: false, addresses: [], requireApiKey: true, apiKey: 'saved',
            canChange: true,
        });
    });

    it('saves a change, keeping the other settings', async () => {
        const res = await fetch(`${url}/api/network`, { method: 'PUT', body: '{"requireApiKey": false}' });
        expect(await res.json()).toMatchObject({ exposure: 'no', requireApiKey: false, apiKey: 'saved' });
        expect(JSON.parse(await readFile(path.join(folder, 'server-settings.json'), 'utf8')))
            .toEqual({ exposure: 'no', apiKey: 'saved', requireApiKey: false });
        await expect(server.changeNetwork(JSON.parse('{"exposure": "always"}'))).rejects.toThrow('must be one of');
    });

    it('remembers declining downloads before the app data folder exists', async () => {
        const res = await fetch(`${url}/api/engines/setup/decline`, { method: 'POST' });
        expect(res.status).toBe(200);
        expect(await readFile(path.join(folder, 'app-data', 'engine-downloads-declined'), 'utf8')).toBe('');
    });

    it('lets pages of other sites use the APIs only with the key', async () => {
        const site = 'http://evil.example';
        const chat = (headers: Record<string, string>, method = 'POST') =>
            fetch(`${url}/v1/chat/completions`, { method, headers, body: method === 'POST' ? '{}' : undefined });
        const preflight = await chat({ Origin: site, 'Access-Control-Request-Method': 'POST',
            'Access-Control-Request-Headers': 'authorization,content-type,x-stainless-os' }, 'OPTIONS');
        expect(preflight.status).toBe(204);
        expect(preflight.headers.get('access-control-allow-origin')).toBe(site);
        expect(preflight.headers.get('access-control-allow-headers')).toContain('x-stainless-os');
        expect(preflight.headers.get('access-control-allow-credentials')).toBeNull();
        expect(preflight.headers.get('vary')).toBe('Origin');
        expect((await chat({ Origin: site })).status).toBe(401);
        // (503: no model is loaded)
        expect((await chat({ Origin: site, Authorization: 'Bearer saved' })).status).toBe(503);
        expect((await chat({})).status).toBe(503);
        expect((await fetch(`${url}/api/network`, { headers: { Origin: site } })).status).toBe(403);
        expect((await fetch(`${url}/api/network`, { headers: { Origin: url } })).status).toBe(200);
    });

    it('keeps the settings file out of the model configurations', async () => {
        await server.configs.save('a', {});
        expect((await server.configs.list()).map(e => e.name)).toEqual(['a']);
        await expect(server.configs.save('Server-Settings', {})).rejects.toThrow("server's own settings");
    });
});

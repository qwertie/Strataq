import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ENGINE_MANIFEST, type EngineSetupCheck } from '../src/base/engines.ts';
import { planEngineSetup } from '../src/downloads/engine-setup.ts';
import { AppServer } from '../src/server/app.ts';
import { getEngineFolders, getFolders } from '../src/server/user-folders.ts';

/** The kind of card that findCardKind finds. */
const card = vi.hoisted(() => ({ kind: 'hip' as 'cuda' | 'hip' | undefined }));

vi.mock('../src/downloads/engine-releases.ts', async importOriginal => ({
    ...await importOriginal<typeof import('../src/downloads/engine-releases.ts')>(),
    findCardKind: async () => card.kind,
}));

const RELEASES_URL = 'https://releases.example/list';
const NO_RELEASE = `No release of Strataq has engines for ${process.platform === 'win32' ? 'Windows' : 'Linux'} `
    + 'with an AMD card yet.';

describe('planEngineSetup and GET /api/engines/setup, when no engine can be downloaded', () => {
    const realFetch = globalThis.fetch;
    let folder: string;
    /** Answers the request for the list of releases, as GitHub would. */
    let answerReleases: () => Promise<Response>;
    beforeEach(async () => {
        folder = await mkdtemp(path.join(tmpdir(), 'strataq-engine-setup-'));
        card.kind = 'hip';
        answerReleases = async () => Response.json([]);
        process.env.STRATAQ_RELEASES_URL = RELEASES_URL;
        vi.stubGlobal('fetch', (url: string | URL, init?: RequestInit) =>
            String(url) === RELEASES_URL ? answerReleases() : realFetch(url, init));
    });
    afterEach(async () => {
        vi.useRealTimers();
        vi.unstubAllGlobals();
        delete process.env.STRATAQ_RELEASES_URL;
        await rm(folder, { recursive: true, force: true });
    });

    it('says when the computer has no NVIDIA or AMD card, unless an engine can start anyway', async () => {
        card.kind = undefined;
        expect(await plan()).toEqual({ libraries: [],
            problem: 'No NVIDIA or AMD graphics card was found. Strataq\'s engines need one of them.' });
        const engine = path.join(folder, 'engines', 'v2');
        await mkdir(engine, { recursive: true });
        await writeFile(path.join(engine, `strata-qwen4${process.platform === 'win32' ? '.exe' : ''}`), 'program');
        await writeFile(path.join(engine, ENGINE_MANIFEST), JSON.stringify({ release: 'v2', backend: 'hip' }));
        expect(await plan()).toEqual({ libraries: [] });
    });

    it('accepts a working engine of any family', async () => {
        const engine = path.join(folder, 'engines', 'v2');
        await mkdir(engine, { recursive: true });
        await writeFile(path.join(engine, `strata-ds41${process.platform === 'win32' ? '.exe' : ''}`), 'program');
        await writeFile(path.join(engine, ENGINE_MANIFEST), JSON.stringify({ release: 'v2', backend: 'hip' }));
        expect(await plan()).toEqual({ libraries: [] });
        card.kind = 'cuda';
        expect((await plan()).problem).toContain('NVIDIA');
    });

    it('says when no release has engines for this system and card', async () => {
        expect(await plan()).toEqual({ libraries: [], problem: NO_RELEASE });
    });

    it('says why GitHub could not be asked', async () => {
        answerReleases = async () => new Response('rate limited', { status: 403 });
        expect((await plan()).problem).toBe('Strataq could not look for engines on GitHub. GitHub\'s list of '
            + 'Strataq\'s releases could not be read (403).');
        vi.useFakeTimers();
        answerReleases = () => Promise.reject(new TypeError('fetch failed',
            { cause: new Error('getaddrinfo ENOTFOUND api.github.com') }));
        const planned = plan();
        await vi.runAllTimersAsync();
        expect((await planned).problem).toBe('Strataq could not look for engines on GitHub. GitHub\'s list of '
            + 'Strataq\'s releases could not be read: getaddrinfo ENOTFOUND api.github.com.');
    });

    it('retries an incomplete JSON response from GitHub', async () => {
        vi.useFakeTimers();
        let attempts = 0;
        answerReleases = async () => ++attempts === 1 ? new Response('[') : Response.json([]);
        const planned = plan();
        await vi.runAllTimersAsync();
        expect((await planned).problem).toBe(NO_RELEASE);
        expect(attempts).toBe(2);
    });

    it('is not ready, and says whether a checkout could build the engines instead', async () => {
        for (const checkout of [undefined, folder]) {
            const server = new AppServer({ host: '127.0.0.1', port: 0, webRoot: folder,
                folders: getFolders({ checkout, userData: folder, appData: path.join(folder, 'app-data') }) });
            const url = await server.listen();
            try {
                expect(await (await fetch(`${url}/api/engines/setup`)).json()).toEqual({ ready: false,
                    downloads: [], problem: NO_RELEASE, canBuild: !!checkout, declined: false } satisfies
                    EngineSetupCheck);
            } finally {
                await server.close();
            }
        }
    });

    /** Plans the setup of a computer with no engines. */
    function plan() {
        return planEngineSetup(getEngineFolders(getFolders({ appData: folder })));
    }
});

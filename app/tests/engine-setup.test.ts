import { copyFile, mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { APP_CONTRACT, describeEngineDownload, ENGINE_MANIFEST, type EngineManifest, type EngineSetupCheck,
    type GpuLibraries } from '../src/base/engines.ts';
import { getSetupDownloads, planEngineSetup } from '../src/downloads/engine-setup.ts';
import { AppServer } from '../src/server/app.ts';
import { getEngineFolders, getFolders } from '../src/server/user-folders.ts';

/** The kind of card that findCardKind finds. */
const card = vi.hoisted(() => ({ kind: 'hip' as 'cuda' | 'hip' | undefined }));

vi.mock('../src/downloads/engine-releases.ts', async importOriginal => ({
    ...await importOriginal<typeof import('../src/downloads/engine-releases.ts')>(),
    findCardKind: async () => card.kind,
}));

const RELEASES_URL = 'https://releases.example/list';
const MANIFEST_URL = 'https://releases.example/manifest.json';
const MIB = 2 ** 20;
const EXE = process.platform === 'win32' ? '.exe' : '';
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
            String(url).startsWith(`${RELEASES_URL}?`) ? answerReleases()
            : String(url) === MANIFEST_URL ? Promise.resolve(Response.json({ release: 'v1', backend: 'hip' }))
            : realFetch(url, init));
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
        await writePackage('strata-qwen4');
        expect(await plan()).toEqual({ libraries: [] });
    });

    it('accepts a working engine of any family', async () => {
        await writePackage('strata-ds41');
        expect(await plan()).toEqual({ libraries: [] });
        card.kind = 'cuda';
        expect((await plan()).problem).toContain('NVIDIA');
    });

    it('says when no release has engines for this system and card', async () => {
        expect(await plan()).toEqual({ libraries: [], problem: NO_RELEASE });
    });

    it('says when releases have engines for this system and card, but none that fit the app', async () => {
        const system = process.platform === 'win32' ? 'windows' : 'linux';
        const asset = (name: string, url: string) => ({ name, size: 1, browser_download_url: url });
        answerReleases = async () => Response.json([{ tag_name: 'v1', draft: false, prerelease: false, assets: [
            asset(`strataq-engines-v1-${system}-hip.zip`, 'https://releases.example/package.zip'),
            asset(`strataq-engines-v1-${system}-hip.json`, MANIFEST_URL)] }]);
        expect(await plan()).toEqual({ libraries: [], cause: 'no-fitting-release',
            problem: 'No release of Strataq has engines that fit this version of Strataq yet.' });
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

    it('asks again after "Not now" once the server starts again', async () => {
        const folders = getFolders({ userData: folder, appData: path.join(folder, 'app-data') });
        // An older Strataq remembered "Not now" in this file
        await mkdir(folders.appData, { recursive: true });
        await writeFile(path.join(folders.appData, 'engine-downloads-declined'), '');
        for (const run of [1, 2]) {
            const server = new AppServer({ host: '127.0.0.1', port: 0, webRoot: folder, folders });
            const url = await server.listen();
            const isDeclined = async () =>
                ((await (await fetch(`${url}/api/engines/setup`)).json()) as EngineSetupCheck).declined;
            try {
                expect(await isDeclined(), `run ${run}`).toBe(false);
                expect((await fetch(`${url}/api/engines/setup/decline`, { method: 'POST' })).status).toBe(200);
                expect(await isDeclined(), `run ${run}`).toBe(true);
            } finally {
                await server.close();
            }
        }
    });

    describe.runIf(process.platform === 'win32')('with a downloaded package that lacks AMD\'s libraries', () => {
        /** AMD's libraries of the package: files every card needs and files of one chip, which only the package's
         *  strataq-util can find on Windows. */
        const rocm: GpuLibraries = { vendor: 'rocm', version: '99.0', names: ['amdhip64_7.dll'], libDir: 'bin',
            chips: ['gfx1100', 'gfx1151'], archives: [{ url: 'https://rocm.example/core.whl', files: [
                { path: 'bin/amdhip64_7.dll', start: 0, length: 58 * MIB, method: 0, sha256: '0' },
                { path: 'bin/gfx1100.dat', start: 0, length: 20 * MIB, method: 0, sha256: '0', chips: ['gfx1100'] },
                { path: 'bin/gfx1151.dat', start: 0, length: 240 * MIB, method: 0, sha256: '0', chips: ['gfx1151'] },
            ] }] };

        it('offers the files every card needs, and says how much one chip\'s add', async () => {
            await writePackage('strata-qwen4', [rocm]);
            const planned = await plan();
            expect(planned.problem).toBeUndefined();
            const downloads = getSetupDownloads(planned, getEngineFolders(getFolders({ appData: folder })));
            expect(downloads).toEqual([{ title: 'AMD\'s ROCm 99.0 libraries', source: 'AMD', size: 58 * MIB,
                chipSizes: { min: 20 * MIB, max: 240 * MIB } }]);
            expect(downloads.map(describeEngineDownload)).toEqual(['AMD\'s ROCm 99.0 libraries (58 MiB, plus '
                + '20 MiB–240 MiB for your card\'s chip, from AMD)']);
        });

        it('says why, instead of offering the chip\'s files again, when the package\'s strataq-util cannot tell '
            + 'the chip', async () => {
            const engine = await writePackage('strata-qwen4', [rocm]);
            const common = path.join(getEngineFolders(getFolders({ appData: folder })).gpuLibraries, 'rocm-99.0',
                'bin', 'amdhip64_7.dll');
            await mkdir(path.dirname(common), { recursive: true });
            await writeFile(common, '');
            const util = path.join(engine, `strataq-util${EXE}`);
            expect(await plan()).toEqual({ libraries: [], cause: 'unknown-chip', problem: `${util} is missing.` });
            // A program that refuses the option, as one that fails would
            await copyFile(process.execPath, util);
            const planned = await plan();
            expect(planned).toMatchObject({ libraries: [], cause: 'unknown-chip' });
            expect(planned.problem).toMatch(/could not run: .*bad option: --list-devices\.$/);
            expect(planned.problem!.startsWith(`${util} could not run: `)).toBe(true);
        }, 30_000);
    });

    /** Plans the setup of the computer of the temporary folder. */
    function plan() {
        return planEngineSetup(getEngineFolders(getFolders({ appData: folder })));
    }

    /** Puts a downloaded AMD engine package that fits the app, with the engine program `program` and needing the
     *  GPU libraries `gpuLibraries`, in the temporary folder. Returns its folder. */
    async function writePackage(program: string, gpuLibraries?: GpuLibraries[]): Promise<string> {
        const engine = path.join(folder, 'engines', 'v2');
        await mkdir(engine, { recursive: true });
        await writeFile(path.join(engine, program + EXE), 'program');
        await writeFile(path.join(engine, ENGINE_MANIFEST), JSON.stringify({ release: 'v2', backend: 'hip',
            appContract: APP_CONTRACT, gpuLibraries } satisfies EngineManifest));
        return engine;
    }
});

// @vitest-environment jsdom
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterAll, afterEach, beforeAll, describe, expect, it, vi, type MockInstance } from 'vitest';

import { type DownloadsOverview } from '../src/base/downloads.ts';
import { type MemoryReport } from '../src/base/engine-types.ts';
import { type EngineCheck, type EngineSetupCheck } from '../src/base/engines.ts';
import { type RequestDetail, type ServerStatus } from '../src/base/monitor-types.ts';
import { type NetworkInfo } from '../src/base/network.ts';

/** Answers of a fake server with a loaded model, by API path. */
const STATUS: ServerStatus = {
    model: { config: 'iq3_s', modelName: 'qwen3.8', family: 'qwen', maxContext: 65536, info: { engine: '0.1.59' },
        caps: ['settings'] },
    active: [{ id: 'q2', path: '/v1/chat/completions', startedAt: Date.now(), state: 'reading', stream: true, read: 10,
        promptTokens: 40 }],
    apiBase: 'http://127.0.0.1:8080/v1', finishedDownloads: 0,
    stats: { seconds: 2, decode: { steps: 10, rows: 20, conversations: 10 } },
};
const MEMORY: MemoryReport = {
    memories: [{
        id: 'gpu0', name: 'Radeon', total: 64 * 2 ** 30, free: 8 * 2 ** 30, unified: true, setting: 50 * 2 ** 30,
        smallest: 2 ** 30, largest: 60 * 2 ** 30, uses: { weights: 10 * 2 ** 30, experts: 30 * 2 ** 30 }, blocks: [],
        extra: {} }],
    settings: { concurrent: 2, rows: 8, drafter: 'on', 'copy-back': 'auto', 'tokens-max': 401000,
        'draft-rule': 'typical', 'gpu-mib': 51200 },
    details: {}, conversations: [],
};
const DETAIL: RequestDetail = { ...STATUS.active[0], input: '{}', prompt: '<|im_start|>user\nHi', reasoning: '',
    output: 'Hello', toolCalls: [] };
/** A download whose file is the model that no model configuration names. */
const DOWNLOADS: DownloadsOverview = {
    catalog: { families: [{ id: 'Q', title: 'Qwen', arch: 'qwen4exp', about: 'A model.', addons: [
        { kind: 'drafter', title: 'Drafter', about: 'Drafts.', tensors: { repo: 'r', revision: 'abc', prefix: 'mtp.',
            file: 'd.safetensors', size: 5 * 2 ** 30 }, conversion: { size: 2 ** 29, about: 'Made smaller.' } }],
    packs: [{ id: 'Small', maker: 'ISTA-DASLab', memoryGB: 40, files: [] },
        { id: 'Large', maker: 'ISTA-DASLab', memoryGB: 60, files: [] }] }] },
    downloads: [{ id: 'd1', title: 'Qwen Large', folder: 'C:/models/Q/Large', status: 'done', totalBytes: 2 ** 30,
        doneBytes: 2 ** 30, modelFile: 'C:/models/Q/Large/Q-Large.gguf' }],
    modelsFolder: 'C:/models', ramGB: 68, graphicsGB: 69,
};
const NETWORK: NetworkInfo = { exposure: 'auto', autoExpose: true, exposed: true,
    addresses: ['http://192.168.1.20:8080'], requireApiKey: true, keyFromCommandLine: false, apiKey: 'k3y',
    canChange: true };
const ANSWERS: Record<string, unknown> = {
    '/api/status': STATUS,
    '/api/network': NETWORK,
    '/api/model-configs': { folder: 'C:/user-data', configs: [{ name: 'iq3_s', file: 'C:/user-data/iq3_s.json',
        config: { exe: 'strata-qwen4.exe', args: ['--pack', 'p/iq3_s', '--max-context', '65536', '--spec', '4'] } }],
        unconfigured: [DOWNLOADS.downloads[0].modelFile] },
    '/api/downloads': DOWNLOADS,
    '/api/memory': MEMORY,
    '/api/stats': [STATUS.stats, { seconds: 3, decode: { steps: 20, rows: 40, conversations: 22 } }],
    '/api/requests': [DETAIL],
    '/api/requests/q2': DETAIL,
    '/api/engine-settings': [
        { name: 'ds4-chunk-x', kind: 'switch', status: 'opt-in', live: false, doc: 'Turns the x path on.' },
        { name: 'rows', kind: 'int', status: 'default', live: true, doc: 'The catalog shows this one.' }],
};

describe('App', () => {
    const errors: unknown[] = [];
    /** The timers the pages started in the test, whose polls it may run (runPolls). */
    let timers: MockInstance<Window['setTimeout']>;
    beforeAll(() => {
        // (an answer that is a Response is sent as it is: a failure, say)
        vi.stubGlobal('fetch', async (url: string) => {
            const path = new URL(url, 'http://x').pathname;
            const answer = await ANSWERS[path];
            return answer instanceof Response ? answer
                : new Response(JSON.stringify(answer ?? {}), { status: path in ANSWERS ? 200 : 404 });
        });
        vi.stubGlobal('matchMedia', () => ({ matches: false }));
        vi.spyOn(console, 'error').mockImplementation((...args) => errors.push(args));
        timers = vi.spyOn(window, 'setTimeout');
    });
    afterAll(() => vi.unstubAllGlobals());
    /** The pages the test showed, which are removed after it, as the page's state (the open editor) is shared. */
    const shown: Root[] = [];
    afterEach(() => {
        act(() => shown.splice(0).forEach(r => r.unmount()));
        timers.mockClear();
    });

    it.each([['models', 'iq3_s'], ['download', 'Saved in C:/models/Q/Large'], ['chat', 'Ask qwen3.8'],
        ['monitor', 'Live settings'], ['api', 'Context in VRAM'],
        ['about', 'About Strataq']])('shows the %s tab', async (tab, expected) => {
        window.location.hash = tab;
        const root = await showApp();
        expect(root.textContent).toContain(expected);
        expect(errors).toEqual([]);
    });

    it.each(['models', 'monitor'])('shows and clears engine loading status on %s', async tab => {
        window.location.hash = tab;
        const text = 'Loading the experts in the background: 42%';
        ANSWERS['/api/status'] = { ...STATUS, model: { ...STATUS.model!, engineStatus: text } };
        try {
            const root = await showApp();
            expect(root.textContent).toContain(text);
            ANSWERS['/api/status'] = STATUS;
            await runPolls();
            expect(root.textContent).not.toContain(text);
        } finally {
            ANSWERS['/api/status'] = STATUS;
        }
    });

    it('shows the addresses and the API key for other computers', async () => {
        window.location.hash = 'models';
        const root = await showApp();
        expect(root.textContent).toContain('Let other computers on my network use Strataq');
        expect(root.querySelector('select')?.selectedOptions[0].textContent).toContain('(now yes)');
        expect(root.textContent).toContain('http://192.168.1.20:8080');
        expect(root.textContent).toContain('k3y');
        expect(errors).toEqual([]);
    });

    it('opens the model configuration editor with validation, more settings and the advanced settings', async () => {
        window.location.hash = 'models';
        const root = await showApp();
        const click = (text: string) => act(async () => [...document.querySelectorAll('button')]
            .find(b => b.textContent === text)!.click());
        await click('New model configuration');
        expect(document.body.textContent).toContain('Give the model configuration a name.');
        expect(document.body.textContent).toContain("Choose the model's file or folder.");
        expect(document.body.textContent).not.toContain('Model pack folder');
        expect(document.body.textContent).not.toContain('Browse…');
        await click('▸ More settings');
        expect(document.body.textContent).toContain('Rows per step');
        expect(document.body.textContent).toContain('Other engine arguments');
        await click('Advanced settings…');
        await act(() => new Promise(resolve => setTimeout(resolve, 20)));
        expect(document.body.textContent).toContain('Opt-in: off unless set (1)');
        expect(document.body.textContent).not.toContain('The catalog shows this one.');
        await click('▸ Opt-in: off unless set (1)');
        expect(document.querySelectorAll('[role="dialog"]')).toHaveLength(2);
        await act(async () => { window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })); });
        expect(document.querySelectorAll('[role="dialog"]')).toHaveLength(1);
        expect(document.body.textContent).toContain('New model configuration');
        expect(errors).toEqual([]);
    });

    it('locks the fields that only this computer may change on a page opened from another computer', async () => {
        window.location.hash = 'models';
        await withModelList({ fromOtherComputer: true }, async () => {
            await showApp();
            const button = (text: string) => [...document.querySelectorAll('button')].find(b => b.textContent === text)!;
            await act(async () => button('New model configuration').click());
            await act(async () => button('▸ More settings').click());
            const locks = [...document.querySelectorAll('fieldset.remote-lock')];
            expect(locks.map(f => (f as HTMLFieldSetElement).disabled)).toEqual([true, true, true]);
            expect(document.body.textContent?.split('Only the computer that runs Strataq can change these'))
                .toHaveLength(4);
            const field = (label: string) => [...document.querySelectorAll('label.field')]
                .find(l => l.querySelector('.field-label')?.textContent?.startsWith(label))!;
            for (const locked of ['Working folder', 'Rows per step', 'Library folders'])
                expect(field(locked).querySelector(':disabled')).not.toBeNull();
            for (const open of ['Model', 'GPUs', 'Temperature'])
                expect(field(open).querySelector(':disabled')).toBeNull();
            expect(button('Advanced settings…').matches(':disabled')).toBe(true);
        });
    });

    it.each([['Download', 'no model configuration and no downloaded model', { configs: [], unconfigured: [] }],
        ['Models', 'a model configuration', { unconfigured: [] }],
        ['Models', 'a downloaded model', { configs: [] }]])(
        'puts Download first, and opens on %s when the reader has %s', async (expected, _, change) => {
        forgetChosenTab();
        await withModelList(change, async () => {
            const root = await showApp();
            expect([...root.querySelectorAll('header [role="tab"]')].map(b => b.textContent))
                .toEqual(['Download', 'Models', 'Chat', 'Monitor', 'API Monitor', 'About']);
            expect(getSelectedTab(root)).toBe(expected);
            expect(window.location.hash).toBe('');
        });
        expect(errors).toEqual([]);
    });

    it('opens Models if the list of models cannot be read', async () => {
        forgetChosenTab();
        const list = ANSWERS['/api/model-configs'];
        delete ANSWERS['/api/model-configs'];
        try {
            const root = await showApp();
            expect(getSelectedTab(root)).toBe('Models');
            expect(window.location.hash).toBe('');
        } finally {
            ANSWERS['/api/model-configs'] = list;
        }
        expect(errors).toEqual([]);
    });

    it.each(['click', 'hash'])('keeps the tab chosen by %s before the model list arrived', async choice => {
        forgetChosenTab();
        let answer!: () => void;
        const list = new Promise(resolve => answer = () => resolve({ ...ANSWERS['/api/model-configs'] as object,
            configs: [], unconfigured: [] }));
        await withModelList(list, async () => {
            const root = await showApp();
            expect(getSelectedTab(root)).toBeUndefined();
            await act(async () => {
                if (choice === 'click')
                    [...root.querySelectorAll<HTMLElement>('header [role="tab"]')]
                        .find(b => b.textContent === 'About')!.click();
                else {
                    window.location.hash = 'about';
                    window.dispatchEvent(new HashChangeEvent('hashchange'));
                }
            });
            answer();
            await act(() => new Promise(resolve => setTimeout(resolve, 50)));
            expect(getSelectedTab(root)).toBe('About');
            expect(window.location.hash).toBe('#about');
        });
        expect(errors).toEqual([]);
    });

    it('recommends the larger pack that fits, and shows the installed size of a converted add-on', async () => {
        window.location.hash = 'download';
        const root = await showApp();
        const recommended = [...root.querySelectorAll('tr')].find(r => r.textContent?.includes('★ Recommended'));
        expect(recommended?.textContent).toContain('Large');
        expect(root.textContent).toContain('137 GB in all');
        expect(root.textContent).toContain('Drafter (5.0 GiB download, 512 MiB installed)');
        expect(errors).toEqual([]);
    });

    it('says on the Download tab why no engine can be downloaded, and looks again on request', async () => {
        window.location.hash = 'download';
        const check = (problem: string | undefined, canBuild: boolean): EngineSetupCheck =>
            ({ ready: !problem, downloads: [], problem, canBuild });
        ANSWERS['/api/status'] = { ...STATUS, model: undefined };
        const notice = 'An engine is required to run AI models, but no engines were found to download online.';
        try {
            for (const canBuild of [false, true]) {
                ANSWERS['/api/engines/setup'] = check('No release of Strataq has engines for Windows with an AMD '
                    + 'card yet.', canBuild);
                const root = await showApp();
                expect(root.textContent).toContain(notice);
                expect(root.textContent).toContain('No release of Strataq has engines for Windows with an AMD card');
                expect(root.textContent?.includes('Build-engine.cmd')).toBe(canBuild);
                expect(document.querySelector('[role="dialog"]')).toBeNull();
                ANSWERS['/api/engines/setup'] = check(undefined, canBuild);
                if (canBuild) {
                    await act(async () => [...root.querySelectorAll('button')]
                        .find(b => b.textContent === 'Look again')!.click());
                } else {
                    await finishDownload();
                }
                expect(root.textContent).not.toContain(notice);
            }
        } finally {
            delete ANSWERS['/api/engines/setup'];
            ANSWERS['/api/status'] = STATUS;
        }
        expect(errors).toEqual([]);
    });

    it('forgets the error of a load that lacked its engine when a download finishes', async () => {
        window.location.hash = 'models';
        const missing = 'The engine for Qwen3.8 and Qwen4 (strata-qwen4) is not on this computer yet.';
        ANSWERS['/api/status'] = { ...STATUS, model: undefined };
        ANSWERS['/api/model-configs/iq3_s/load'] =
            new Response(JSON.stringify({ error: { message: missing } }), { status: 500 });
        try {
            const root = await showApp();
            await act(async () => findRow(root, 'iq3_s').querySelector('td')!.click());
            ANSWERS['/api/status'] = { ...STATUS, model: undefined,
                modelError: `The model could not be loaded: ${missing}` };
            await act(async () => findButton('Load model').click());
            expect(root.querySelector('.error-box')?.textContent).toBe(missing);
            // (the server forgets its error too)
            await finishDownload({ modelError: undefined });
            expect(root.textContent).not.toContain(missing);
        } finally {
            delete ANSWERS['/api/model-configs/iq3_s/load'];
            ANSWERS['/api/status'] = STATUS;
        }
        expect(errors).toEqual([]);
    });

    it('looks for the engine again in the model configuration editor when a download finishes', async () => {
        window.location.hash = 'models';
        const missing = 'strata-qwen4, the engine for Qwen3.8 and Qwen4, is not on this computer yet.';
        const exe = 'C:/engines/strata-qwen4.exe';
        ANSWERS['/api/engines/check'] = { builds: {}, canBuild: false } satisfies EngineCheck;
        await withModelList({ configs: [{ name: 'q4', file: 'C:/user-data/q4.json',
            config: { arch: 'qwen4exp', model: DOWNLOADS.downloads[0].modelFile } }] }, async () => {
            try {
                const root = await showApp();
                await act(async () => findRow(root, 'q4').querySelector('td')!.click());
                await act(async () => findButton('Edit').click());
                expect(document.body.textContent).toContain(missing);
                ANSWERS['/api/engines/download'] = { title: 'AMD engines' };
                await act(async () => findButton('Download it').click());
                expect(document.body.textContent).toContain('Downloading AMD engines');
                ANSWERS['/api/engines/check'] = { builds: { 'strata-qwen4': { exe, builtAt: 0, libDirs: [] } },
                    canBuild: false } satisfies EngineCheck;
                await finishDownload();
                expect(document.body.textContent).not.toContain(missing);
                expect(document.body.textContent).toContain(exe);
                expect(document.body.textContent).not.toContain('Downloading AMD engines');
            } finally {
                delete ANSWERS['/api/engines/download'];
                delete ANSWERS['/api/engines/check'];
                ANSWERS['/api/status'] = STATUS;
            }
        });
        expect(errors).toEqual([]);
    });

    it('adds newly downloaded models to the Models tab without reopening it', async () => {
        window.location.hash = 'models';
        await withModelList({ unconfigured: [] }, async () => {
            const root = await showApp();
            const file = 'C:/models/new-model.gguf';
            expect(root.textContent).not.toContain('new-model.gguf');
            ANSWERS['/api/model-configs'] = { configs: [], unconfigured: [file] };
            try {
                await finishDownload();
                expect(root.textContent).toContain('new-model.gguf');
            } finally {
                ANSWERS['/api/status'] = STATUS;
            }
        });
        expect(errors).toEqual([]);
    });

    it('hides the missing-engine notice while a model is loaded', async () => {
        window.location.hash = 'download';
        ANSWERS['/api/engines/setup'] = { ready: false, downloads: [], canBuild: false,
            problem: 'No release has engines.' } satisfies EngineSetupCheck;
        try {
            const root = await showApp();
            expect(root.textContent).not.toContain('no engines were found to download online');
        } finally {
            delete ANSWERS['/api/engines/setup'];
        }
    });

    it("lists a downloaded model without a model configuration, and starts a new one for it", async () => {
        window.location.hash = 'models';
        const root = await showApp();
        const row = [...root.querySelectorAll('tr')].find(r => r.textContent === 'Q-Large.gguf');
        expect(row).toBeDefined();
        await act(async () => row!.querySelectorAll('td')[1].click());
        const button = (text: string) => [...root.querySelectorAll('button')].find(b => b.textContent === text)!;
        expect(button('Edit').disabled).toBe(true);
        await act(async () => button('New model configuration').click());
        expect(document.body.textContent).not.toContain("Choose the model's file or folder.");
        expect([...document.querySelectorAll('input')].some(i => i.value === 'C:/models/Q/Large/Q-Large.gguf'))
            .toBe(true);
        expect(errors).toEqual([]);
    });

    it("draws an APU's bar over its dedicated and shared memory", async () => {
        const { MemoryBars } = await import('../src/ui/tabs/monitor/MemoryBars.tsx');
        const root = document.createElement('div');
        const apu = { ...MEMORY, memories: [{ ...MEMORY.memories[0], shared: 44 * 2 ** 30 }] };
        await act(async () => createRoot(root).render(<MemoryBars report={apu} onChange={async () => apu}/>));
        expect(root.textContent).toContain('64.0 GiB + 44.0 GiB shared · 8.0 GiB free');
        const widths = [...root.querySelectorAll<HTMLElement>('.memory-segment')].map(e => parseFloat(e.style.width));
        expect(widths.reduce((a, b) => a + b, 0)).toBeCloseTo(100 * (108 - 8) / 108);
    });

    it('resizes pools using canonical names and preserves the other cards in report order', async () => {
        const { MemoryBars } = await import('../src/ui/tabs/monitor/MemoryBars.tsx');
        const root = document.createElement('div');
        const memory = MEMORY.memories[0];
        const report: MemoryReport = { ...MEMORY,
            settings: { ...MEMORY.settings, 'gpu-mib': '51200,40960' },
            memories: [memory, { ...memory, id: 'gpu2', setting: 40 * 2 ** 30 },
                { ...memory, id: 'ram' }, { ...memory, id: 'ssd', pausedBudget: 50 * 2 ** 30 }] };
        const onChange = vi.fn(async () => report);
        await act(async () => createRoot(root).render(<MemoryBars report={report} onChange={onChange}/>));
        const dividers = root.querySelectorAll('.memory-divider');
        for (const [index, expected] of [
            [1, { 'gpu-mib': '51200,41216' }],
            [2, { 'ram-mib': 51456 }],
            [3, { 'ssd-pause-mib': 51456 }],
        ] as const) {
            await act(async () => dividers[index].dispatchEvent(new KeyboardEvent('keydown',
                { key: 'ArrowRight', bubbles: true })));
            await act(async () => dividers[index].dispatchEvent(new KeyboardEvent('keydown',
                { key: 'Enter', bubbles: true })));
            expect(onChange).toHaveBeenLastCalledWith(expected);
        }
    });

    /** Runs `test` while the server answers `/api/model-configs` with `change` applied to the usual list, or with
     *  the promise `change` resolves to. */
    async function withModelList(change: object, test: () => Promise<void>) {
        const list = ANSWERS['/api/model-configs'] as object;
        ANSWERS['/api/model-configs'] = change instanceof Promise ? change : { ...list, ...change };
        try {
            await test();
        } finally {
            ANSWERS['/api/model-configs'] = list;
        }
    }

    /** Makes the server report one more finished download, with `change` to the rest of its status, and runs the
     *  pages' polls of the status as if a second had passed. */
    async function finishDownload(change: Partial<ServerStatus> = {}) {
        const status = ANSWERS['/api/status'] as ServerStatus;
        ANSWERS['/api/status'] = { ...status, ...change, finishedDownloads: status.finishedDownloads + 1 };
        await runPolls();
    }

    /** Runs the pages' status polls as if a second had passed. */
    async function runPolls() {
        await act(async () => {
            for (const [run] of timers.mock.calls.filter(([, delay]) => delay === 1000)) {
                if (typeof run === 'function')
                    await run();
            }
        });
        await act(() => new Promise(resolve => setTimeout(resolve, 50)));
    }

    function findRow(root: HTMLElement, name: string) {
        return [...root.querySelectorAll('tr')].find(r => r.querySelector('td')?.textContent === name)!;
    }

    function findButton(text: string) {
        return [...document.querySelectorAll('button')].find(b => b.textContent === text)!;
    }

    /** Forgets the tab that an earlier test chose, as on a page opened without one. */
    function forgetChosenTab() {
        history.replaceState(null, '', window.location.pathname);
        window.dispatchEvent(new HashChangeEvent('hashchange'));
    }

    function getSelectedTab(root: HTMLElement) {
        return root.querySelector('header [role="tab"][aria-selected="true"]')?.textContent;
    }

    /** Shows the page in a new element, waiting for its first answers. The page is removed after the test. */
    async function showApp() {
        const { App } = await import('../src/ui/App.tsx');
        const root = document.createElement('div');
        document.body.append(root);
        const reactRoot = createRoot(root);
        shown.push(reactRoot);
        await act(async () => reactRoot.render(<App/>));
        await act(() => new Promise(resolve => setTimeout(resolve, 50)));
        return root;
    }
});

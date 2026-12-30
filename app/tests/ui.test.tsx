// @vitest-environment jsdom
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
import { ArcViewModel } from 'agentic-react-chat';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterAll, afterEach, beforeAll, describe, expect, it, vi, type MockInstance } from 'vitest';

import { type DownloadsOverview } from '../src/base/downloads.ts';
import { type EngineStatus, type MemoryReport } from '../src/base/engine-types.ts';
import { describeUnsupportedTypes } from '../src/base/engine-tensor-types.ts';
import { type EngineCheck, type EngineSetupCheck } from '../src/base/engines.ts';
import { type RequestDetail, type ServerStatus, type StatusFeedEvent } from '../src/base/monitor-types.ts';
import { type NetworkInfo } from '../src/base/network.ts';
import { defaultPage$ } from '../src/ui/data/navigation.ts';

/** Answers of a fake server with a loaded model, by API path. */
const ENGINE = makeEngineStatus(3, 20, 22);
const STATUS: ServerStatus = {
    model: { config: 'iq3_s', modelName: 'qwen3.8', family: 'qwen', maxContext: 65536, info: { engine: '0.1.59' },
        engine: ENGINE },
    active: [{ id: 'q2', path: '/v1/chat/completions', startedAt: Date.now(), state: 'reading', stream: true, read: 10,
        promptTokens: 40 }],
    apiBase: 'http://127.0.0.1:8080/v1', finishedDownloads: 0,
};
const MEMORY: MemoryReport = {
    memories: [{
        id: 'gpu0', name: 'Radeon', total: 64 * 2 ** 30, free: 8 * 2 ** 30, unified: true, setting: 50 * 2 ** 30,
        smallest: 2 ** 30, largest: 60 * 2 ** 30, uses: { weights: 10 * 2 ** 30, experts: 30 * 2 ** 30 }, blocks: [],
        extra: {} }],
    settings: { concurrent: 2, rows: 8, drafter: 'on', 'copy-back': 'auto', 'tokens-max': 401000,
        'draft-rule': 'typical', 'gpu-mib': 51200 },
    details: {}, conversations: [], expertFill: { loaded: true, pending: 0 },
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
    '/api/hardware': { readings: [{ seconds: 1, gpus: [{ device: 0, name: 'Radeon', load: 37, temperature: 61 }],
        cpu: 12 }] },
    '/api/requests': [DETAIL],
    '/api/requests/q2': DETAIL,
    '/api/engine-settings': [
        { name: 'ds4-chunk-x', kind: 'switch', status: 'opt-in', live: false, doc: 'Turns the x path on.' },
        { name: 'rows', kind: 'int', status: 'default', live: true, doc: 'The catalog shows this one.',
            default: '8' }],
};

describe('App', () => {
    const errors: unknown[] = [];
    /** The status feeds the pages hold open; each new one starts with the answer of /api/status. */
    const feeds = new Set<ReadableStreamDefaultController<Uint8Array>>();
    /** The timers the pages started in the test, whose polls it may run (runPolls). */
    let timers: MockInstance<Window['setTimeout']>;
    beforeAll(() => {
        // (an answer that is a Response is sent as it is: a failure, say)
        vi.stubGlobal('fetch', async (url: string, options?: RequestInit) => {
            const path = new URL(url, 'http://x').pathname;
            if (path === '/api/events')
                return openFeed(options!.signal!);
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

    it.each([['models', 'iq3_s'], ['get-models', 'Saved in C:/models/Q/Large'],
        ['chat', 'Ask qwen3.8'], ['activity', '10 of 40 tokens'], ['activity', '61 °C'],
        ['activity', 'Conversations in memory'], ['tuning', 'Live settings'], ['connect', 'Anthropic API'],
        ['preferences', 'About Strataq']])('shows the %s page', async (page, expected) => {
        window.location.hash = page;
        const root = await showApp();
        expect(root.textContent).toContain(expected);
        expect(errors).toEqual([]);
    });

    it('tells on every page what the engine does, as the server reports it', async () => {
        window.location.hash = 'connect';
        const root = await showApp();
        const bar = root.querySelector('.engine-bar')!;
        const show = async (change: Partial<ServerStatus>) => {
            ANSWERS['/api/status'] = { ...STATUS, ...change };
            await pushStatus();
            return bar.textContent;
        };
        try {
            expect(bar.textContent).toContain('Reading the prompt 10 of 40 tokens');
            expect(bar.querySelector('[role="progressbar"]')!.getAttribute('aria-valuenow')).toBe('25');
            expect(await show({ active: [], model: { ...STATUS.model!,
                engine: { ...ENGINE, doing: 'Loading the experts in the background: 42%' } } }))
                .toContain('Loading the experts in the background: 42%');
            expect(bar.querySelector('[role="progressbar"]')!.getAttribute('aria-valuenow')).toBe('42');
            expect(await show({ active: [] })).toContain('Ready');
            expect(bar.querySelector('[role="progressbar"]')).toBeNull();
            expect(await show({ active: [], model: undefined })).toContain('No model is loaded');
        } finally {
            ANSWERS['/api/status'] = STATUS;
        }
    });

    it('stops the request in progress and cancels a load from the engine bar', async () => {
        window.location.hash = 'models';
        const root = await showApp();
        const fetchAnswer = vi.spyOn(globalThis, 'fetch');
        const bar = root.querySelector('.engine-bar')!;
        const click = (text: string) => act(async () => [...bar.querySelectorAll('button')]
            .find(b => b.textContent === text)!.click());
        try {
            await click('Stop');
            expect(fetchAnswer).toHaveBeenLastCalledWith('/api/requests/q2/cancel', expect.anything());
            ANSWERS['/api/status'] = { ...STATUS, model: undefined, active: [], loading: 'iq3_s' };
            await pushStatus();
            await click('Cancel');
            expect(fetchAnswer).toHaveBeenLastCalledWith('/api/unload', expect.anything());
        } finally {
            fetchAnswer.mockRestore();
            ANSWERS['/api/status'] = STATUS;
        }
    });

    it('keeps a chat request alive through status updates and page changes', async () => {
        window.location.hash = 'models';
        const init = vi.spyOn(ArcViewModel.prototype, 'init');
        const originalFetch = globalThis.fetch;
        let onStarted!: (signal: AbortSignal) => void;
        const started = new Promise<AbortSignal>(resolve => { onStarted = resolve; });
        let stream!: ReadableStreamDefaultController<Uint8Array>;
        const encoder = new TextEncoder();
        const fetch = vi.spyOn(globalThis, 'fetch').mockImplementation(async (url, options) => {
            if (new URL(String(url), 'http://x').pathname !== '/v1/chat/completions')
                return originalFetch(url, options);
            if (!options?.signal) // the title request, which can't be cancelled
                return new Response('data: [DONE]\n\n');
            onStarted(options.signal);
            return new Response(new ReadableStream<Uint8Array>({ start(controller) { stream = controller; } }));
        });
        let generation: Promise<void> | undefined;
        try {
            const root = await showApp();
            expect(init).not.toHaveBeenCalled();
            await openPage(root, 'Chat');
            const vm = init.mock.instances.at(-1) as ArcViewModel;
            const initializations = init.mock.calls.length;
            await act(async () => {
                generation = vm.active!.send('Tell me about turtles.');
                await started;
            });
            const signal = await started;
            await pushStatus();
            expect(signal.aborted).toBe(false);
            await openPage(root, 'Activity');
            expect(getShownPage(root)).toBe('Activity');
            expect(root.querySelector('[hidden] .arc-shell')).not.toBeNull();
            expect(signal.aborted).toBe(false);
            await act(async () => {
                stream.enqueue(encoder.encode('data: {"choices":[{"delta":{"content":"Turtles have shells."}}]}\n\n'
                    + 'data: [DONE]\n\n'));
                stream.close();
                await generation;
            });
            await openPage(root, 'Chat');
            expect(root.textContent).toContain('Turtles have shells.');
            expect(init).toHaveBeenCalledTimes(initializations);
        } finally {
            if (stream) {
                try { stream.close(); } catch { /* already closed */ }
            }
            await act(async () => { await generation; });
            fetch.mockRestore();
            init.mockRestore();
        }
    });

    it('never opens the chat database of Strataq 0.3.0, which the chat library would empty', async () => {
        const open = vi.fn(() => ({})); // (a request that never finishes)
        Object.assign(globalThis, { indexedDB: { open } });
        try {
            await openPage(await showApp(), 'Chat');
            expect(open).toHaveBeenCalledWith('strataq-chat', expect.anything());
            expect(open).not.toHaveBeenCalledWith('agentic-react-chat', expect.anything());
        } finally {
            Reflect.deleteProperty(globalThis, 'indexedDB');
        }
    });

    it('shows the addresses and the API key for other computers', async () => {
        window.location.hash = 'connect';
        const root = await showApp();
        expect(root.textContent).toContain('Let other computers on my network use Strataq');
        expect(root.querySelector<HTMLSelectElement>('.page select')?.selectedOptions[0].textContent)
            .toContain('(now yes)');
        expect(root.textContent).toContain('http://192.168.1.20:8080');
        expect(root.textContent).toContain('k3y');
        expect(errors).toEqual([]);
    });

    it('opens the model configuration editor with validation, and the settings on its tabs', async () => {
        window.location.hash = 'models';
        await showApp();
        const click = (text: string) => act(async () => findButton(text).click());
        await click('Add a model file…');
        expect(document.body.textContent).toContain('Give the model configuration a name.');
        expect(document.body.textContent).toContain("Choose the model's file or folder.");
        expect(document.body.textContent).not.toContain('Model pack folder');
        expect(document.body.textContent).not.toContain('Browse…');
        await click('Performance');
        expect(document.body.textContent).toContain('Rows per step');
        expect(document.body.textContent).toMatch(/Start-up settings.*Live settings/);
        expect(document.querySelector('input[placeholder="default: 8"]')).not.toBeNull();
        // (what keeps it from being saved is told on every tab)
        expect(document.querySelector('.dialog-buttons')!.textContent).toContain('Give the model configuration');
        await click('Files and environment');
        expect(document.body.textContent).toContain('Other engine arguments');
        await click('All engine settings');
        await act(() => new Promise(resolve => setTimeout(resolve, 20)));
        expect(document.body.textContent).toContain('Opt-in: off unless set (1)');
        expect(document.body.textContent).not.toContain('The catalog shows this one.');
        await click('▸ Opt-in: off unless set (1)');
        expect(document.body.textContent).toContain('ds4-chunk-x');
        await act(async () => { window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })); });
        expect(document.querySelectorAll('[role="dialog"]')).toHaveLength(0);
        expect(errors).toEqual([]);
    });

    it('locks the fields that only this computer may change on a page opened from another computer', async () => {
        window.location.hash = 'models';
        await withModelList({ fromOtherComputer: true }, async () => {
            await showApp();
            const field = (label: string) => [...document.querySelectorAll('label.field')]
                .find(l => l.querySelector('.field-label')?.textContent?.startsWith(label))!;
            await act(async () => findButton('Add a model file…').click());
            for (const [tab, locked, open] of [['Model', ['Context'], ['Model']],
                ['Performance', ['Rows per step'], []], ['Sampling', [], ['Temperature']],
                ['Files and environment', ['Working folder', 'Library folders'], ['GPUs']]] as const) {
                await act(async () => findButton(tab).click());
                for (const label of locked)
                    expect(field(label).querySelector(':disabled')).not.toBeNull();
                for (const label of open)
                    expect(field(label).querySelector(':disabled')).toBeNull();
                expect(document.body.textContent?.includes('Only the computer that runs Strataq can change these'))
                    .toBe(locked.length > 0);
            }
        });
    });

    it.each([['get-models', 'no model configuration and no downloaded model', { configs: [], unconfigured: [] }],
        ['models', 'a model configuration', { unconfigured: [] }],
        ['models', 'a downloaded model', { configs: [] }]])(
        'opens on %s when the reader has %s', async (expected, _, change) => {
        forgetChosenPage();
        await withModelList(change, async () => {
            const root = await showApp();
            expect(getShownPage(root)).toBe('Models');
            expect(root.querySelector('.page [aria-selected="true"]')!.textContent)
                .toBe(expected === 'models' ? 'My models' : 'Get models');
            expect(window.location.hash).toBe('');
        });
        expect(errors).toEqual([]);
    });

    it('opens Models if the list of models cannot be read', async () => {
        forgetChosenPage();
        const list = ANSWERS['/api/model-configs'];
        delete ANSWERS['/api/model-configs'];
        try {
            const root = await showApp();
            expect(getShownPage(root)).toBe('Models');
            expect(window.location.hash).toBe('');
        } finally {
            ANSWERS['/api/model-configs'] = list;
        }
        expect(errors).toEqual([]);
    });

    it.each(['click', 'hash'])('keeps the page chosen by %s before the model list arrived', async choice => {
        forgetChosenPage();
        let answer!: () => void;
        const list = new Promise(resolve => answer = () => resolve({ ...ANSWERS['/api/model-configs'] as object,
            configs: [], unconfigured: [] }));
        await withModelList(list, async () => {
            const root = await showApp();
            expect(getShownPage(root)).toBeUndefined();
            if (choice === 'click')
                await openPage(root, 'Preferences');
            else
                await act(async () => {
                    window.location.hash = 'preferences';
                    window.dispatchEvent(new HashChangeEvent('hashchange'));
                });
            answer();
            await act(() => new Promise(resolve => setTimeout(resolve, 50)));
            expect(getShownPage(root)).toBe('Preferences');
            expect(window.location.hash).toBe('#preferences');
        });
        expect(errors).toEqual([]);
    });

    it('shows packs once a model is chosen, recommends the larger that fits, sizes a converted add-on', async () => {
        window.location.hash = 'get-models';
        const root = await showApp();
        expect(root.querySelectorAll('table')).toHaveLength(0);
        await act(async () => root.querySelector<HTMLElement>('[role="radio"]')!.click());
        const recommended = [...root.querySelectorAll('tr')].find(r => r.textContent?.includes('★ Recommended'));
        expect(recommended?.textContent).toContain('Large');
        expect(root.textContent).toContain('137 GB in all');
        expect(root.textContent).toContain('Drafter (5.0 GiB download, 512 MiB installed)');
        expect(errors).toEqual([]);
    });

    it('says on the Get models page why no engine can be downloaded, and looks again on request', async () => {
        window.location.hash = 'get-models';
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

    it('shows why the engine stopped first, and its log below, folded', async () => {
        window.location.hash = 'models';
        const message = "The engine stopped while starting: layer 0's experts are IQ2_XXS/IQ2_XS";
        ANSWERS['/api/status'] = { ...STATUS, model: undefined, modelError: { message, log: ['line 1', 'line 2'] } };
        try {
            const root = await showApp();
            expect(root.querySelector('.error-box')?.textContent).toBe(message);
            const details = root.querySelector('.error-details') as HTMLDetailsElement;
            expect(details.open).toBe(false);
            expect(details.querySelector('summary')?.textContent).toBe("Show the engine's log");
            expect(details.querySelector('pre')?.textContent).toBe('line 1\nline 2');
        } finally {
            ANSWERS['/api/status'] = STATUS;
        }
    });

    it("words a model's unsupported types in the page's language, not the server's English", async () => {
        window.location.hash = 'models';
        ANSWERS['/api/status'] = { ...STATUS, model: undefined,
            modelError: { message: 'The model could not be loaded: ...', unsupportedTypes: ['IQ2_XS', 'Q4_K'] } };
        try {
            const root = await showApp();
            expect(root.querySelector('.error-box')?.textContent).toBe(describeUnsupportedTypes(['IQ2_XS', 'Q4_K']));
        } finally {
            ANSWERS['/api/status'] = STATUS;
        }
    });

    it('forgets the error of a load that lacked its engine when a download finishes', async () => {
        window.location.hash = 'models';
        const missing = 'The engine for Qwen3.8, Qwen4 and Qwen3.6 (strata-qwen4) is not on this computer yet.';
        ANSWERS['/api/status'] = { ...STATUS, model: undefined };
        ANSWERS['/api/model-configs/iq3_s/load'] =
            new Response(JSON.stringify({ error: { message: missing } }), { status: 500 });
        try {
            const root = await showApp();
            ANSWERS['/api/status'] = { ...STATUS, model: undefined,
                modelError: { message: `The model could not be loaded: ${missing}` } };
            await act(async () => findButton('Load').click());
            await pushStatus();
            expect(root.querySelector('.error-box')?.textContent).toContain(missing);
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
        const missing = 'strata-qwen4, the engine for Qwen3.8, Qwen4 and Qwen3.6, is not on this computer yet.';
        const exe = 'C:/engines/strata-qwen4.exe';
        ANSWERS['/api/engines/check'] = { builds: {}, canBuild: false } satisfies EngineCheck;
        await withModelList({ configs: [{ name: 'q4', file: 'C:/user-data/q4.json',
            config: { arch: 'qwen4exp', model: DOWNLOADS.downloads[0].modelFile } }] }, async () => {
            try {
                const root = await showApp();
                await act(async () => root.querySelector<HTMLElement>('[title="Edit"]')!.click());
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

    it('adds newly downloaded models to the Models page without reopening it', async () => {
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
        window.location.hash = 'get-models';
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
        expect([...root.querySelectorAll('.model-card h2')].map(h => h.textContent)).toEqual(['iq3_s', 'Q-Large.gguf']);
        await act(async () => findButton('Set up').click());
        expect(document.body.textContent).not.toContain("Choose the model's file or folder.");
        expect([...document.querySelectorAll('input')].some(i => i.value === 'C:/models/Q/Large/Q-Large.gguf'))
            .toBe(true);
        expect(errors).toEqual([]);
    });

    it("draws an APU's dedicated memory, its borrowed RAM on the RAM's bar and the SSD's budget", async () => {
        const { MemoryBars } = await import('../src/ui/pages/tuning/MemoryBars.tsx');
        const root = document.createElement('div');
        const GiB = 2 ** 30, gpu = MEMORY.memories[0];
        const apu: MemoryReport = { ...MEMORY, memories: [
            { ...gpu, shared: 44 * GiB, free: 30 * GiB, poolOffset: 12 * GiB, settingWeights: 10 * GiB,
                extra: { in_share: 36 * GiB, share_free: 20 * GiB, borrowed: 6 * GiB } },
            { id: 'ram', total: 64 * GiB, free: 20 * GiB, unified: false, uses: { weights: 2 * GiB }, blocks: [],
                extra: { mapped: 2 * GiB } },
            { id: 'ssd', total: 1000 * GiB, free: 100 * GiB, unified: false, uses: {}, blocks: [], extra: {},
                pausedBudget: 10 * GiB }] };
        const mounted = createRoot(root);
        await act(async () => mounted.render(<MemoryBars report={apu} onChange={async () => apu}/>));
        expect(root.textContent).toContain('64.0 GiB + 44.0 GiB shared · 20.0 GiB free');
        // The engine's 40 GiB drawn as the 36 GiB it holds in the dedicated memory, then 8 GiB of others and the 20
        // GiB free
        const widths = [...root.querySelector('.memory-bar')!.querySelectorAll<HTMLElement>('.memory-segment')]
            .map(e => parseFloat(e.style.width));
        expect(widths.slice(-2)).toEqual([100 * 8 / 64, 100 * 20 / 64]);
        expect(widths.reduce((a, b) => a + b, 0)).toBeCloseTo(100);
        expect(root.textContent).toContain('Free 20.0 GiB');
        // The 6 GiB borrowed less the RAM's 2 GiB page-locked pool, which the RAM counts as the engine's
        expect(root.textContent).toContain('Borrowed by the GPU 4.0 GiB');
        expect(root.textContent).toContain('RAM');
        // The SSD's bar is its 10 GiB budget, drawn at its share of a full 32 GiB bar, without the disk's other uses
        const bars = [...root.querySelectorAll<HTMLElement>('.memory-bar')].map(e => e.style.width);
        expect(bars).toEqual(['100%', '100%', '31.25%']);
        expect(root.querySelector<HTMLElement>('.memory-divider')!.style.left).toBe('73.125%');
        expect(root.textContent).toContain('SSD1000 GiB');
        const withoutCounters = { ...apu, memories: [{ ...apu.memories[0], extra: {} }] };
        await act(async () => mounted.render(<MemoryBars report={withoutCounters} onChange={async () => apu}/>));
        expect(root.textContent).not.toContain('30.0 GiB free');
        expect(root.querySelector<HTMLElement>('.memory-divider')!.style.left).toBe('81.25%');
        await act(async () => mounted.unmount());
    });

    it.each(['gpu0', 'ram', 'apu', 'legacy'])('draws fixed allocations before the %s pool', async id => {
        const { MemoryBars } = await import('../src/ui/pages/tuning/MemoryBars.tsx');
        const root = document.createElement('div');
        const MiB = 2 ** 20, scaled = id === 'apu', gpu = id === 'gpu0' || scaled;
        const report: MemoryReport = { ...MEMORY, memories: [{
            id: gpu ? 'gpu0' : 'ram', total: 2048 * MiB, free: 512 * MiB, unified: scaled,
            setting: (gpu ? 768 : 512) * MiB, settingWeights: gpu ? 256 * MiB : undefined,
            poolOffset: id === 'legacy' ? undefined : 0,
            uses: { experts: 256 * MiB, pool_free: 128 * MiB,
                [id === 'legacy' ? 'prompt_buffers' : 'custom_pool']: 128 * MiB,
                weights: 256 * MiB, other: 128 * MiB, Checkpoints: 128 * MiB }, blocks: [],
            extra: scaled ? { in_share: 768 * MiB, share_free: 512 * MiB } : {},
        }] };
        const mounted = createRoot(root);
        await act(async () => mounted.render(<MemoryBars report={report} onChange={async () => report}/>));
        const widths = [...root.querySelectorAll<HTMLElement>('.memory-segment')].map(e => parseFloat(e.style.width));
        const scale = scaled ? 0.75 : 1;
        expect(widths.slice(0, 6)).toEqual([12.5, 6.25, 6.25, 12.5, 6.25, 6.25].map(x => x * scale));
        expect(root.textContent).toMatch(new RegExp('Weights.*Other.*Checkpoints.*Experts.*'
            + '(?:custom_pool|Prompt buffers).*Free in the pool'));
        const divider = root.querySelector<HTMLElement>('.memory-divider')!;
        expect(parseFloat(divider.style.left)).toBe(widths.slice(0, 6).reduce((a, b) => a + b, 0));
        await act(async () => mounted.unmount());
    });

    it('keeps a category spanning the pool boundary in separate segments and one legend entry', async () => {
        const { MemoryBars } = await import('../src/ui/pages/tuning/MemoryBars.tsx');
        const root = document.createElement('div');
        const MiB = 2 ** 20;
        const report: MemoryReport = { ...MEMORY, memories: [{
            id: 'ram', total: 2048 * MiB, free: 512 * MiB, unified: false,
            poolOffset: 128 * MiB, setting: 512 * MiB,
            uses: { other: 128 * MiB, experts: 640 * MiB, weights: 256 * MiB }, blocks: [], extra: {},
        }] };
        const mounted = createRoot(root);
        await act(async () => mounted.render(<MemoryBars report={report} onChange={async () => report}/>));
        const widths = [...root.querySelectorAll<HTMLElement>('.memory-segment')].map(e => parseFloat(e.style.width));
        expect(widths).toEqual([6.25, 6.25, 12.5, 25, 25, 25]);
        expect(root.querySelector<HTMLElement>('.memory-divider')!.style.left).toBe('50%');
        expect(root.textContent?.match(/Experts 640 MiB/g)).toHaveLength(1);
        expect(errors).toEqual([]);
        await act(async () => mounted.unmount());
    });

    it('applies live settings, and keeps those it did not save for the save button', async () => {
        const fetchAnswer = fetch, sent: unknown[] = [];
        vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
            if (typeof init?.body === 'string')
                sent.push(JSON.parse(init.body));
            return fetchAnswer(url, init);
        });
        try {
            window.location.hash = 'tuning';
            const root = await showApp();
            const button = (text: string) => [...root.querySelectorAll('button')].find(b => b.textContent === text);
            const input = [...root.querySelectorAll('label')]
                .find(l => l.textContent?.startsWith('Conversations at once'))!.querySelector('input')!;
            await act(async () => {
                Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, '3');
                input.dispatchEvent(new Event('input', { bubbles: true }));
            });
            await act(async () => button('Apply until unloaded')!.click());
            expect(sent.at(-1)).toEqual({ set: { concurrent: '3' }, save: false, saveAlso: [] });
            // Leaving the page keeps them: it still offers to save them
            for (const page of ['Activity', 'Tuning'])
                await openPage(root, page);
            await act(() => new Promise(resolve => setTimeout(resolve, 50)));
            await act(async () => button('Save them')!.click());
            expect(sent.at(-1)).toEqual({ set: {}, save: true, saveAlso: ['concurrent'] });
            expect(button('Save them')).toBeUndefined();
        } finally {
            vi.stubGlobal('fetch', fetchAnswer);
        }
    });

    it('shows the pools\' sizes as set, bounded by the memories\' sizes, with what the engine got', async () => {
        const { LiveSettings } = await import('../src/ui/pages/tuning/LiveSettings.tsx');
        const root = document.createElement('div');
        document.body.append(root);
        const GiB = 2 ** 30;
        const report: MemoryReport = { ...MEMORY, settings: { ...MEMORY.settings, 'gpu-mib': '70000',
            gpu_mib_actual: '50000', 'ram-mib': 8192, ram_mib_actual: 8192 }, memories: [...MEMORY.memories,
            { id: 'ram', total: 32 * GiB, unified: false, uses: {}, blocks: [], extra: {} }] };
        const mounted = createRoot(root);
        await act(async () => mounted.render(<LiveSettings report={report} unsaved={[]}
            onApply={async () => report}/>));
        const field = (label: string) => [...root.querySelectorAll('label')]
            .find(l => l.textContent?.startsWith(label))!;
        // The GPU's 64 GiB bound the setting the configuration gave, which the engine got less of
        expect(field('GPU pool size (MiB) *').textContent).toContain('At most 65536');
        await act(async () => field('GPU pool size (MiB)').querySelector('.infotip')!
            .dispatchEvent(new MouseEvent('mouseover', { bubbles: true })));
        expect(document.body.textContent).toContain('* Actual memory allocation: 50000 MiB');
        expect(field('RAM pool size (MiB)').textContent).not.toContain('*');
        const input = field('RAM pool size (MiB)').querySelector('input')!;
        await act(async () => {
            Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, '40000');
            input.dispatchEvent(new Event('input', { bubbles: true }));
        });
        expect(field('RAM pool size (MiB)').textContent).toContain('At most 32768');
        // (the GPU's smallest pool is 1 GiB)
        const gpuInput = field('GPU pool size (MiB)').querySelector('input')!;
        await act(async () => {
            Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(gpuInput, '512');
            gpuInput.dispatchEvent(new Event('input', { bubbles: true }));
        });
        expect(field('GPU pool size (MiB)').textContent).toContain('At least 1024');
        await act(async () => mounted.unmount());
        root.remove();
    });

    it("shows the RAM's experts that a GPU holds too as copies", async () => {
        const { MemoryBars } = await import('../src/ui/pages/tuning/MemoryBars.tsx');
        const root = document.createElement('div');
        const MiB = 2 ** 20;
        const block = (bytes: number, ids: number[]) =>
            ({ category: 'experts', pool: 'Pool', label: 'Layer 2', bytes, group: 'expert/2', ids });
        const report: MemoryReport = { ...MEMORY, memories: [
            { id: 'gpu0', total: 2048 * MiB, unified: false, uses: { experts: 200 * MiB }, extra: {},
                blocks: [block(200 * MiB, [7, 9])] },
            { id: 'ram', total: 2048 * MiB, unified: false, uses: { experts: 300 * MiB }, extra: {},
                blocks: [block(300 * MiB, [7, 8, 9])] }] };
        const mounted = createRoot(root);
        await act(async () => mounted.render(<MemoryBars report={report} onChange={async () => report}/>));
        expect(root.textContent).toContain('Experts 100 MiBExperts also in VRAM 200 MiB');
        await act(async () => mounted.unmount());
    });

    it('grows an SSD budget with nothing paused beyond its current bar span', async () => {
        const { MemoryBars } = await import('../src/ui/pages/tuning/MemoryBars.tsx');
        const root = document.createElement('div');
        const GiB = 2 ** 30;
        const report: MemoryReport = { ...MEMORY, memories: [
            { id: 'ssd', unified: false, uses: {}, blocks: [], extra: {}, pausedBudget: GiB }] };
        const onChange = vi.fn(async () => report);
        const mounted = createRoot(root);
        await act(async () => mounted.render(<MemoryBars report={report} onChange={onChange}/>));
        const divider = root.querySelector<HTMLElement>('.memory-divider')!;
        expect(divider.style.left).toBe('100%');
        const arrow = new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true, cancelable: true });
        await act(async () => divider.dispatchEvent(arrow));
        expect(arrow.defaultPrevented).toBe(true);
        await act(async () => divider.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true })));
        expect(onChange).toHaveBeenLastCalledWith({ 'ssd-pause-mib': 1280 });
        await act(async () => mounted.unmount());
    });

    it('keeps zero-residency APU pointer resizing finite and supports cancelling keyboard changes', async () => {
        const { MemoryBars } = await import('../src/ui/pages/tuning/MemoryBars.tsx');
        const root = document.createElement('div');
        const GiB = 2 ** 30;
        const report: MemoryReport = { ...MEMORY, memories: [{ ...MEMORY.memories[0],
            setting: GiB, extra: { in_share: 0, share_free: 64 * GiB } }] };
        const onChange = vi.fn(async () => report);
        const mounted = createRoot(root);
        await act(async () => mounted.render(<MemoryBars report={report} onChange={onChange}/>));
        const divider = root.querySelector<HTMLElement>('.memory-divider')!;
        divider.setPointerCapture = () => {};
        Object.defineProperty(root.querySelector('.memory-bar'), 'clientWidth', { value: 256 });
        await act(async () => divider.dispatchEvent(new MouseEvent('pointerdown',
            { button: 0, clientX: 0, bubbles: true })));
        await act(async () => document.dispatchEvent(new MouseEvent('pointermove', { clientX: 1 })));
        await act(async () => document.dispatchEvent(new MouseEvent('lostpointercapture')));
        expect(onChange).toHaveBeenLastCalledWith({ 'gpu-mib': '1280' });
        await act(async () => divider.dispatchEvent(new KeyboardEvent('keydown',
            { key: 'ArrowRight', bubbles: true })));
        await act(async () => divider.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true })));
        expect(root.querySelector('.memory-change')).toBeNull();
        expect(divider.style.left).toBe('0%');
        await act(async () => mounted.unmount());
    });

    it("lists a part's memory buckets and paused conversations in its tooltip", async () => {
        const { MemoryBars } = await import('../src/ui/pages/tuning/MemoryBars.tsx');
        const root = document.createElement('div');
        document.body.append(root);
        const MiB = 2 ** 20;
        const report: MemoryReport = { ...MEMORY, pauseDirectory: 'C:/pause', memories: [{ id: 'ssd', unified: false,
            uses: { paused: 300 * MiB }, extra: {}, pausedBudget: 1024 * MiB,
            blocks: [{ category: 'paused', pool: 'Paused conversations', label: 'conversation3', bytes: 300 * MiB }] }],
            conversations: [{ id: 'conversation3', place: 'disk', state: 'parked', count: 10, capacity: 100,
                bytes: 300 * MiB, lastTokensAt: Date.now() / 1000 - 90 }] };
        const mounted = createRoot(root);
        await act(async () => mounted.render(<MemoryBars report={report} onChange={async () => report}/>));
        await act(async () => root.querySelector('.memory-segment')!.dispatchEvent(new MouseEvent('mouseover',
            { bubbles: true })));
        expect(document.querySelector('.live-tip')!.textContent).toMatch(new RegExp('^Paused conversations: 300 MiB\\. '
            + '.*\nSSD pause folder: C:/pause\nconversation3: last tokens 1 min 30 s ago\n'
            + 'Paused conversations / conversation3: 300 MiB$', 's'));
        await act(async () => mounted.unmount());
        root.remove();
    });

    it('resizes pools using canonical names and preserves the other cards in report order', async () => {
        const { MemoryBars } = await import('../src/ui/pages/tuning/MemoryBars.tsx');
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

    /** Makes the server report one more finished download, with `change` to the rest of its status. */
    async function finishDownload(change: Partial<ServerStatus> = {}) {
        const status = ANSWERS['/api/status'] as ServerStatus;
        ANSWERS['/api/status'] = { ...status, ...change, finishedDownloads: status.finishedDownloads + 1 };
        await pushStatus();
    }

    /** Sends the answer of /api/status to the open status feeds, and runs the pages' polls as if a second had passed.
     *  */
    async function pushStatus() {
        await act(async () => {
            for (const feed of feeds)
                feed.enqueue(getFeedEvent());
            for (const [run] of timers.mock.calls.filter(([, delay]) => delay === 1000)) {
                if (typeof run === 'function')
                    await run();
            }
        });
        await act(() => new Promise(resolve => setTimeout(resolve, 50)));
    }

    /** Answers a page's request for the status feed, which stays open until `signal` aborts. */
    function openFeed(signal: AbortSignal) {
        return new Response(new ReadableStream<Uint8Array>({
            start(feed) {
                feeds.add(feed);
                feed.enqueue(getFeedEvent([makeEngineStatus(2, 10, 10), ENGINE]));
                signal.addEventListener('abort', () => {
                    feeds.delete(feed);
                    feed.error(signal.reason);
                });
            },
        }));
    }

    function getFeedEvent(history?: EngineStatus[]) {
        const event: StatusFeedEvent = { status: ANSWERS['/api/status'] as ServerStatus, history };
        return new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`);
    }

    function findButton(text: string) {
        return [...document.querySelectorAll('button')].find(b => b.textContent === text)!;
    }

    /** Opens a page by its entry in the navigation rail. */
    async function openPage(root: HTMLElement, label: string) {
        await act(async () => {
            [...root.querySelectorAll<HTMLElement>('nav a')].find(a => a.textContent === label)!.click();
            await new Promise(resolve => setTimeout(resolve, 20)); // (the hash changes after the click)
        });
    }

    /** Forgets the page that an earlier test chose, as on a page opened without one. */
    function forgetChosenPage() {
        defaultPage$.set(undefined);
        history.replaceState(null, '', window.location.pathname);
        window.dispatchEvent(new HashChangeEvent('hashchange'));
    }

    function getShownPage(root: HTMLElement) {
        return root.querySelector('nav [aria-current]')?.textContent;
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

/** Gets the status of an engine that ran `steps` decode steps of 2 rows and wrote `tokens` tokens. */
function makeEngineStatus(seconds: number, steps: number, tokens: number): EngineStatus {
    return { seconds, decode: { steps, rows: 2 * steps, conversations: tokens, routings: 0, experts: 0,
        cpu_experts: 0, guesses: 0, kept: 0, guess_room: 0 } };
}

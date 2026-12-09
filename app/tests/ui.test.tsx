// @vitest-environment jsdom
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';

import { type MemoryReport } from '../src/base/engine-types.ts';
import { type RequestDetail, type ServerStatus } from '../src/base/monitor-types.ts';

/** Answers of a fake server with a loaded model, by API path. */
const STATUS: ServerStatus = {
    model: { config: 'iq3_s', modelName: 'qwen3.8', family: 'qwen', maxContext: 65536, info: { engine: '0.1.59' },
        caps: ['settings'] },
    active: [{ id: 'q2', path: '/v1/chat/completions', startedAt: Date.now(), state: 'reading', stream: true, read: 10,
        promptTokens: 40 }],
    apiBase: 'http://127.0.0.1:8080/v1',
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
const ANSWERS: Record<string, unknown> = {
    '/api/status': STATUS,
    '/api/model-configs': { folder: 'C:/user-data', configs: [{ name: 'iq3_s', file: 'C:/user-data/iq3_s.json',
        config: { exe: 'strata-qwen4.exe', args: ['--pack', 'p/iq3_s', '--max-context', '65536', '--spec', '4'] } }] },
    '/api/memory': MEMORY,
    '/api/stats': [STATUS.stats, { seconds: 3, decode: { steps: 20, rows: 40, conversations: 22 } }],
    '/api/hardware': { readings: [{ seconds: 1, gpus: [{ device: 0, name: 'Radeon', load: 37, temperature: 61 }],
        cpu: 12 }] },
    '/api/requests': [DETAIL],
    '/api/requests/q2': DETAIL,
    '/api/engine-settings': [
        { name: 'ds4-chunk-x', kind: 'switch', status: 'opt-in', live: false, doc: 'Turns the x path on.' },
        { name: 'rows', kind: 'int', status: 'default', live: true, doc: 'The catalog shows this one.' }],
};

describe('App', () => {
    const errors: unknown[] = [];
    beforeAll(() => {
        vi.stubGlobal('fetch', async (url: string) => {
            const path = new URL(url, 'http://x').pathname;
            return new Response(JSON.stringify(ANSWERS[path] ?? {}), { status: path in ANSWERS ? 200 : 404 });
        });
        vi.stubGlobal('matchMedia', () => ({ matches: false }));
        vi.spyOn(console, 'error').mockImplementation((...args) => errors.push(args));
    });
    afterAll(() => vi.unstubAllGlobals());

    it.each([['models', 'iq3_s'], ['chat', 'Ask qwen3.8'], ['monitor', 'Live settings'], ['monitor', '61 °C'],
        ['api', 'Context in VRAM'], ['about', 'About Strataq']])('shows the %s tab', async (tab, expected) => {
        window.location.hash = tab;
        const { App } = await import('../src/ui/App.tsx');
        const root = document.createElement('div');
        document.body.append(root);
        await act(async () => createRoot(root).render(<App/>));
        await act(() => new Promise(resolve => setTimeout(resolve, 50)));
        expect(root.textContent).toContain(expected);
        expect(errors).toEqual([]);
    });

    it('opens the model configuration editor with validation, more settings and the advanced settings', async () => {
        window.location.hash = 'models';
        const { App } = await import('../src/ui/App.tsx');
        const root = document.createElement('div');
        document.body.append(root);
        await act(async () => createRoot(root).render(<App/>));
        await act(() => new Promise(resolve => setTimeout(resolve, 50)));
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

    it("draws an APU's dedicated memory, its borrowed RAM on the RAM's bar and the SSD's budget", async () => {
        const { MemoryBars } = await import('../src/ui/tabs/monitor/MemoryBars.tsx');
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
        // The engine's 40 GiB drawn as the 36 GiB it holds in the dedicated memory, then 8 GiB of others
        const widths = [...root.querySelectorAll<HTMLElement>('.memory-segment')].map(e => parseFloat(e.style.width));
        expect(widths.slice(0, 3).reduce((a, b) => a + b, 0)).toBeCloseTo(100 * 44 / 64);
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

    it('grows an SSD budget with nothing paused beyond its current bar span', async () => {
        const { MemoryBars } = await import('../src/ui/tabs/monitor/MemoryBars.tsx');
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
        const { MemoryBars } = await import('../src/ui/tabs/monitor/MemoryBars.tsx');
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
        const { MemoryBars } = await import('../src/ui/tabs/monitor/MemoryBars.tsx');
        const root = document.createElement('div');
        document.body.append(root);
        const MiB = 2 ** 20;
        const report: MemoryReport = { ...MEMORY, pauseDirectory: 'C:/pause', memories: [{ id: 'ssd', unified: false,
            uses: { paused: 300 * MiB }, extra: {}, pausedBudget: 1024 * MiB,
            blocks: [{ category: 'paused', pool: 'Paused conversations', label: 'conversation3', bytes: 300 * MiB }] }],
            conversations: [{ id: 'conversation3', place: 'disk', state: 'parked', count: 10, capacity: 100,
                bytes: 300 * MiB, used: 300 * MiB, lastTokensAt: Date.now() / 1000 - 90 }] };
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
});

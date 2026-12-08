import { existsSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

import { Engine, EngineRefusal, type GenerationEvent } from '../src/engine/engine.ts';

/** The engine's model-free protocol driver (engine/src/common/serve/request_protocol_driver.cpp): it speaks the
 *  real request protocol and generates the first prompt token over and over. Set STRATAQ_PROTOCOL_DRIVER to
 *  its path; without one the tests are skipped. */
const driver = process.env.STRATAQ_PROTOCOL_DRIVER
    ?? ['../build-hip-win', '../build', 'C:/AI-models/Strataq/build-hip-win']
        .map(dir => `${dir}/request_protocol_driver${process.platform === 'win32' ? '.exe' : ''}`).find(existsSync);

const start = (mode = 'native') => Engine.start({ exe: driver!, args: [mode], cwd: '.', env: process.env }, 20);

async function collect(events: AsyncIterable<GenerationEvent>) {
    const out: GenerationEvent[] = [];
    for await (const e of events)
        out.push(e);
    return out;
}

describe.skipIf(!driver)('Engine (protocol driver)', () => {
    it('reads READY and runs two generations at once', async () => {
        const engine = await start();
        expect(engine.maxContext).toBe(8192);
        expect(engine.caps.has('settings')).toBe(true);
        const [a, b] = await Promise.all([collect(engine.generate([7], { maxNew: 4 })),
            collect(engine.generate([9], { maxNew: 3 }))]);
        expect(a.filter(e => e.type === 'token').map(e => e.id)).toEqual([7, 7, 7, 7]);
        expect(b.filter(e => e.type === 'token')).toHaveLength(3);
        expect(a.at(-1)).toMatchObject({ type: 'done', stats: { produced: 4, finish: 'length' } });
        await engine.stop();
        expect(engine.isRunning).toBe(false);
    });

    it('combines a preempted generation into one', async () => {
        const engine = await start('preempt');
        const events = await collect(engine.generate([5], { maxNew: 6 }));
        expect(events.filter(e => e.type === 'token')).toHaveLength(6);
        expect(events.at(-1)).toMatchObject({ type: 'done', stats: { produced: 6, finish: 'length' } });
        await engine.stop();
    });

    it('cancels a generation when its signal is aborted', async () => {
        const engine = await start();
        const abort = new AbortController();
        const events: GenerationEvent[] = [];
        for await (const e of engine.generate([3], { maxNew: 1000, signal: abort.signal })) {
            events.push(e);
            if (events.length === 5)
                abort.abort();
        }
        expect(events.at(-1)).toMatchObject({ type: 'done', stats: { finish: 'cancel' } });
        await engine.stop();
    });

    it('changes live settings and reports refusals', async () => {
        const engine = await start();
        expect((await engine.getMemory()).settings).toEqual({ rows: 2, 'tokens-max': 8192 });
        expect((await engine.changeSettings({ rows: 4 })).settings.rows).toBe(4);
        await expect(engine.changeSettings({ concurrent: 1 })).rejects.toBeInstanceOf(EngineRefusal);
        await engine.stop();
    });
});

// Validation must run before any engine I/O; no process is needed for these refusals.
describe('live setting protocol validation', () => {
    it('refuses injected commands and extra settings in keys or values', async () => {
        const inputs: Record<string, string | number>[] = [
            { rows: '2\nQUIT' }, { 'rows=2\nQUIT\nrows': 2 },
            { rows: '2 concurrent=100' }, { rows: '2\rQUIT' }, { rows: '2\0hidden' },
        ];
        for (const values of inputs) {
            await expect(Engine.prototype.changeSettings(values))
                .rejects.toThrow('simple names and single-token values');
        }
    });
});

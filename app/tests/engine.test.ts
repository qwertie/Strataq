import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { existsSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { setTimeout as sleep } from 'node:timers/promises';
import { describe, expect, it, vi } from 'vitest';

import { getProblem, ProblemError } from '../src/base/problems.ts';
import { Engine, EngineRefusal, findEngineError, type GenerationEvent } from '../src/engine/engine.ts';

/** The engine's model-free protocol driver (engine/src/common/serve/protocol_driver.cpp): it speaks the real protocol
 *  and generates the first prompt token over and over. Set STRATAQ_PROTOCOL_DRIVER to its path; without one the tests
 *  are skipped. */
const driver = process.env.STRATAQ_PROTOCOL_DRIVER
    ?? ['../engine/build/cpu-check', '../build-hip-win', '../build']
        .map(dir => `${dir}/protocol_driver${process.platform === 'win32' ? '.exe' : ''}`).find(existsSync);

const start = (...args: string[]) => Engine.start({ exe: driver!, args, cwd: '.', env: process.env },
    { readyTimeoutS: 20 });

async function collect(events: AsyncIterable<GenerationEvent>) {
    const out: GenerationEvent[] = [];
    for await (const e of events)
        out.push(e);
    return out;
}

describe.skipIf(!driver)('Engine (protocol driver)', () => {
    it('gets ready and runs two generations at once', async () => {
        const engine = await start();
        expect(engine.maxContext).toBe(8192);
        expect(engine.info).toEqual({ slots: 2 });
        const [a, b] = await Promise.all([collect(engine.generate([7], { maxNew: 4 })),
            collect(engine.generate([9], { maxNew: 3 }))]);
        expect(a.filter(e => e.type === 'token').map(e => e.id)).toEqual([7, 7, 7, 7]);
        expect(b.filter(e => e.type === 'token')).toHaveLength(3);
        expect(a.at(-1)).toMatchObject({ type: 'done', stats: { produced: 4, finish: 'length' } });
        await engine.stop();
        expect(engine.isRunning).toBe(false);
    });

    it('combines a preempted generation into one', async () => {
        const engine = await start('--preempt');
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

    it('ends a busy engine when its input closes without a quit, as when the server dies', async () => {
        const child = spawn(driver!, [], { stdio: 'pipe' });
        const output = createInterface({ input: child.stdout });
        const lines = output[Symbol.asyncIterator]();
        try {
            await waitForLine('{"ready"');
            child.stdin.write('generate r1 max_new=100000 tokens=7\n');   // (5 ms a token: over 8 minutes)
            await waitForLine('{"id":"r1","tokens"');
            const exited = once(child, 'exit');
            child.stdin.end();
            expect(await waitForLine('{"id":"r1","done"')).toContain('"finish":"cancel"');
            expect(await Promise.race([exited.then(([code]) => code), sleep(3000, 'still running')])).toBe(0);
        } finally {
            output.close();
            child.kill();
        }

        async function waitForLine(prefix: string) {
            for (;;) {
                const { value, done } = await lines.next();
                if (done)
                    throw new Error(`The driver closed its output before ${prefix}`);
                if (value.startsWith(prefix))
                    return value;
            }
        }
    }, 15_000);

    it('changes live settings and reports refusals', async () => {
        const engine = await start();
        expect((await engine.getMemory()).settings).toEqual({ rows: 2 });
        expect((await engine.changeSettings({ rows: 4 })).settings.rows).toBe(4);
        await expect(engine.changeSettings({ concurrent: 1 })).rejects.toBeInstanceOf(EngineRefusal);
        await engine.stop();
    });

    it('notes a refusal in the log without taking it for the engine failing', async () => {
        const engine = await start();
        await expect(engine.changeSettings({ concurrent: 1 })).rejects.toThrow('expected rows');
        await vi.waitFor(() => expect(engine.logTail.join()).toContain('warning: refused'));
        expect(engine.problem).toBeUndefined();
        await engine.stop();
    });
});

/** Each step of the driver's pretend model takes 1.5 s here, as a long prompt chunk does. */
describe.skipIf(!driver).concurrent('Engine whose model is busy', () => {
    const STEP = ['--step-ms', '1500'];

    it('reports its status twice a second from the start of the program', async () => {
        const at: number[] = [];
        const note = () => void at.push(performance.now());
        const engine = await Engine.start({ exe: driver!, args: STEP, cwd: '.', env: process.env },
            { onDoing: note });
        expect(at.length).toBeGreaterThanOrEqual(3);
        engine.on('status', note);
        const events = collect(engine.generate([7], { maxNew: 1 }));
        await sleep(2500);
        const gaps = at.slice(1).map((time, i) => time - at[i]);
        expect(Math.max(...gaps)).toBeLessThan(700);
        await events;
        await engine.stop();
    });

    it('answers queries within a step, shows what waits, and changes settings after it', async () => {
        const engine = await start(...STEP);
        const events = collect(engine.generate([7], { maxNew: 1 }));
        await vi.waitFor(() => expect(engine.status?.requests).toMatchObject([{ state: 'reading', total: 1 }]));
        const from = performance.now();
        expect((await engine.getMemory()).settings.rows).toBe(2);
        expect(performance.now() - from).toBeLessThan(300);
        const change = engine.changeSettings({ rows: 5 });
        await vi.waitFor(() => expect(engine.status?.waiting).toBe(1), 300);
        expect((await change).settings.rows).toBe(5);
        expect(performance.now() - from).toBeGreaterThan(700);
        await events;
        await engine.stop();
    });
});

// Validation must run before any engine I/O; no process is needed for these refusals.
describe('live setting protocol validation', () => {
    it('refuses injected commands and extra settings in keys or values', async () => {
        const inputs: Record<string, string | number>[] = [
            { rows: '2\nquit' }, { 'rows=2\nquit\nrows': 2 },
            { rows: '2 concurrent=100' }, { rows: '2\rquit' }, { rows: '2\0hidden' },
        ];
        for (const values of inputs) {
            await expect(Engine.prototype.changeSettings(values))
                .rejects.toThrow('simple names and single-token values');
        }
    });
});

describe('Engine.start', () => {
    it('says why a program stopped while starting, with its log apart, read to the end', async () => {
        // Node itself, which refuses --serve on stderr and exits with code 9 (not an engine's 1 or 2, so the
        // message gives the code: findEngineError's tests cover the rest)
        const start = Engine.start({ exe: process.execPath, args: [], cwd: '.', env: process.env });
        const error = await start.then(() => undefined, (e: unknown) => e);
        expect(error).toBeInstanceOf(ProblemError);
        expect(getProblem(error)).toEqual({ message: 'The engine stopped while starting (exit code 9).',
            log: [expect.stringContaining('bad option: --serve')] });
    });
});

describe('findEngineError', () => {
    const log = ['strata generate: rope scaling none', 'strataq: loading',
        "strata generate: layer 0's experts are IQ2_XXS/IQ2_XS (ggml types 16/17), which this engine has no GPU "
            + 'kernels for', ''];

    it('prefers marked errors to later usage text, progress and shutdown output', () => {
        expect(findEngineError(['error: strata-qwen4: unknown argument: --wrong', 'usage: strata-qwen4 [options]',
            'strata-qwen4: stopped'], 2)).toBe('unknown argument: --wrong');
        expect(findEngineError(['strata-ds41: ERROR: GPU launch failed', 'strata-ds41: cleaning up'], 3))
            .toBe('GPU launch failed');
        expect(findEngineError(['strata: FATAL GPU launch failure', 'strata: cleaning up'], 3))
            .toBe('FATAL GPU launch failure');
        expect(findEngineError(['strata: warning: optional error: recovery succeeded'], 2)).toBeUndefined();
        expect(findEngineError(['warning: refused c3: bad request'], 3)).toBeUndefined();
        expect(findEngineError(['error: filling experts: read failed'], 1))
            .toBe('filling experts: read failed');
        expect(findEngineError(['error: a prior request failed'], 0)).toBeUndefined();
    });

    it("finds the last line of an engine that refused to go on, without the program's name", () => {
        expect(findEngineError(log, 1)).toBe("layer 0's experts are IQ2_XXS/IQ2_XS (ggml types 16/17), which this "
            + 'engine has no GPU kernels for');
        expect(findEngineError(['strata-qwen4: output.weight is TQ1_0, which the native MMVQ does not take'], 1))
            .toBe('output.weight is TQ1_0, which the native MMVQ does not take');
        expect(findEngineError(['ds4 gguf mv: job 3 unsupported'], 2)).toBe('job 3 unsupported');
        expect(findEngineError(['iq_embed_rows: bad arguments'], 1)).toBe('iq_embed_rows: bad arguments');
    });

    it('skips warnings and notes printed after the error', () => {
        expect(findEngineError(['strata-qwen4: --mtp is missing',
            'strata-qwen4: WARNING: the drafter is off', 'strata generate: note: the context is short'], 2))
            .toBe('--mtp is missing');
    });

    it('finds none after a crash or in an empty log', () => {
        expect(findEngineError(log, 3221225477)).toBeUndefined();
        expect(findEngineError(log, null)).toBeUndefined();
        expect(findEngineError([], 1)).toBeUndefined();
    });
});

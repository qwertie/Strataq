import { EventEmitter } from 'node:events';
import { PassThrough } from 'node:stream';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { Engine, type StartOptions } from '../src/engine/engine.ts';

const { spawn } = vi.hoisted(() => ({ spawn: vi.fn() }));
vi.mock('node:child_process', () => ({ spawn }));

/** Supplies protocol streams without launching an engine or using a GPU. */
class FakeChild extends EventEmitter {
    stdin = new PassThrough();
    stdout = new PassThrough();
    stderr = new PassThrough();
    kill = vi.fn(() => {
        this.emit('exit', 0);
        return true;
    });

    /** Emits `event`, and 'close' after 'exit', as a real child does once its output is read. */
    override emit(event: string | symbol, ...args: unknown[]): boolean {
        const isHandled = super.emit(event, ...args);
        if (event === 'exit')
            super.emit('close', ...args);
        return isHandled;
    }
}

describe('Engine lifecycle', () => {
    let child: FakeChild;
    beforeEach(() => {
        child = new FakeChild();
        spawn.mockReturnValue(child);
    });

    it('reports spawn failures instead of emitting an unhandled error', async () => {
        const starting = start();
        child.emit('error', new Error('ENOENT: missing executable'));
        await expect(starting).rejects.toThrow('ENOENT: missing executable');
    });

    it('retains an error followed by enough help text to leave both startup excerpts', async () => {
        const starting = start();
        const rejected = expect(starting).rejects.toMatchObject({
            message: 'The engine stopped while starting: unknown argument: --wrong',
            log: expect.arrayContaining(['error: strata-qwen4: unknown argument: --wrong']),
        });
        child.stderr.write([...Array.from({ length: 10 }, () => 'progress'),
            'error: strata-qwen4: unknown argument: --wrong',
            ...Array.from({ length: 99 }, () => 'usage line')].join('\n') + '\n');
        child.emit('exit', 2);
        await rejected;
    });

    it.each(['error: strata-qwen4: expert upload failed', 'strata-qwen4: fatal: expert upload failed'])(
        'exposes runtime diagnostic %s while leaving warnings and progress alone', async diagnostic => {
        const starting = start();
        child.stdout.write(READY);
        const engine = await starting;
        child.stderr.write('strata: warning: recovery from an error: succeeded\nstrata: reading weights\n');
        expect(engine.problem).toBeUndefined();
        child.stderr.write(diagnostic + '\n');
        const message = diagnostic.includes('fatal') ? 'fatal: expert upload failed' : 'expert upload failed';
        expect(engine.problem).toMatchObject({ message });
        child.emit('exit', 3);
        expect(engine.describeStop('The engine stopped').message).toBe(`The engine stopped: ${message}`);
    });

    it('keeps an old error visible without attributing a later crash to it', async () => {
        const starting = start();
        child.stdout.write(READY);
        const engine = await starting;
        child.stderr.write('error: an earlier operation failed\n' + 'progress\n'.repeat(80));
        child.emit('exit', 3);
        expect(engine.problem).toBeDefined();
        expect(engine.describeStop('The engine stopped').message).toBe('The engine stopped (exit code 3).');
    });

    it('retains a fatal diagnostic after long cleanup output', async () => {
        const starting = start();
        child.stdout.write(READY);
        const engine = await starting;
        child.stderr.write('strata-qwen4: FATAL GPU failure\n' + 'cleanup\n'.repeat(80));
        child.emit('exit', 3);
        expect(engine.describeStop('The engine stopped').message).toBe('The engine stopped: FATAL GPU failure');
    });

    it('keeps all startup stderr lines when 13 or fewer are written', async () => {
        const lines = Array.from({ length: 13 }, (_, i) => `line ${i + 1}`);
        await expectEarlyExitLog(child, lines, lines.join('\n'));
    });

    it('uses a middle ellipsis once at least two startup lines would be omitted', async () => {
        const lines = Array.from({ length: 14 }, (_, i) => `line ${i + 1}`);
        const expected = [...lines.slice(0, 6), '… (2 lines omitted)', ...lines.slice(-6)].join('\n');
        await expectEarlyExitLog(child, lines, expected);
    });

    it('uses a middle ellipsis when startup stderr exceeds the tail buffer', async () => {
        const lines = ['unknown argument: --max-context-live',
            ...Array.from({ length: 99 }, (_, i) => `usage line ${i + 1}`)];
        const expected = [...lines.slice(0, 6), '… (88 lines omitted)', ...lines.slice(-6)].join('\n');
        await expectEarlyExitLog(child, lines, expected);
    });

    it('fails a start that takes too long once the process has ended, and ignores its status until then', async () => {
        vi.useFakeTimers();
        try {
            child.kill.mockImplementation(() => true);
            const onDoing = vi.fn();
            const starting = start({ onDoing });
            const onEnd = vi.fn();
            const rejected = expect(starting.finally(onEnd)).rejects.toThrow('not ready after 1 s');
            await vi.advanceTimersByTimeAsync(1000);
            expect(child.kill).toHaveBeenCalled();
            child.stdout.write('{"status":{"seconds":1,"doing":"Late loading update"}}\n');
            await vi.advanceTimersByTimeAsync(10);
            expect(onDoing).not.toHaveBeenCalled();
            expect(onEnd).not.toHaveBeenCalled();
            child.emit('exit', 0);
            await rejected;
        } finally {
            vi.useRealTimers();
        }
    });

    it('ends an engine that speaks an older protocol', async () => {
        const starting = start();
        child.stdout.write('READY 8192 stop requests\n');
        await expect(starting).rejects.toThrow('too old');
        expect(child.kill).toHaveBeenCalled();
    });

    it('ends a start that is cancelled', async () => {
        const abort = new AbortController();
        const starting = start({ signal: abort.signal });
        abort.abort(new Error('changed my mind'));
        await expect(starting).rejects.toThrow('changed my mind');
        expect(child.kill).toHaveBeenCalled();
    });

    it('says what the engine is doing before it is ready and after it, until it exits', async () => {
        const seen: (string | undefined)[] = [];
        const starting = start({ onDoing: doing => seen.push(doing) });
        child.stdout.write(`${say("Reading the model's weights")}\nsome library's chatter\n${say('Setting up')}\n`);
        child.stdout.write(READY);
        const engine = await starting;
        expect(seen).toEqual(["Reading the model's weights", 'Setting up']);
        await writeLines(say('Loading the experts in the background: 42%'));
        expect(engine.status?.doing).toBe('Loading the experts in the background: 42%');
        expect(seen).toHaveLength(2);   // (the callback is for the start)
        await writeLines('{"status":{"seconds":9}}');
        expect(engine.status).toEqual({ seconds: 9 });
        child.emit('exit', 3);
        expect(engine.status).toBeUndefined();
        await writeLines(say('Too late'));
        expect(engine.status).toBeUndefined();
    });

    it('passes the progress of a prompt from the status on to its request', async () => {
        const starting = start();
        child.stdout.write(READY);
        const engine = await starting;
        const events = engine.generate([1], { maxNew: 1 });
        const first = events.next();
        await writeLines('{"status":{"seconds":1,"requests":[{"id":"r1","state":"waiting"}]}}',
            '{"status":{"seconds":2,"requests":[{"id":"r1","state":"reading","read":30,"total":90,"reused":10}]}}');
        expect((await first).value).toEqual({ type: 'progress', read: 30, total: 90, reused: 10 });
        await events.return(undefined);
        child.emit('exit', 0);
    });

    it('rejects work after the process has exited', async () => {
        const starting = start();
        child.stdout.write(READY);
        const engine = await starting;
        child.emit('exit', 0);
        await expect(engine.generate([1], { maxNew: 1 }).next()).rejects.toThrow('engine stopped');
        await expect(engine.getMemory()).rejects.toThrow('engine stopped');
    });

    /** Writes lines from the engine and waits until the Engine has read them. */
    async function writeLines(...lines: string[]) {
        child.stdout.write(lines.map(line => line + '\n').join(''));
        await new Promise(resolve => setImmediate(resolve));
    }
});

/** Starts the mock process used by these lifecycle checks. */
function start(options: StartOptions = {}) {
    return Engine.start({ exe: 'mock-engine', args: [], cwd: '.', env: {} }, { readyTimeoutS: 1, ...options });
}

/** The line of an engine that is ready. */
const READY = '{"ready":{"maxContext":8192,"info":{}}}\n';

/** Gets a status line that says the engine is `doing` something. */
function say(doing: string) {
    return JSON.stringify({ status: { seconds: 1, doing } });
}

/** Runs startup with `stderrLines`, exits with code 2, and checks the startup log in the error's details. */
async function expectEarlyExitLog(child: FakeChild, stderrLines: string[], expectedLog: string) {
    const starting = start();
    if (stderrLines.length)
        child.stderr.write(stderrLines.join('\n') + '\n');
    child.emit('exit', 2);
    await expect(starting).rejects.toMatchObject({
        message: expect.stringContaining('The engine stopped while starting'),
        log: expectedLog.split('\n'),
    });
}

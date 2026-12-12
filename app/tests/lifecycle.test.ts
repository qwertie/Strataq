import { EventEmitter } from 'node:events';
import { PassThrough } from 'node:stream';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { Engine } from '../src/engine/engine.ts';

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
        child.stdout.write('READY 8192 requests\n');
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
        child.stdout.write('READY 8192 requests\n');
        const engine = await starting;
        child.stderr.write('error: an earlier operation failed\n' + 'progress\n'.repeat(80));
        child.emit('exit', 3);
        expect(engine.problem).toBeDefined();
        expect(engine.describeStop('The engine stopped').message).toBe('The engine stopped (exit code 3).');
    });

    it('retains a fatal diagnostic after long cleanup output', async () => {
        const starting = start();
        child.stdout.write('READY 8192 requests\n');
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

    it('ignores loading status after a startup timeout while the process is still exiting', async () => {
        vi.useFakeTimers();
        try {
            child.kill.mockImplementation(() => true);
            const onStatus = vi.fn();
            const starting = start(onStatus);
            const rejected = expect(starting).rejects.toThrow('not ready after 1 s');
            await vi.advanceTimersByTimeAsync(1000);
            await rejected;
            child.stdout.write('STATUS Late loading update\n');
            expect(onStatus).not.toHaveBeenCalled();
            child.emit('exit', 0);
        } finally {
            vi.useRealTimers();
        }
    });

    it('stops an engine that has no request protocol', async () => {
        const starting = start();
        child.stdin.on('data', data => {
            if (data.toString().includes('QUIT'))
                child.emit('exit', 0);
        });
        child.stdout.write('READY 8192\n');
        await expect(starting).rejects.toThrow('too old');
    });

    it('does not run a request cancelled while waiting for a slot', async () => {
        const starting = start();
        child.stdout.write('READY 8192 requests\n');
        const engine = await starting;
        const first = engine.generate([1], { maxNew: 1 });
        const firstResult = first.next();
        await new Promise(resolve => setImmediate(resolve));
        const abort = new AbortController();
        const second = engine.generate([2], { maxNew: 1, signal: abort.signal }).next();
        const rejected = expect(second).rejects.toMatchObject({ name: 'AbortError' });
        abort.abort();
        child.stdout.write('R r1 DONE 1 1 1 1 length\n');
        await firstResult;
        await first.return(undefined);
        await rejected;
        expect(child.stdin.read()?.toString()).not.toContain('RUN r2');
        child.emit('exit', 0);
    });

    it('keeps the STATUS text the engine says while it loads, before READY and after it', async () => {
        const seen: (string | undefined)[] = [];
        const starting = start(status => seen.push(status));
        child.stdout.write("STATUS Reading the model's weights\nSTATUS Setting up the memory pools\n");
        child.stdout.write('READY 8192 requests\n');
        const engine = await starting;
        expect(seen).toEqual(["Reading the model's weights", 'Setting up the memory pools']);
        expect(engine.status).toBeUndefined();   // (READY ends the start's status)
        const lines: string[] = [];
        engine.on('line', (line: string) => lines.push(line));
        await writeLines('STATUS Loading the experts in the background: 42%', 'SOMETHING new');
        expect(engine.status).toBe('Loading the experts in the background: 42%');
        expect(lines).toEqual(['SOMETHING new']);
        await writeLines('STATUS');
        expect(engine.status).toBeUndefined();
        expect(seen).toHaveLength(2);   // (the callback is for the start)
        child.emit('exit', 0);
    });

    it('clears loading status on exit and ignores stdout that arrives afterwards', async () => {
        const starting = start();
        child.stdout.write('READY 8192 requests\n');
        const engine = await starting;
        await writeLines('STATUS Loading the experts: 42%');
        expect(engine.status).toBe('Loading the experts: 42%');
        child.emit('exit', 3);
        expect(engine.status).toBeUndefined();
        await writeLines('STATUS Loading the experts: 43%');
        expect(engine.status).toBeUndefined();
    });

    it('rejects work after the process has exited', async () => {
        const starting = start();
        child.stdout.write('READY 8192 requests\n');
        const engine = await starting;
        child.emit('exit', 0);
        await expect(engine.generate([1], { maxNew: 1 }).next()).rejects.toThrow('engine stopped');
    });

    /** Writes lines from the engine and waits until the Engine has read them. */
    async function writeLines(...lines: string[]) {
        child.stdout.write(lines.map(line => line + '\n').join(''));
        await new Promise(resolve => setImmediate(resolve));
    }
});

/** Starts the mock process used by these lifecycle checks. */
function start(onStatus?: (status: string | undefined) => void) {
    return Engine.start({ exe: 'mock-engine', args: [], cwd: '.', env: {} }, 1, onStatus);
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

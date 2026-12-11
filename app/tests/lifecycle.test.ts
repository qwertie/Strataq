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

    it('rejects work after the process has exited', async () => {
        const starting = start();
        child.stdout.write('READY 8192 requests\n');
        const engine = await starting;
        child.emit('exit', 0);
        await expect(engine.generate([1], { maxNew: 1 }).next()).rejects.toThrow('engine stopped');
    });
});

/** Starts the mock process used by these lifecycle checks. */
function start() {
    return Engine.start({ exe: 'mock-engine', args: [], cwd: '.', env: {} }, 1);
}

/** Runs startup with `stderrLines`, exits with code 2, and asserts the exact error message. */
async function expectEarlyExitLog(child: FakeChild, stderrLines: string[], expectedLog: string) {
    const starting = start();
    if (stderrLines.length)
        child.stderr.write(stderrLines.join('\n') + '\n');
    child.emit('exit', 2);
    await expect(starting).rejects.toMatchObject({
        message: `The engine stopped while starting (exit code 2).\n${expectedLog}`,
    });
}

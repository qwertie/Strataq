/** Tests the comparison's client and summary against a small server; no model runs.
 *      node --experimental-transform-types --test compare.test.ts */
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { type AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';

import { getArms, MODELS, type Arm } from './arms.ts';
import { formatSummary, interrupt, measureStart } from './compare.ts';
import { formatSpread, getRotated, measureAnswer, type Answer } from './measure.ts';

/** Runs `use` with the address of a server that sends each of `events`, 100 ms apart, to every request. */
async function withServer(events: (object | string)[], use: (url: string) => Promise<void>, status = 200) {
    const server = createServer(async (_, res) => {
        res.writeHead(status, { 'content-type': 'text/event-stream' });
        for (const e of events) {
            res.write(`data: ${typeof e === 'string' ? e : JSON.stringify(e)}\n\n`);
            await sleep(100);
        }
        res.end();
    }).listen(0, '127.0.0.1');
    await new Promise(resolve => server.once('listening', resolve));
    try {
        await use(`http://127.0.0.1:${(server.address() as AddressInfo).port}`);
    } finally {
        server.close();
    }
}

const say = (delta: object, finish_reason: string | null = null) => ({ choices: [{ delta, finish_reason }] });

test('times an answer from its first text, reasoning included', () => withServer([
    say({ role: 'assistant', content: '' }), say({ reasoning_content: 'Hm. ' }), say({ content: 'Hi' }),
    say({ content: '!' }), say({}, 'length'),
    { choices: [], usage: { prompt_tokens: 110, completion_tokens: 21,
        prompt_tokens_details: { cached_tokens: 10 } } },
    '[DONE]',
], async url => {
    const a = await measureAnswer(url, 'Hello', 21, {});
    assert.equal(a.start, 'Hm. Hi!');
    assert.equal(a.finish, 'length');
    assert.ok(a.firstTokenMs >= 90 && a.lastTokenMs - a.firstTokenMs >= 180, JSON.stringify(a));
    assert.equal(a.promptSpeed, 100 / a.firstTokenMs * 1000);          // the 10 reused tokens were not read
    assert.equal(a.answerSpeed, 20 / (a.lastTokenMs - a.firstTokenMs) * 1000);
}));

test('refuses an answer that cannot be measured', async () => {
    await withServer([say({ content: 'Hi' }), '[DONE]'],
        url => assert.rejects(measureAnswer(url, '', 1, {}), /no token counts/));
    await withServer([{ error: { message: 'out of memory' } }],
        url => assert.rejects(measureAnswer(url, '', 1, {}), /out of memory/));
    await withServer(['loading'], url => assert.rejects(measureAnswer(url, '', 1, {}), /HTTP 503/), 503);
});

test('every arm runs first once in as many rounds as there are arms', () => {
    assert.deepEqual([0, 1, 2, 3].map(round => getRotated(['a', 'b', 'c'], round).join('')),
        ['abc', 'bca', 'cab', 'abc']);
    assert.deepEqual(getRotated([], 1), []);
});

test('formats a median with its range', () => {
    assert.equal(formatSpread([30, 10, 20.04]), '20.0 (10.0-30.0)');
    assert.equal(formatSpread([300, 100]), '200 (100-300)');
    assert.equal(formatSpread([]), '-');
});

test('each model has the three programs, Mistral also everyday Strataq, and all arms the same context', () => {
    const arms = getArms({ models: '/m', work: '/w', checkout: '/c', port: 1 });
    assert.deepEqual(arms.map(a => `${a.model}/${a.program}`),
        [...MODELS.flatMap(m => ['strataq', 'strata', 'llama.cpp'].map(p => `${m}/${p}`)),
            'mistral/strataq-everyday']);
    for (const arm of arms.filter(a => !a.needs.some(file => file.endsWith('strata-qwen4.json'))))
        assert.ok([...arm.command, ...arm.config?.args ?? []].includes('32768'), arm.command.join(' '));
});

test('the summary shows medians and warns of what makes arms unlike', () => {
    const answer = (more: Partial<Answer>): Answer => ({ promptTokens: 100, reusedTokens: 0, answerTokens: 512,
        firstTokenMs: 1, lastTokenMs: 2, promptSpeed: 500, answerSpeed: 50, finish: 'length', hash: '', start: '',
        ...more });
    const start = (arm: string, answers: Record<string, Answer>, error?: string) => ({ arm, round: 0, date: '',
        engineSha256: '', command: [], answers, error });
    const summary = formatSummary([
        start('mistral/strataq', { a: answer({ answerSpeed: 60 }) }),
        start('mistral/strata', { a: answer({ promptTokens: 200, reusedTokens: 64, finish: 'stop' }) }),
        start('mistral/llama.cpp', {}, 'no memory'),
    ], [{ name: 'a', prompt: '', maxTokens: 512 }]);
    assert.match(summary, /\| a, answer tok\/s \| 60\.0 \(60\.0-60\.0\) \| 50\.0 \(50\.0-50\.0\) \| - \|/);
    for (const warning of [/differ in tokens/, /strata a: 64 prompt tokens were reused/, /ended early/,
        /llama\.cpp, round 1, failed: no memory/])
        assert.match(summary, warning);
});

/** Runs measureStart on a program given as JavaScript. */
async function startProgram(code: string) {
    const work = mkdtempSync(path.join(os.tmpdir(), 'compare-test-'));
    const arm: Arm = { program: 'llama.cpp', model: 'mistral', engine: process.execPath, needs: [],
        command: [process.execPath, '-e', code] };
    // An nvidia-smi that always tells the same, so that no other program's graphics memory holds up the test
    writeFileSync(path.join(work, 'nvidia-smi'), '#!/bin/sh\ncase $1 in *index*) echo 0, 9;; *) echo 9;; esac\n',
        { mode: 0o755 });
    const oldPath = process.env.PATH;
    process.env.PATH = `${work}:${oldPath}`;
    try {
        return await measureStart(arm, 0, [{ name: 'a', prompt: 'Hi', maxTokens: 5 }],
            { models: '', work, checkout: '', port: 8097 });
    } finally {
        process.env.PATH = oldPath;
        rmSync(work, { recursive: true });
    }
}

test('measures a server that loads for a while, and ends it with an engine in its own process group', async () => {
    const start = await startProgram(`
        const engine = require('node:child_process').spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'],
            { detached: true });
        const chunk = o => 'data: ' + JSON.stringify(o) + '\\n\\n';
        setTimeout(() => require('node:http').createServer((_, res) => {
            res.write(chunk({ choices: [{ delta: { content: String(engine.pid) } }] }));
            setTimeout(() => res.end(chunk({ choices: [{ delta: { content: ' ' }, finish_reason: 'length' }],
                usage: { prompt_tokens: 3, completion_tokens: 5 } })), 50);
        }).listen(8097, '127.0.0.1'), 1500);`);
    assert.equal(start.error, undefined);
    assert.ok(start.loadSeconds! >= 1.5);
    assert.equal(start.answers.a.answerTokens, 5);
    assert.throws(() => process.kill(Number(start.answers.a.start), 0), /ESRCH/);
});

test('keeps a start that failed', async () => {
    const start = await startProgram('process.exit(3)');
    assert.match(start.error!, /ended while loading \(3\)/);
    assert.deepEqual(start.answers, {});
});

test('gives up on a server that could not load its model', async () => {
    const start = await startProgram(`require('node:http').createServer((_, res) => {
        res.writeHead(503).end('No model is loaded.');
    }).listen(8097, '127.0.0.1');`);
    assert.match(start.error!, /could not load the model/);
});

// (the last test, because an interrupt cannot be taken back)
test('Ctrl+C ends the server in the middle of an answer', async () => {
    setTimeout(() => interrupt.abort(new Error('Stopped by SIGINT.')), 3000);
    const start = await startProgram(`require('node:http').createServer((_, res) => {
        res.write('data: {}\\n\\n');
    }).listen(8097, '127.0.0.1');`);
    assert.equal(start.error, 'Stopped by SIGINT.');
    await assert.rejects(fetch('http://127.0.0.1:8097'));
});

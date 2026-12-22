// @vitest-environment jsdom
import { describe, expect, it } from 'vitest';

import { type RequestSummary, type ServerStatus } from '../src/base/monitor-types.ts';
import { describeActivity } from '../src/ui/data/engine-activity.ts';
import { sumSpeeds } from '../src/ui/data/speed-figures.ts';

const MODEL = { config: 'm', modelName: 'M', family: 'qwen', maxContext: 4096, info: {} };
const STATUS: ServerStatus = { model: { ...MODEL, engine: { seconds: 1 } }, active: [], finishedDownloads: 0,
    apiBase: '' };

describe('describeActivity', () => {
    it.each<[string, Partial<ServerStatus>, object]>([
        ['nothing loaded', { model: undefined }, { state: 'off', text: 'No model is loaded' }],
        ['a failed load', { model: undefined, modelError: { message: 'No room.' } },
            { state: 'problem', detail: 'No room.' }],
        ['a load with a known size', { loading: 'm', loadingStep: 'Loading the experts: 42%' },
            { state: 'busy', fraction: 0.42 }],
        ['a cancelled load', { loading: 'm', isCancelling: true }, { text: 'Cancelling…' }],
        ['an idle model', {}, { state: 'ready', text: 'Ready' }],
        ['a prompt', { active: [makeRequest({ state: 'reading', read: 100, promptTokens: 400 })] },
            { text: 'Reading the prompt', fraction: 0.25, detail: '100 of 400 tokens' }],
        ['a prompt that waits for the experts', {
            active: [makeRequest({ state: 'reading', read: 0, promptTokens: 400 })],
            model: { ...MODEL, engine: { seconds: 1, doing: 'Loading the experts in the background: 42%' } } },
            { detail: '0 of 400 tokens · Loading the experts in the background: 42%' }],
        ['answers', { active: [makeRequest({ outputTokens: 5 }), makeRequest({ outputTokens: 7 })] },
            { text: 'Writing 2 answers', detail: '12 tokens' }],
        ['a change that waits', { active: [makeRequest({ outputTokens: 5 })],
            model: { ...MODEL, engine: { seconds: 1, waiting: 1 } } },
            { detail: '5 tokens · a change waits for this step' }],
        ['a step that hangs',
            { active: [makeRequest({})], model: { ...MODEL, engine: { seconds: 1, stepMs: 30_000 } } },
            { state: 'problem', text: expect.stringContaining('No progress for 30') }],
    ])('describes %s', (_, change, expected) => {
        expect(describeActivity({ ...STATUS, ...change }, true, sumSpeeds([]))).toMatchObject(expected);
    });

    it('says first that the server is gone', () => {
        expect(describeActivity(STATUS, false, sumSpeeds([]))).toMatchObject({ state: 'problem' });
    });
});

function makeRequest(change: Partial<RequestSummary>): RequestSummary {
    return { id: 'r', path: '/v1', startedAt: 0, state: 'generating', stream: true, ...change };
}

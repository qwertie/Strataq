// @vitest-environment jsdom
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { type ServerStatus } from '../src/base/monitor-types.ts';
import { server$, useStatsPolling } from '../src/ui/data/server.ts';

describe('useStatsPolling', () => {
    let root: Root | undefined;
    afterEach(async () => {
        await act(async () => root?.unmount());
        root = undefined;
        server$.status.set(undefined);
        server$.stats.set([]);
        vi.unstubAllGlobals();
    });

    it.each(['unload', 'switch', 'reload', 'unmount'] as const)(
        'ignores an in-flight response after %s', async change => {
            let finish!: (response: Response) => void;
            vi.stubGlobal('fetch', vi.fn(() => new Promise<Response>(resolve => { finish = resolve; })));
            const status: ServerStatus = {
                model: { config: 'first', modelName: 'First', family: 'qwen', maxContext: 4096,
                    info: {}, caps: [] },
                active: [], finishedDownloads: 0, apiBase: 'http://127.0.0.1:8080/v1',
            };
            server$.status.set(status);
            root = createRoot(document.createElement('div'));
            await act(async () => root!.render(<PollStats/>));
            const finishOld = finish;
            await act(async () => {
                if (change === 'unmount') {
                    root!.unmount();
                    root = undefined;
                } else {
                    server$.status.set(change === 'unload' ? { ...status, model: undefined }
                        : change === 'reload' ? { ...status, loading: 'first' }
                        : { ...status, model: { ...status.model!, config: 'second' } });
                }
            });
            await act(async () => finishOld(new Response(JSON.stringify([{ seconds: 100 }]))));
            expect(server$.stats.get()).toEqual([]);
            if (change === 'switch' || change === 'reload') {
                await act(async () => finish(new Response(JSON.stringify([{ seconds: 200 }]))));
                expect(server$.stats.get()).toEqual([{ seconds: 200 }]);
            }
        });

    it('does not request stats without a loaded model', async () => {
        const fetch = vi.fn();
        vi.stubGlobal('fetch', fetch);
        server$.status.set(undefined);
        root = createRoot(document.createElement('div'));
        await act(async () => root!.render(<PollStats/>));
        expect(fetch).not.toHaveBeenCalled();
    });
});

function PollStats() {
    useStatsPolling();
    return null;
}

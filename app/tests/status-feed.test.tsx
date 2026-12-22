// @vitest-environment jsdom
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
import { EventEmitter } from 'node:events';
import { type ServerResponse } from 'node:http';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { type EngineStatus } from '../src/base/engine-types.ts';
import { type ServerStatus, type StatusFeedEvent } from '../src/base/monitor-types.ts';
import { StatusFeed } from '../src/server/status-feed.ts';
import { server$, useStatusFeed } from '../src/ui/data/server.ts';

afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
});

describe('StatusFeed', () => {
    it('sends the history once, then the status at each change and each second, until the page closes', () => {
        vi.useFakeTimers();
        const feed = new StatusFeed(() => makeStatus(5), () => [{ seconds: 4 }, { seconds: 5 }]);
        const page = makeResponse();
        feed.add(page as unknown as ServerResponse);
        expect(getEvents(page)).toEqual([{ status: makeStatus(5), history: [{ seconds: 4 }, { seconds: 5 }] }]);
        feed.push();
        expect(getEvents(page).at(-1)).toEqual({ status: makeStatus(5) });
        vi.advanceTimersByTime(3000);
        expect(getEvents(page)).toHaveLength(5);
        page.writableNeedDrain = true;
        vi.advanceTimersByTime(3000);
        expect(getEvents(page)).toHaveLength(5);
        page.emit('close');
        expect(vi.getTimerCount()).toBe(0);
    });
});

describe('useStatusFeed', () => {
    let root: Root | undefined;
    afterEach(async () => {
        await act(async () => root?.unmount());
        server$.status.set(undefined);
        server$.history.set([]);
    });

    it('keeps the engine\'s statuses, and starts again when another engine reports', async () => {
        const feeds = await showFollower();
        await send(feeds[0], { status: makeStatus(5), history: [{ seconds: 4 }, { seconds: 5 }] });
        await send(feeds[0], { status: makeStatus(5) });
        await send(feeds[0], { status: makeStatus(6) });
        expect(getSeconds()).toEqual([4, 5, 6]);
        await send(feeds[0], { status: makeStatus(1) });
        expect(getSeconds()).toEqual([1]);
        await send(feeds[0], { status: { ...makeStatus(2), model: undefined } });
        expect(getSeconds()).toEqual([]);
    });

    it('reads an event that arrives in pieces', async () => {
        const feeds = await showFollower();
        const bytes = encode({ status: { ...makeStatus(5), apiBase: 'http://ü' } });
        for (let i = 0; i < bytes.length; i += 7)
            await act(async () => feeds[0].enqueue(bytes.slice(i, i + 7)));
        expect(server$.status.apiBase.get()).toBe('http://ü');
    });

    it('connects again when the feed ends or falls silent, and says that the server is gone meanwhile', async () => {
        vi.useFakeTimers();
        const feeds = await showFollower();
        await send(feeds[0], { status: makeStatus(5) });
        await act(async () => vi.advanceTimersByTimeAsync(4500));
        expect(server$.connected.get()).toBe(false);
        await act(async () => vi.advanceTimersByTimeAsync(1000));
        expect(feeds).toHaveLength(2);
        await send(feeds[1], { status: makeStatus(9) });
        expect(server$.connected.get()).toBe(true);
        await act(async () => feeds[1].close());
        await act(async () => vi.advanceTimersByTimeAsync(1000));
        expect(feeds).toHaveLength(3);
    });

    it('gives up a connection that gets no answer', async () => {
        vi.useFakeTimers();
        const fetch = vi.fn((_url: string, options: RequestInit) => new Promise<Response>((_, reject) =>
            options.signal!.addEventListener('abort', () => reject(options.signal!.reason))));
        vi.stubGlobal('fetch', fetch);
        root = createRoot(document.createElement('div'));
        await act(async () => root!.render(<Follower/>));
        await act(async () => vi.advanceTimersByTimeAsync(4500));
        expect(server$.connected.get()).toBe(false);
        await act(async () => vi.advanceTimersByTimeAsync(1000));
        expect(fetch).toHaveBeenCalledTimes(2);
    });

    /** Shows a component that follows the status feed. Returns the feeds it opened, which grow as it connects. */
    async function showFollower() {
        const feeds: ReadableStreamDefaultController<Uint8Array>[] = [];
        vi.stubGlobal('fetch', async (_url: string, options: RequestInit) =>
            new Response(new ReadableStream<Uint8Array>({
                start(feed) {
                    feeds.push(feed);
                    options.signal!.addEventListener('abort', () => feed.error(options.signal!.reason));
                },
            })));
        root = createRoot(document.createElement('div'));
        await act(async () => root!.render(<Follower/>));
        return feeds;
    }

    const getSeconds = () => server$.history.get().map(s => s.seconds);
});

function Follower() {
    useStatusFeed();
    return null;
}

async function send(feed: ReadableStreamDefaultController<Uint8Array>, event: StatusFeedEvent) {
    await act(async () => feed.enqueue(encode(event)));
}

function encode(event: StatusFeedEvent) {
    return new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`);
}

function makeStatus(seconds: number): ServerStatus {
    const engine: EngineStatus = { seconds };
    return { model: { config: 'm', modelName: 'M', family: 'qwen', maxContext: 4096, info: {}, engine },
        active: [], finishedDownloads: 0, apiBase: 'http://127.0.0.1:8080/v1' };
}

/** Makes a response that keeps what is written to it. */
function makeResponse() {
    return Object.assign(new EventEmitter(), { written: '', writableNeedDrain: false, writeHead() { return this; }, flushHeaders() {}, end() {},
        write(text: string) { this.written += text; return true; } });
}

function getEvents(page: { written: string }): StatusFeedEvent[] {
    return page.written.split('\n\n').filter(Boolean).map(e => JSON.parse(e.slice('data: '.length)));
}

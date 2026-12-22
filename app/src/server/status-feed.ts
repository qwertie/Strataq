import { type ServerResponse } from 'node:http';

import { type EngineStatus } from '../base/engine-types.ts';
import { STATUS_FEED_INTERVAL_MS, type ServerStatus, type StatusFeedEvent } from '../base/monitor-types.ts';
import { EventStream } from './http.ts';

/** Sends the server's status to every open page as server-sent events (`GET /api/events`): when it changes (`push`),
 *  and every second anyway, so that a page can tell a quiet server from one it lost. */
export class StatusFeed {
    private readonly streams = new Set<EventStream>();
    private timer?: NodeJS.Timeout;

    /** `getStatus` gets what to send, and `getHistory` the engine statuses of the last minutes, which a page gets
     *  once, when it connects. */
    constructor(private readonly getStatus: () => ServerStatus, private readonly getHistory: () => EngineStatus[]) {}

    /** Starts sending to the page that asked with `res`, until it closes. */
    add(res: ServerResponse) {
        const stream = new EventStream(res);
        stream.send({ status: this.getStatus(), history: this.getHistory() } satisfies StatusFeedEvent);
        this.streams.add(stream);
        this.timer ??= setInterval(() => this.push(), STATUS_FEED_INTERVAL_MS);
        res.once('close', () => {
            this.streams.delete(stream);
            if (!this.streams.size)
                this.stopTimer();
        });
    }

    /** Sends the status now, but not to a page that is behind: a later one will do for it. */
    push = () => {
        if (!this.streams.size)
            return;
        const event = JSON.stringify({ status: this.getStatus() } satisfies StatusFeedEvent);
        for (const stream of this.streams) {
            if (!stream.isBehind)
                stream.send(event);
        }
        this.timer?.refresh();
    };

    /** Ends every page's stream, before the server exits. */
    close() {
        this.stopTimer();
        for (const stream of this.streams)
            stream.end();
    }

    private stopTimer() {
        clearInterval(this.timer);
        this.timer = undefined;
    }
}

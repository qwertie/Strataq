import { IncomingMessage, ServerResponse } from 'node:http';
import { Socket } from 'node:net';
import { describe, expect, it, vi } from 'vitest';

import { EventStream, Router } from '../src/server/http.ts';

describe('HTTP failures', () => {
    it('answers malformed route escapes with a client error', async () => {
        const req = Object.assign(new IncomingMessage(new Socket()), { method: 'GET', url: '/api/model-configs/%zz' });
        const res = new ServerResponse(req);
        const handler = vi.fn();
        const router = new Router().add('GET', '/api/model-configs/:name', handler);
        await expect(router.handle(req, res)).resolves.toBe(true);
        expect(res.statusCode).toBe(400);
        expect(handler).not.toHaveBeenCalled();
    });

    it('clears stream keepalives when a client disconnects', () => {
        vi.useFakeTimers();
        try {
            const res = new ServerResponse(new IncomingMessage(new Socket()));
            new EventStream(res);
            expect(vi.getTimerCount()).toBe(1);
            res.emit('close');
            expect(vi.getTimerCount()).toBe(0);
        } finally {
            vi.useRealTimers();
        }
    });
});

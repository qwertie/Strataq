// @vitest-environment jsdom
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { afterAll, describe, expect, it, vi } from 'vitest';

import { callApi } from '../src/ui/data/server.ts';
import { ApiKeyDialog } from '../src/ui/parts/ApiKeyDialog.tsx';

describe('ApiKeyDialog', () => {
    afterAll(() => vi.unstubAllGlobals());

    it('asks once for the key that the server wants, keeps it and sends the requests again', async () => {
        const sent: (string | undefined)[] = [];
        vi.stubGlobal('fetch', async (_url: string, init?: { headers?: Record<string, string> }) => {
            const auth = init?.headers?.Authorization;
            sent.push(auth);
            return new Response('{}', { status: auth === 'Bearer secret' ? 200 : 401 });
        });
        const root = document.createElement('div');
        document.body.append(root);
        await act(async () => createRoot(root).render(<ApiKeyDialog/>));
        const calls = Promise.all([callApi('GET', '/api/status'), callApi('GET', '/api/network')]);
        await act(() => new Promise(resolve => setTimeout(resolve, 20)));
        expect(document.querySelectorAll('[role="dialog"]')).toHaveLength(1);

        const input = root.querySelector('input')!;
        await act(async () => {
            Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, ' secret ');
            input.dispatchEvent(new Event('input', { bubbles: true }));
        });
        await act(async () => [...root.querySelectorAll('button')].find(b => b.textContent === 'Use this key')!
            .click());
        await calls;
        expect(sent).toEqual([undefined, undefined, 'Bearer secret', 'Bearer secret']);
        expect(localStorage.getItem('strataq.apiKey')).toBe('secret');
        expect(document.querySelectorAll('[role="dialog"]')).toHaveLength(0);
    });
});

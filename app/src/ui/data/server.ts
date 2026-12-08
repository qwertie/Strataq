import { observable } from '@legendapp/state';
import { useEffect } from 'react';

import { type ServerStatus } from '../../base/monitor-types.ts';
import { type ModelConfigEntry, type ModelConfigList } from '../../base/model-configs.ts';

/** What the UI knows about the server: its status (polled every second) and the model configuration files. */
export const server$ = observable({
    status: undefined as ServerStatus | undefined,
    /** False while the server cannot be reached. */
    connected: true,
    configs: [] as ModelConfigEntry[],
    /** The downloaded models that no model configuration names (ModelConfigList.unconfigured). */
    unconfiguredModels: [] as string[],
    userDataFolder: '',
});

/** Calls the server's API and returns its JSON answer. Throws an `Error` with the server's message on failure.
 *  Sends the API key the reader entered on the About tab, which only clients on other computers need. */
export async function callApi<T>(method: string, url: string, body?: unknown): Promise<T> {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    const key = getApiKey();
    if (key)
        headers.Authorization = `Bearer ${key}`;
    const res = await fetch(url, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
    const json = await res.json().catch(() => ({}));
    if (!res.ok)
        throw new Error(json?.error?.message ?? `${res.status} ${res.statusText}`);
    return json as T;
}

/** Re-reads the list of model configurations. */
export async function refreshModelConfigs() {
    const r = await callApi<ModelConfigList>('GET', '/api/model-configs');
    server$.configs.set(r.configs);
    server$.unconfiguredModels.set(r.unconfigured);
    server$.userDataFolder.set(r.folder);
}

/** Keeps `server$.status` current while the app runs. */
export function useStatusPolling() {
    usePolling(async () => {
        try {
            server$.status.set(await callApi<ServerStatus>('GET', '/api/status'));
            server$.connected.set(true);
        } catch {
            server$.connected.set(false);
        }
    }, 1000, []);
}

/** Calls `poll` now and then every `intervalMs` while the calling component is shown (and `deps` unchanged). */
export function usePolling(poll: () => Promise<unknown>, intervalMs: number, deps: unknown[]) {
    useEffect(() => {
        let stopped = false, timer: number | undefined;
        const run = async () => {
            await poll().catch(() => {});
            if (!stopped)
                timer = window.setTimeout(run, intervalMs);
        };
        void run();
        return () => {
            stopped = true;
            clearTimeout(timer);
        };
    }, deps);
}

export function getApiKey(): string {
    try {
        return localStorage.getItem(API_KEY_STORAGE) ?? '';
    } catch {
        return '';
    }
}

export function setApiKey(key: string) {
    try {
        localStorage.setItem(API_KEY_STORAGE, key);
    } catch { /* not kept: storage is off in this browser */ }
}

const API_KEY_STORAGE = 'strataq.apiKey';

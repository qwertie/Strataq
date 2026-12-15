import type { ModelInfo } from '../types.js';

/** `models` option of the built-in providers: models to offer besides the default `model`, or
 *  `'fetch'` to list the server's models. */
export type ProviderModels = readonly (string | ModelInfo)[] | 'fetch';

/** Lists `options.models` (fetched with `fetchModels` for `'fetch'`), with `options.model` first
 *  if absent and marked as the default. */
export async function listProviderModels(
    options: { model: string; models?: ProviderModels },
    fetchModels: () => Promise<ModelInfo[]>,
): Promise<ModelInfo[]> {
    const listed = options.models === 'fetch'
        ? await fetchModels()
        : (options.models ?? []).map(model => (typeof model === 'string' ? { id: model } : model));
    const models = listed.some(model => model.id === options.model) ? listed : [{ id: options.model }, ...listed];
    return models.map(model => (model.id === options.model ? { ...model, isDefault: true } : model));
}

/** Fetches JSON from `url`, throwing on an HTTP error status. */
export async function fetchJson<T>(fetchFn: typeof globalThis.fetch, url: string, init: RequestInit): Promise<T> {
    const res = await fetchFn(url, init);
    if (!res.ok) {
        throw new Error(`Request to ${url} failed (${res.status}): ${res.statusText}`);
    }
    return await res.json() as T;
}

/** Joins `baseUrl` and `path` with exactly one slash between them. */
export function joinUrl(baseUrl: string, path: string): string {
    const cleanBase = baseUrl.replace(/\/+$/, '');
    const cleanPath = path.startsWith('/') ? path : `/${path}`;
    return `${cleanBase}${cleanPath}`;
}

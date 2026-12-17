// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest';

import { DEFAULT_SETTINGS } from '../shared/api.js';
import { loadSettings } from './DemoApp.js';

afterEach(() => vi.unstubAllGlobals());

it('Bug_2026_12_demoSettingsMigration retains the API and harnesses saved in the flat format', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({
        apiKind: 'openai',
        apiBaseUrl: 'http://localhost:8080/v1',
        apiKey: 'test-key',
        apiModel: 'local-model',
        apiSubagents: false,
        hostedHarnesses: ['codex'],
    }))));

    expect(await loadSettings()).toEqual({
        harnesses: ['codex', 'openai'],
        openai: { baseUrl: 'http://localhost:8080/v1', apiKey: 'test-key', model: 'local-model', subagents: false },
        anthropic: DEFAULT_SETTINGS.anthropic,
    });
});

it('loads both API configurations in the current format', async () => {
    const saved = { ...DEFAULT_SETTINGS, harnesses: ['openai', 'anthropic'] };
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(saved))));
    expect(await loadSettings()).toEqual(saved);
});

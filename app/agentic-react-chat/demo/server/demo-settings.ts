import { readFile } from 'node:fs/promises';
import path from 'node:path';

import {
    CLAUDE_CODE_ICON, CODEX_ICON, makeAnthropicProvider, makeApiHarness, makeOpenAIProvider, type AgentHarness,
    type HarnessBilling, type InferenceProvider,
} from 'agentic-react-chat';
import { makeClaudeCodeHarness, makeCodexHarness, makeDiskFiles } from 'agentic-react-chat/backend';

import {
    API_HARNESSES, DEFAULT_SETTINGS, type ApiHarnessId, type ApiSettings, type DemoSettings,
} from '../shared/api.js';

/** Reads the demo's settings from `file`, giving the defaults for those it lacks. */
export async function loadDemoSettings(file: string): Promise<DemoSettings> {
    const text = await readFile(file, 'utf8').catch(() => '{}');
    const saved = JSON.parse(text) as Partial<DemoSettings> & LegacyDemoSettings;
    const legacyApi = saved.apiKind === 'openai' || saved.apiKind === 'anthropic' ? saved.apiKind : undefined;
    const legacySettings: ApiSettings = {
        baseUrl: saved.apiBaseUrl ?? '', apiKey: saved.apiKey ?? '',
        model: saved.apiModel ?? '', subagents: saved.apiSubagents ?? true,
    };
    return {
        harnesses: saved.harnesses ?? [
            ...(saved.hostedHarnesses ?? DEFAULT_SETTINGS.harnesses), ...(legacyApi ? [legacyApi] : []),
        ],
        openai: { ...DEFAULT_SETTINGS.openai, ...(legacyApi === 'openai' ? legacySettings : {}), ...saved.openai },
        anthropic: { ...DEFAULT_SETTINGS.anthropic, ...(legacyApi === 'anthropic' ? legacySettings : {}),
            ...saved.anthropic },
    };
}

export async function saveDemoSettings(file: string, settings: DemoSettings): Promise<void> {
    const text = JSON.stringify(settings, null, 2);
    await makeDiskFiles(path.dirname(file)).write(path.basename(file), new TextEncoder().encode(text));
}

/** Makes the harnesses of the agent CLIs, which run in `cwd` unless a conversation names a folder. */
export function makeCliHarnesses(cwd: string): AgentHarness[] {
    return [
        { ...makeClaudeCodeHarness({ cwd }), icon: CLAUDE_CODE_ICON },
        { ...makeCodexHarness({ cwd }), icon: CODEX_ICON },
    ];
}

/** Lists the harnesses that `settings` offer: the inference APIs first, then those of `clis` (all
 *  of them if `settings` offer nothing, since a chat needs at least one harness). */
export function listHarnesses(settings: DemoSettings, clis: readonly AgentHarness[]): AgentHarness[] {
    const apis = API_HARNESSES.filter(api => settings.harnesses.includes(api.id)).map(api => makeApiHarness(
        makeProvider(api.id, settings),
        { name: api.name, subagents: settings[api.id].subagents, billing: guessBilling(settings[api.id].baseUrl) },
    ));
    const offered = [...apis, ...clis.filter(harness => settings.harnesses.includes(harness.id))];
    return offered.length ? offered : [...clis];
}

/** Guesses that an API on this computer (e.g. llama.cpp) is free, and any other one isn't. */
function guessBilling(baseUrl: string): HarnessBilling {
    const host = URL.parse(baseUrl)?.hostname;
    return host === 'localhost' || host === '127.0.0.1' || host === '[::1]'
        ? { kind: 'unmetered', label: baseUrl }
        : { kind: 'metered' };
}

function makeProvider(id: ApiHarnessId, settings: DemoSettings): InferenceProvider {
    const api = settings[id];
    const common = { id, apiKey: api.apiKey || undefined, model: api.model, models: 'fetch' as const };
    return id === 'openai'
        ? makeOpenAIProvider({ ...common, baseUrl: api.baseUrl })
        : makeAnthropicProvider({ ...common, baseUrl: api.baseUrl || 'https://api.anthropic.com' });
}

/** The settings file format for demo versions that offer a single inference API. */
interface LegacyDemoSettings {
    apiKind?: 'none' | ApiHarnessId;
    apiBaseUrl?: string;
    apiKey?: string;
    apiModel?: string;
    apiSubagents?: boolean;
    hostedHarnesses?: string[];
}

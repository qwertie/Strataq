import { useMemo, useRef, useState } from 'react';
import {
    AgentChat, autoTheme, CLAUDE_CODE_ICON, CODEX_ICON, makeAnthropicProvider, makeApiHarness, makeHtmlPreviewPlugin,
    makeOpenAIProvider, makeQuestionPlugin, makeRemoteHarnesses, makeRemoteStore, makeRemoteTerminals,
    makeRemoteWorkspacePlugin, type AgentHarness, type HarnessBilling, type InferenceProvider,
} from 'agentic-react-chat';

import {
    API_HARNESSES, API_PATHS, DEFAULT_SETTINGS, HOSTED_HARNESSES,
    type ApiHarnessId, type ApiSettings, type DemoSettings,
} from '../shared/api.js';
import { DemoSettingsNotes, makeDemoSettingsTabs } from './DemoSettingsTabs.js';

const store = makeRemoteStore({ url: API_PATHS.threads });
const terminals = makeRemoteTerminals({ url: getSocketUrl(API_PATHS.terminals) });
const plugins = [makeRemoteWorkspacePlugin({ baseUrl: API_PATHS.workspace }), makeQuestionPlugin(),
    makeHtmlPreviewPlugin()];

/** The demo page: an `AgentChat` whose harnesses, conversations and working folders are on the
 *  demo server, plus the inference APIs enabled in the demo's settings. */
export function DemoApp(p: { initialSettings: DemoSettings }) {
    const [settings, setSettings] = useState(p.initialSettings);
    // Edits apply when the user leaves Settings (`DemoSettingsNotes`)
    const [draft, setDraft] = useState(settings);
    const latestDraft = useRef(draft);
    const harnesses = useMemo(() => makeHarnesses(settings), [settings]);
    return (
        <AgentChat
            harnesses={harnesses}
            store={store}
            plugins={plugins}
            terminals={terminals}
            theme={autoTheme}
            renderSettings={items => (
                <>
                    {items}
                    <DemoSettingsNotes settings={draft} onExit={() => applySettings(latestDraft.current)} />
                </>
            )}
            renderSettingsTabs={tabs => makeDemoSettingsTabs(tabs, { settings: draft, change: changeDraft })}
        />
    );

    function changeDraft(changes: Partial<DemoSettings>) {
        latestDraft.current = { ...latestDraft.current, ...changes };
        setDraft(latestDraft.current);
    }

    function applySettings(next: DemoSettings) {
        if (JSON.stringify(next) !== JSON.stringify(settings)) {
            setSettings(next);
            // keepalive lets the request finish when the user leaves the page
            void fetch(API_PATHS.settings, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(next),
                keepalive: true,
            })
                .then(async res => res.ok || Promise.reject(new Error(await res.text())))
                .catch(error => alert(`Could not save the demo settings. ${error}`));
        }
    }
}

/** Gets the settings saved on the demo server. */
export async function loadSettings(): Promise<DemoSettings> {
    const res = await fetch(API_PATHS.settings);
    const saved: Partial<DemoSettings> & LegacyDemoSettings = res.ok ? await res.json() : {};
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

const HOSTED_ICONS: Record<typeof HOSTED_HARNESSES[number]['id'], string> = {
    'claude-code': CLAUDE_CODE_ICON,
    codex: CODEX_ICON,
};

/** Makes the harnesses that `settings` offer: the API harnesses first, then the hosted ones (all
 *  of them if `settings` offer none, since a chat needs at least one). */
function makeHarnesses(settings: DemoSettings): AgentHarness[] {
    const apis = API_HARNESSES.filter(api => settings.harnesses.includes(api.id)).map(api => makeApiHarness(
        makeProvider(api.id, settings),
        { name: api.name, subagents: settings[api.id].subagents, billing: guessBilling(settings[api.id].baseUrl) },
    ));
    const hosted = HOSTED_HARNESSES.filter(harness => settings.harnesses.includes(harness.id));
    return [
        ...apis,
        ...makeRemoteHarnesses({
            url: getSocketUrl(API_PATHS.harnesses),
            harnesses: (hosted.length || apis.length ? hosted : HOSTED_HARNESSES)
                .map(harness => ({ ...harness, icon: HOSTED_ICONS[harness.id] })),
        }),
    ];
}

/** Guesses that an API on this computer (e.g. llama.cpp) is free, and any other one isn't. */
function guessBilling(baseUrl: string): HarnessBilling {
    const host = URL.parse(baseUrl)?.hostname;
    return host === 'localhost' || host === '127.0.0.1' || host === '[::1]'
        ? { kind: 'unmetered', label: baseUrl }
        : { kind: 'metered' };
}

function getSocketUrl(path: string): string {
    return `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}${path}`;
}

function makeProvider(id: ApiHarnessId, settings: DemoSettings): InferenceProvider {
    const api = settings[id];
    const common = { id, apiKey: api.apiKey || undefined, model: api.model, models: 'fetch' as const };
    return id === 'openai'
        ? makeOpenAIProvider({ ...common, baseUrl: api.baseUrl })
        : makeAnthropicProvider({
            ...common,
            baseUrl: api.baseUrl || 'https://api.anthropic.com',
            // Anthropic refuses calls from browsers without this
            headers: { 'anthropic-dangerous-direct-browser-access': 'true' },
        });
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

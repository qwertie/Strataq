// Types and constants that both the demo server and the demo page use. Keep code out of here.

/** Paths of the demo server's API. */
export const API_PATHS = {
    /** POST: a `ThreadStoreRequest` (`makeRemoteStore`). */
    threads: '/api/threads',
    /** GET and PUT: the page's `DemoSettings`. */
    settings: '/api/settings',
    /** WebSocket of the harness host (`makeRemoteHarnesses`). */
    harnesses: '/api/harnesses',
    /** WebSocket of the terminal host (`makeRemoteTerminals`). */
    terminals: '/api/terminals',
    /** Base of the remote workspace routes (`makeRemoteWorkspacePlugin`'s `baseUrl`). */
    workspace: '/api/agent',
} as const;

/** The harnesses that the demo server hosts, by id, with their `AgentHarness.signInCommand`. */
export const HOSTED_HARNESSES = [
    { id: 'claude-code', name: 'Claude Code', signInCommand: 'claude auth login' },
    { id: 'codex', name: 'Codex', signInCommand: 'codex login' },
] as const;

/** The inference APIs that the page can call, by the id of their harness. */
export const API_HARNESSES = [
    { id: 'openai', name: 'OpenAI-compatible API' },
    { id: 'anthropic', name: 'Anthropic API' },
] as const;

/** Identifies an inference API's harness and its saved settings. */
export type ApiHarnessId = typeof API_HARNESSES[number]['id'];

/** Settings of an inference API. */
export interface ApiSettings {
    /** e.g. `http://127.0.0.1:8080/v1` for llama.cpp's OpenAI-compatible API. */
    baseUrl: string;
    apiKey: string;
    model: string;
    /** Whether the API harness offers the `spawn_agent` tool. */
    subagents: boolean;
}

/** Settings of the demo page, which the server keeps in `settings.json` in its data folder. */
export interface DemoSettings extends Record<ApiHarnessId, ApiSettings> {
    /** Ids of the harnesses (hosted and API) that the page offers. */
    harnesses: string[];
}

const DEFAULT_API_SETTINGS: ApiSettings = { baseUrl: '', apiKey: '', model: '', subagents: true };

export const DEFAULT_SETTINGS: DemoSettings = {
    harnesses: HOSTED_HARNESSES.map(harness => harness.id),
    openai: DEFAULT_API_SETTINGS,
    anthropic: DEFAULT_API_SETTINGS,
};

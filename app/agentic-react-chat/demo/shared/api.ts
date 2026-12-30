// Types and constants that both the demo server and the demo page use. Keep code out of here.

/** Path of the backend's WebSocket (`connectEngine`). */
export const ENGINE_PATH = '/api/engine';

/** The methods that the demo adds to its backend (`RemoteEngine.call`). */
export interface DemoMethods {
    'demo.getSettings'(): DemoSettings;
    'demo.setSettings'(settings: DemoSettings): Promise<void>;
}

/** The agent CLIs that the demo offers, by the id of their harness. */
export const CLI_HARNESSES = [
    { id: 'claude-code', name: 'Claude Code' },
    { id: 'codex', name: 'Codex' },
] as const;

/** The inference APIs that the demo offers, by the id of their harness. */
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

/** Settings of the demo's agents, which the server keeps in `settings.json` in its data folder. */
export interface DemoSettings extends Record<ApiHarnessId, ApiSettings> {
    /** Ids of the harnesses that the page offers. */
    harnesses: string[];
}

const DEFAULT_API_SETTINGS: ApiSettings = { baseUrl: '', apiKey: '', model: '', subagents: true };

export const DEFAULT_SETTINGS: DemoSettings = {
    harnesses: CLI_HARNESSES.map(harness => harness.id),
    openai: DEFAULT_API_SETTINGS,
    anthropic: DEFAULT_API_SETTINGS,
};

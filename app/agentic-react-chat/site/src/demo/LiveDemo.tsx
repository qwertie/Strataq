import { useEffect, useState } from 'react';
import { AgentChat, autoTheme, makeIndexedDBStore } from 'agentic-react-chat';

import { makeTransformersProvider } from './transformers-provider.js';

const MODEL = 'onnx-community/Falcon-H1-Tiny-90M-Instruct-ONNX';
const SYSTEM_PROMPT = { native: '', user: 'You are a friendly, concise assistant.' };

type DemoState =
    | { phase: 'idle' }
    | { phase: 'loading'; loaded: number; total: number }
    | { phase: 'ready'; backend: string }
    | { phase: 'error'; message: string };

/** Downloads Falcon-H1 Tiny on request and then shows a real `AgentChat` running on it. */
export function LiveDemo() {
    const [state, setState] = useState<DemoState>({ phase: 'idle' });
    // The worker starts on the first load(), so creating the provider up front costs nothing.
    const [provider] = useState(() => makeTransformersProvider({
        model: MODEL,
        modelName: 'Falcon-H1-Tiny-90M-Instruct',
        maxContext: 8192,
        maxTokens: 512,
        onProgress: (loaded, total) => setState({ phase: 'loading', loaded, total }),
    }));
    useEffect(() => () => provider.dispose(), [provider]);

    if (state.phase === 'ready') {
        return (
            <div className="demo-frame">
                <AgentChat
                    provider={provider}
                    store={store}
                    plugins={[]}
                    systemPrompt={SYSTEM_PROMPT}
                    theme={autoTheme}
                    initialSidebarOpen={false}
                    placeholder="Ask Falcon-H1 Tiny something…"
                    emptyState={(
                        <div className="demo-empty">
                            <strong>Falcon-H1 Tiny is ready</strong>
                            <span>Running on {state.backend}. Try “Write a haiku about React hooks.”</span>
                        </div>
                    )}
                />
            </div>
        );
    }

    return (
        <div className="demo-frame demo-gate">
            <div className="demo-gate-card">
                <h3>Run a language model in this tab</h3>
                <p>
                    About 100–140 MB downloads from Hugging Face the first time; afterwards your browser
                    caches it.
                </p>
                {state.phase === 'loading' ? (
                    <div className="progress" role="progressbar" aria-valuenow={getPercent(state)}>
                        <div className="progress-bar" style={{ width: `${getPercent(state)}%` }} />
                        <span className="progress-label">
                            {state.total > 0
                                ? `${formatMB(state.loaded)} / ${formatMB(state.total)}`
                                : 'Starting…'}
                        </span>
                    </div>
                ) : (
                    <button type="button" className="btn btn-primary" onClick={startDemo}>
                        Load Falcon-H1 Tiny
                    </button>
                )}
                {state.phase === 'error' && <p className="demo-error">Could not load the model: {state.message}</p>}
            </div>
        </div>
    );

    async function startDemo() {
        setState({ phase: 'loading', loaded: 0, total: 0 });
        try {
            const { device, dtype } = await provider.load();
            setState({ phase: 'ready', backend: `${device === 'webgpu' ? 'WebGPU' : 'WASM'} (${dtype})` });
        } catch (err) {
            setState({ phase: 'error', message: err instanceof Error ? err.message : String(err) });
        }
    }
}

const store = makeIndexedDBStore('arc-site-demo');

function getPercent(state: { loaded: number; total: number }): number {
    return state.total > 0 ? Math.round((state.loaded / state.total) * 100) : 0;
}

function formatMB(bytes: number): string {
    return `${(bytes / 1e6).toFixed(1)} MB`;
}

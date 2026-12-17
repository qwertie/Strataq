import { useEffect, useRef, useState } from 'react';
import { AgentChat, autoTheme, makeApiHarness, makeIndexedDBStore } from 'agentic-react-chat';

import { makeFakeTerminals } from './fake-terminals.js';
import { makeTransformersProvider, type ModelStatus, type TransformersProvider } from './transformers-provider.js';

const MODEL_NAME = 'Falcon-H1-Tiny-90M-Instruct';
const SYSTEM_PROMPT = { native: '', user: 'You are a friendly, concise assistant.' };

/**
 * A real `AgentChat` backed by Falcon-H1 Tiny running in the browser. The UI shows at once; the
 * ONNX runtime is prefetched when the demo scrolls into view, and the model loads when the user
 * clicks Load in an empty conversation or sends a message.
 */
export function LiveDemo() {
    const [status, setStatus] = useState<ModelStatus>({ phase: 'idle' });
    // The worker starts on the first prefetch() or load(), so creating the provider costs nothing.
    const [provider] = useState(() => makeTransformersProvider({
        model: 'onnx-community/Falcon-H1-Tiny-90M-Instruct-ONNX',
        modelName: MODEL_NAME,
        maxContext: 8192,
        maxTokens: 512,
        onStatus: setStatus,
    }));
    const [harnesses] = useState(() => [makeApiHarness(provider, { name: 'Transformers.js' })]);
    const windowRef = useRef<HTMLDivElement>(null);
    useEffect(() => () => provider.dispose(), [provider]);
    useEffect(() => prefetchWhenVisible(windowRef.current!, provider), [provider]);

    return (
        <div className="demo-window" ref={windowRef}>
            <div className="demo-titlebar">
                <span className="demo-dots" aria-hidden="true"><i /><i /><i /></span>
                <span className="demo-title">{MODEL_NAME}</span>
                <StatusPill status={status} />
            </div>
            <div className="demo-body">
                <AgentChat
                    harnesses={harnesses}
                    store={store}
                    plugins={[]}
                    terminals={terminals}
                    systemPrompt={SYSTEM_PROMPT}
                    autoTitle={false}
                    theme={autoTheme}
                    initialSidebarOpen={!matchMedia('(max-width: 720px)').matches}
                    placeholder="Ask Falcon-H1 Tiny something…"
                    emptyState={<ModelGate status={status} onLoad={loadModel} />}
                />
            </div>
        </div>
    );

    function loadModel() {
        // Failures arrive through onStatus.
        provider.load().catch(() => {});
    }
}

const store = makeIndexedDBStore('arc-site-demo');
const terminals = makeFakeTerminals(['README.md', 'package.json', 'src/']);

/** Empty-conversation content: the Load button, then download progress, then a prompt idea. */
function ModelGate(p: { status: ModelStatus; onLoad: () => void }) {
    const status = p.status;
    if (status.phase === 'ready') {
        return (
            <div className="demo-gate">
                <h3>Falcon-H1 Tiny is ready</h3>
                <p>Running on {getBackendName(status)}. Try “Write a haiku about React hooks.”</p>
            </div>
        );
    }
    return (
        <div className="demo-gate">
            <h3>Run a language model in this tab</h3>
            <p>
                About 100–140 MB downloads from Hugging Face the first time; afterwards your browser
                caches it. Sending a message loads it too.
            </p>
            {status.phase === 'loading' ? (
                <div
                    className="progress"
                    role="progressbar"
                    aria-label="Downloading the model"
                    aria-valuenow={status.total > 0 ? getPercent(status) : undefined}
                >
                    <div className="progress-bar" style={{ width: `${getPercent(status)}%` }} />
                    <span className="progress-label">
                        {status.total > 0 ? `${formatMB(status.loaded)} / ${formatMB(status.total)}` : 'Starting…'}
                    </span>
                </div>
            ) : (
                <button type="button" className="btn btn-primary" onClick={p.onLoad}>
                    Load {MODEL_NAME}
                </button>
            )}
            {status.phase === 'error' && <p className="demo-error">Could not load the model: {status.message}</p>}
        </div>
    );
}

function StatusPill(p: { status: ModelStatus }) {
    const status = p.status;
    const label = status.phase === 'idle' ? 'Not loaded'
        : status.phase === 'loading' ? (status.total > 0 ? `Downloading ${getPercent(status)}%` : 'Loading…')
        : status.phase === 'ready' ? getBackendName(status)
        : 'Load failed';
    return (
        <span
            className={`demo-status demo-status-${status.phase}`}
            title={status.phase === 'error' ? status.message : undefined}
        >
            <i aria-hidden="true" />
            {label}
        </span>
    );
}

/** Calls `provider.prefetch()` once `element` comes near the viewport; returns a cleanup function. */
function prefetchWhenVisible(element: Element, provider: TransformersProvider) {
    const observer = new IntersectionObserver(entries => {
        if (entries.some(entry => entry.isIntersecting)) {
            observer.disconnect();
            provider.prefetch();
        }
    }, { rootMargin: '100px' });
    observer.observe(element);
    return () => observer.disconnect();
}

function getBackendName(status: { device: string; dtype: string }): string {
    return `${status.device === 'webgpu' ? 'WebGPU' : 'WASM'} · ${status.dtype}`;
}

function getPercent(status: { loaded: number; total: number }): number {
    return status.total > 0 ? Math.round((status.loaded / status.total) * 100) : 0;
}

function formatMB(bytes: number): string {
    return `${(bytes / 1e6).toFixed(1)} MB`;
}

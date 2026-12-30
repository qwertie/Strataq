import { c, m } from '@loyc/hydral/react';

import type { ModelStatus } from './transformers-provider.js';

/** Empty-conversation content: the Load button, then download progress, then a prompt idea. */
export function ModelGate(p: { status: ModelStatus; modelName: string; onLoad: () => void }) {
    const status = p.status;
    if (status.phase === 'ready') {
        return (
            <c.Div className="demo-gate">
                <m.Heading level={3}>Falcon-H1 Tiny is ready</m.Heading>
                <c.Div class="p">Running on {getBackendName(status)}. Try “Write a haiku about React hooks.”</c.Div>
            </c.Div>
        );
    }
    return (
        <c.Div className="demo-gate">
            <m.Heading level={3}>Run a language model in this tab</m.Heading>
            <c.Div class="p">
                About 100–140 MB downloads from Hugging Face the first time; afterwards your browser
                caches it. Sending a message loads it too.
            </c.Div>
            {status.phase === 'loading' ? (
                <c.Div className="progress">
                    <m.ProgressBar className="progress-bar" aria-label="Downloading the model"
                        value={getPercent(status)} max={100} />
                    <m.Span className="progress-label">
                        {status.total > 0 ? `${formatMB(status.loaded)} / ${formatMB(status.total)}` : 'Starting…'}
                    </m.Span>
                </c.Div>
            ) : (
                <m.Button className="btn btn-primary" onClick={p.onLoad}>Load {p.modelName}</m.Button>
            )}
            {status.phase === 'error' && (
                <c.Div className="demo-error">Could not load the model: {status.message}</c.Div>
            )}
        </c.Div>
    );
}

export function getBackendName(status: { device: string; dtype: string }): string {
    return `${status.device === 'webgpu' ? 'WebGPU' : 'WASM'} · ${status.dtype}`;
}

export function getPercent(status: { loaded: number; total: number }): number {
    return status.total > 0 ? Math.round((status.loaded / status.total) * 100) : 0;
}

function formatMB(bytes: number): string {
    return `${(bytes / 1e6).toFixed(1)} MB`;
}

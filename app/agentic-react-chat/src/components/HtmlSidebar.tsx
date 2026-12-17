import React, { useEffect, useState } from 'react';

import { t } from '../i18n.js';
import { reactive } from '../reactivity.js';
import { getScaledFontSize } from '../theme.js';
import type { WorkspaceAdapter } from '../types.js';

/** Props for `HtmlSidebar`. */
export interface HtmlSidebarProps {
    path: string;
    workingFolder?: string;
    workspace?: WorkspaceAdapter;
    title?: string;
}

interface PreviewState {
    loading: boolean;
    html?: string;
    url?: string;
    error?: string;
}

/** Sandboxed HTML preview panel resolving workspace assets via `workspace.resolveHtmlPreview`. */
export const HtmlSidebar = reactive(function HtmlSidebar(p: HtmlSidebarProps) {
    const [refreshNonce, setRefreshNonce] = useState(0);
    const [state, setState] = useState<PreviewState>({ loading: true });

    useEffect(() => {
        let cancelled = false;
        const resolve = p.workspace?.resolveHtmlPreview;
        if (!resolve) {
            setState({ loading: false, error: t('HTML preview is not supported by this workspace.') });
            return;
        }
        setState({ loading: true });
        void resolve.call(p.workspace, p.path, p.workingFolder).then(
            result => {
                if (cancelled) {
                    return;
                }
                if (result.error) {
                    setState({ loading: false, error: result.error });
                } else if (result.html !== undefined || result.url !== undefined) {
                    setState({ loading: false, html: result.html, url: result.url });
                } else {
                    setState({ loading: false, error: t('No preview content returned.') });
                }
            },
            err => {
                if (cancelled) {
                    return;
                }
                setState({ loading: false, error: formatError(err) });
            },
        );
        return () => {
            cancelled = true;
        };
    }, [p.path, p.workingFolder, p.workspace, refreshNonce]);

    return (
        <div className="arc-file-editor arc-html-sidebar">
            <div className="arc-file-editor-head arc-html-head">
                <span className="arc-html-path" title={p.path} style={pathStyle}>
                    {p.path}
                </span>
                <button
                    type="button"
                    className="arc-btn"
                    disabled={state.loading}
                    onClick={() => setRefreshNonce(n => n + 1)}
                >
                    {t('Refresh')}
                </button>
            </div>

            {state.loading && (
                <div className="arc-html-status" style={statusStyle}>
                    {t('Loading preview...')}
                </div>
            )}

            {!state.loading && state.error && (
                <div className="arc-error" style={panelErrorStyle}>
                    {state.error}
                </div>
            )}

            {!state.loading && !state.error && (
                <iframe
                    className="arc-html-frame"
                    sandbox="allow-scripts"
                    srcDoc={state.html}
                    src={state.html === undefined ? state.url : undefined}
                    title={p.title ?? p.path}
                />
            )}
        </div>
    );
});

const pathStyle: React.CSSProperties = {
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
    minWidth: 0,
};

const statusStyle: React.CSSProperties = {
    padding: 12,
    fontSize: getScaledFontSize(0.929),
    color: 'var(--arc-text-muted)',
};

const panelErrorStyle: React.CSSProperties = {
    margin: 10,
};

function formatError(err: unknown): string {
    return err instanceof Error ? err.message : String(err);
}

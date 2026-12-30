import type { StyleProperties } from '@loyc/hydral/css';
import { c, m } from '@loyc/hydral/react';
import type {} from '@loyc/hydral-html';
import React, { useEffect, useState } from 'react';

import { reactive } from '../reactivity.js';
import { getScaledFontSize } from '../theme.js';
import { t } from '../translation.js';
import type { WorkspaceTools } from '../types.js';

/** Props for `HtmlSidebar`. */
export interface HtmlSidebarProps {
    path: string;
    workingFolder?: string;
    workspace?: WorkspaceTools;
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
        <c.Div className="arc-file-editor arc-html-sidebar">
            <c.Div className="arc-file-editor-head arc-html-head">
                <m.Span className="arc-html-path" title={p.path} style={pathStyle}>
                    {p.path}
                </m.Span>
                <m.Button
                    className="arc-btn"
                    disabled={state.loading}
                    onClick={() => setRefreshNonce(n => n + 1)}
                >
                    {t('Refresh')}
                </m.Button>
            </c.Div>

            {state.loading && (
                <c.Div className="arc-html-status" style={statusStyle}>
                    {t('Loading preview...')}
                </c.Div>
            )}

            {!state.loading && state.error && (
                <c.Div className="arc-error" style={panelErrorStyle}>
                    {state.error}
                </c.Div>
            )}

            {!state.loading && !state.error && (
                <c.Html fallback={(
                    <c.Div className="arc-html-status" style={statusStyle}>
                        {t('HTML previews can be shown only in a browser.')}
                    </c.Div>
                )}>
                    <iframe
                        className="arc-html-frame"
                        sandbox="allow-scripts"
                        srcDoc={state.html}
                        src={state.html === undefined ? state.url : undefined}
                        title={p.title ?? p.path}
                    />
                </c.Html>
            )}
        </c.Div>
    );
});

const pathStyle: StyleProperties = {
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
    minWidth: 0,
};

const statusStyle: StyleProperties = {
    padding: 12,
    fontSize: getScaledFontSize(0.929),
    color: 'var(--arc-text-muted)',
};

const panelErrorStyle: StyleProperties = {
    margin: 10,
};

function formatError(err: unknown): string {
    return err instanceof Error ? err.message : String(err);
}

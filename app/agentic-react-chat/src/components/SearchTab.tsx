import React, { useEffect, useState } from 'react';

import type { FileEditorRenderProps } from '../config.js';
import { t } from '../i18n.js';
import { SplitPane } from '../layout/SplitPane.js';
import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';
import { getScaledFontSize } from '../theme.js';
import type { FileContextAction, WorkspaceAdapter, WorkspaceSearchHit } from '../types.js';
import { FileEditorTab } from './FileEditorTab.js';

/** Props for `SearchTab`. */
export interface SearchTabProps {
    initialQuery: string;
    workingFolder?: string;
    workspace?: WorkspaceAdapter;
    renderFileEditor?: (props: FileEditorRenderProps) => React.ReactNode;
    fileContextActions?: readonly FileContextAction[];
}

/** Workspace search tab that splits into results + `FileEditorTab` when a hit is selected. */
export const SearchTab = reactive(function SearchTab(p: SearchTabProps) {
    const [inputQuery, setInputQuery] = useState(p.initialQuery);
    const [activeQuery, setActiveQuery] = useState(p.initialQuery);
    const [hits, setHits] = useState<WorkspaceSearchHit[]>([]);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | undefined>();
    const [selectedHit, setSelectedHit] = useState<WorkspaceSearchHit | undefined>();

    useEffect(() => {
        setInputQuery(p.initialQuery);
        setActiveQuery(p.initialQuery);
        setSelectedHit(undefined);
    }, [p.initialQuery]);

    useEffect(() => {
        let cancelled = false;
        const trimmed = activeQuery.trim();
        if (!trimmed) {
            setHits([]);
            setError(undefined);
            setLoading(false);
            return;
        }
        const searchFn = p.workspace?.searchWorkspace;
        if (!searchFn) {
            setHits([]);
            setLoading(false);
            setError(t('Workspace search is not supported by this workspace.'));
            return;
        }
        setLoading(true);
        setError(undefined);
        void searchFn.call(p.workspace, trimmed, p.workingFolder).then(
            results => {
                if (cancelled) {
                    return;
                }
                setHits(results);
                setLoading(false);
            },
            err => {
                if (cancelled) {
                    return;
                }
                setHits([]);
                setError(formatError(err));
                setLoading(false);
            },
        );
        return () => {
            cancelled = true;
        };
    }, [activeQuery, p.workingFolder, p.workspace]);

    const resultsList = (
        <div className="arc-search-results" role="list">
            {loading && (
                <div className="arc-search-status" style={statusStyle}>
                    {t('Searching...')}
                </div>
            )}

            {!loading && error && (
                <div className="arc-error" style={panelErrorStyle}>
                    {error}
                </div>
            )}

            {!loading && !error && activeQuery.trim() && hits.length === 0 && (
                <div className="arc-search-status" style={statusStyle}>
                    {t('No matches found.')}
                </div>
            )}

            {!loading && !error && hits.map((hit, idx) => {
                const isSelected = selectedHit !== undefined
                    && selectedHit.path === hit.path
                    && selectedHit.line === hit.line
                    && selectedHit.column === hit.column;
                return (
                    <div
                        key={`${hit.path}:${hit.line}:${hit.column ?? idx}`}
                        role="listitem"
                        className={cx('arc-search-hit', isSelected && 'arc-active')}
                        onClick={() => setSelectedHit(hit)}
                    >
                        <div className="arc-search-hit-loc" style={hitLocStyle}>
                            {hit.path}:{hit.line}
                        </div>
                        <div className="arc-search-hit-preview" style={hitPreviewStyle}>
                            {hit.preview}
                        </div>
                    </div>
                );
            })}
        </div>
    );

    return (
        <div className="arc-file-editor arc-search-tab">
            <form className="arc-file-editor-head arc-search-bar" onSubmit={handleSubmit}>
                <input
                    type="search"
                    className="arc-thread-search"
                    aria-label={t('Search workspace')}
                    placeholder={t('Search workspace...')}
                    value={inputQuery}
                    onChange={e => setInputQuery(e.target.value)}
                />
                <button type="submit" className="arc-btn">
                    {t('Search')}
                </button>
            </form>

            {selectedHit ? (
                <SplitPane primary="top" size={180} minSize={80} style={splitStyle}>
                    {resultsList}
                    <FileEditorTab
                        path={selectedHit.path}
                        line={selectedHit.line}
                        workingFolder={p.workingFolder}
                        workspace={p.workspace}
                        renderFileEditor={p.renderFileEditor}
                        fileContextActions={p.fileContextActions}
                    />
                </SplitPane>
            ) : (
                resultsList
            )}
        </div>
    );

    function handleSubmit(event: React.FormEvent) {
        event.preventDefault();
        setSelectedHit(undefined);
        setActiveQuery(inputQuery);
    }
});

const splitStyle: React.CSSProperties = {
    flex: 1,
    minHeight: 0,
};

const statusStyle: React.CSSProperties = {
    padding: 10,
    fontSize: getScaledFontSize(0.929),
    color: 'var(--arc-text-muted)',
};

const panelErrorStyle: React.CSSProperties = {
    margin: 6,
};

const hitLocStyle: React.CSSProperties = {
    fontFamily: 'var(--arc-mono)',
    fontSize: getScaledFontSize(0.821),
    color: 'var(--arc-accent)',
};

const hitPreviewStyle: React.CSSProperties = {
    fontFamily: 'var(--arc-mono)',
    fontSize: getScaledFontSize(0.857),
    whiteSpace: 'nowrap',
    overflow: 'hidden',
    textOverflow: 'ellipsis',
};

function formatError(err: unknown): string {
    return err instanceof Error ? err.message : String(err);
}

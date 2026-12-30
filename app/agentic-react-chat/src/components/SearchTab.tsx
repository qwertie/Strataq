import type { StyleProperties } from '@loyc/hydral/css';
import type {} from '@loyc/hydral-html';
import { c, e, m } from '@loyc/hydral/react';
import React, { useEffect, useState, type CSSProperties } from 'react';

import type { FileEditorRenderProps } from '../config.js';
import { SplitPane } from '../layout/SplitPane.js';
import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';
import { getScaledFontSize } from '../theme.js';
import { t } from '../translation.js';
import type { FileContextAction, WorkspaceTools, WorkspaceSearchHit } from '../types.js';
import { FileEditorTab } from './FileEditorTab.js';

/** Props for `SearchTab`. */
export interface SearchTabProps {
    initialQuery: string;
    workingFolder?: string;
    workspace?: WorkspaceTools;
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
        <c.Div className="arc-search-results" role="list">
            {loading && (
                <c.Div className="arc-search-status" style={statusStyle}>
                    {t('Searching...')}
                </c.Div>
            )}

            {!loading && error && (
                <c.Div className="arc-error" style={panelErrorStyle}>
                    {error}
                </c.Div>
            )}

            {!loading && !error && activeQuery.trim() && hits.length === 0 && (
                <c.Div className="arc-search-status" style={statusStyle}>
                    {t('No matches found.')}
                </c.Div>
            )}

            {!loading && !error && hits.map((hit, idx) => {
                const isSelected = selectedHit !== undefined
                    && selectedHit.path === hit.path
                    && selectedHit.line === hit.line
                    && selectedHit.column === hit.column;
                return (
                    <c.Div
                        key={`${hit.path}:${hit.line}:${hit.column ?? idx}`}
                        role="listitem"
                        className={cx('arc-search-hit', isSelected && 'arc-active')}
                        onClick={() => setSelectedHit(hit)}
                    >
                        <c.Div className="arc-search-hit-loc" style={hitLocStyle}>
                            {hit.path}:{hit.line}
                        </c.Div>
                        <c.Div className="arc-search-hit-preview" style={hitPreviewStyle}>
                            {hit.preview}
                        </c.Div>
                    </c.Div>
                );
            })}
        </c.Div>
    );

    return (
        <c.Div className="arc-file-editor arc-search-tab">
            <c.Div className="arc-file-editor-head arc-search-bar" role="search">
                <e.TextBox className="arc-thread-search" label={t('Search workspace')} labelPlacement="none"
                    placeholder={t('Search workspace...')} value={{ get: () => inputQuery, set: setInputQuery }}
                    htmlInput={{ type: 'search' }}
                    onKeyDown={event => {
                        if (event.key === 'Enter') {
                            search();
                        }
                    }} />
                <m.Button className="arc-btn" onClick={search}>
                    {t('Search')}
                </m.Button>
            </c.Div>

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
        </c.Div>
    );

    function search() {
        setSelectedHit(undefined);
        setActiveQuery(inputQuery);
    }
});

const splitStyle: CSSProperties = {
    flex: 1,
    minHeight: 0,
};

const statusStyle: StyleProperties = {
    padding: 10,
    fontSize: getScaledFontSize(0.929),
    color: 'var(--arc-text-muted)',
};

const panelErrorStyle: StyleProperties = {
    margin: 6,
};

const hitLocStyle: StyleProperties = {
    fontFamily: 'var(--arc-mono)',
    fontSize: getScaledFontSize(0.821),
    color: 'var(--arc-accent)',
};

const hitPreviewStyle: StyleProperties = {
    fontFamily: 'var(--arc-mono)',
    fontSize: getScaledFontSize(0.857),
    whiteSpace: 'nowrap',
    overflow: 'hidden',
    textOverflow: 'ellipsis',
};

function formatError(err: unknown): string {
    return err instanceof Error ? err.message : String(err);
}

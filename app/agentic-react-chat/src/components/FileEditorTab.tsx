import type { StyleProperties } from '@loyc/hydral/css';
import type {} from '@loyc/hydral-html';
import { c, e, m, type MenuItem, type ElementKeyEvent } from '@loyc/hydral/react';
import React, { useEffect, useMemo, useRef, useState } from 'react';

import { useChatConfig, type FileEditorRenderProps } from '../config.js';
import { reactive } from '../reactivity.js';
import { getScaledFontSize } from '../theme.js';
import { t } from '../translation.js';
import type { FileContextAction, WorkspaceTools } from '../types.js';

/** Props for `FileEditorTab`. */
export interface FileEditorTabProps {
    path: string;
    line?: number;
    workingFolder?: string;
    workspace?: WorkspaceTools;
    renderFileEditor?: (props: FileEditorRenderProps) => React.ReactNode;
    fileContextActions?: readonly FileContextAction[];
}

/** Editable workspace file tab with dirty state, Ctrl+S save, pluggable editor, and a menu of
 *  `FileContextAction`s (from a button, or the header's context menu). */
export const FileEditorTab = reactive(function FileEditorTab(p: FileEditorTabProps) {
    const config = useChatConfig();
    const [content, setContent] = useState('');
    const [savedContent, setSavedContent] = useState('');
    const [loading, setLoading] = useState(true);
    const [saving, setSaving] = useState(false);
    const [error, setError] = useState<string | undefined>();

    const textareaRef = useRef<HTMLTextAreaElement>(null);

    const dirty = content !== savedContent;
    const readOnly = !p.workspace;
    const customEditor = p.renderFileEditor ?? config.renderFileEditor;

    const availableActions = useMemo(
        () => collectAvailableActions(
            [p.fileContextActions, p.workspace?.fileContextActions, config.fileContextActions],
            p.path,
            p.workingFolder,
        ),
        [p.fileContextActions, p.workspace?.fileContextActions, config.fileContextActions, p.path, p.workingFolder],
    );

    useEffect(() => {
        let cancelled = false;
        if (!p.workspace) {
            setLoading(false);
            setError(t('No workspace available to load this file.'));
            return;
        }
        setLoading(true);
        setError(undefined);
        void p.workspace.readFiles([p.path], p.workingFolder).then(
            result => {
                if (cancelled) {
                    return;
                }
                const entry = result[p.path];
                if (!entry) {
                    setError(t('File not found: {path}', { path: p.path }));
                    setLoading(false);
                    return;
                }
                if (entry.error) {
                    setError(entry.error);
                    setLoading(false);
                    return;
                }
                setContent(entry.content);
                setSavedContent(entry.content);
                setLoading(false);
            },
            err => {
                if (cancelled) {
                    return;
                }
                setError(formatError(err));
                setLoading(false);
            },
        );
        return () => {
            cancelled = true;
        };
    }, [p.path, p.workingFolder, p.workspace]);

    useEffect(() => {
        if (loading || error || customEditor || !p.line || p.line < 1) {
            return;
        }
        const textarea = textareaRef.current;
        if (!textarea) {
            return;
        }
        const range = findLineCharRange(textarea.value, p.line);
        textarea.setSelectionRange(range.start, range.end);
        textarea.scrollTop = Math.max(0, (p.line - 3) * 19);
    }, [loading, error, customEditor, p.line, p.path]);

    const menuItems = availableActions.map((action): MenuItem => ({
        label: action.label,
        run: () => void action.run(p.path, p.workingFolder),
    }));
    const header = (
        <c.Div className="arc-file-editor-head">
            <m.Span className="arc-file-editor-path" title={p.path} style={pathStyle}>
                {p.path}
                {dirty && <m.Span className="arc-file-dirty" aria-label={t('Unsaved changes')}> *</m.Span>}
            </m.Span>
            <c.Div className="arc-file-editor-actions" style={actionsRowStyle}>
                <m.Button className="arc-btn" disabled={!dirty || saving || loading || readOnly}
                    onClick={() => void handleSave()}>
                    {saving ? t('Saving...') : t('Save')}
                </m.Button>
                {menuItems.length > 0 && (
                    <m.MenuButton className="arc-icon-btn arc-file-actions-btn" aria-label={t('File actions')}
                        title={t('File actions')} items={menuItems}>
                        &#x22EF;
                    </m.MenuButton>
                )}
            </c.Div>
        </c.Div>
    );

    return (
        <c.Div className="arc-file-editor" onKeyDown={handleEditorKeyDown}>
            {menuItems.length > 0 ? <m.ContextMenu items={menuItems}>{header}</m.ContextMenu> : header}

            {loading && (
                <c.Div className="arc-file-status" style={statusStyle}>
                    {t('Loading file...')}
                </c.Div>
            )}

            {!loading && error && (
                <c.Div className="arc-error" style={panelErrorStyle}>
                    {error}
                </c.Div>
            )}

            {!loading && !error && (
                customEditor ? (
                    customEditor({
                        path: p.path,
                        content,
                        readOnly,
                        line: p.line,
                        onChange: setContent,
                        onSave: () => {
                            void handleSave();
                        },
                    })
                ) : (
                    <e.TextArea className="arc-file-editor-textarea" label={p.path} labelPlacement="none"
                        value={{ get: () => content, set: setContent }} readOnly={readOnly}
                        htmlTextArea={{ ref: textareaRef, spellCheck: false }} />
                )
            )}
        </c.Div>
    );

    async function handleSave() {
        if (!p.workspace || saving || !dirty) {
            return;
        }
        setSaving(true);
        setError(undefined);
        try {
            const res = await p.workspace.writeFiles([{ path: p.path, content }], p.workingFolder);
            const outcome = res[p.path];
            if (outcome && !outcome.ok) {
                setError(outcome.error ?? t('Failed to save file.'));
            } else {
                setSavedContent(content);
            }
        } catch (err) {
            setError(formatError(err));
        } finally {
            setSaving(false);
        }
    }

    function handleEditorKeyDown(event: ElementKeyEvent) {
        if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') {
            event.preventDefault();
            void handleSave();
        }
    }
});

const pathStyle: StyleProperties = {
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
    minWidth: 0,
};

const actionsRowStyle: StyleProperties = {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 4,
    flexShrink: 0,
};

const statusStyle: StyleProperties = {
    padding: 12,
    fontSize: getScaledFontSize(0.929),
    color: 'var(--arc-text-muted)',
};

const panelErrorStyle: StyleProperties = {
    margin: 10,
};

function collectAvailableActions(
    sources: readonly (readonly FileContextAction[] | undefined)[],
    path: string,
    workingFolder?: string,
): FileContextAction[] {
    const seen = new Set<string>();
    const result: FileContextAction[] = [];
    for (const source of sources) {
        if (!source) {
            continue;
        }
        for (const action of source) {
            if (seen.has(action.id)) {
                continue;
            }
            seen.add(action.id);
            if (action.isAvailable?.(path, workingFolder) !== false) {
                result.push(action);
            }
        }
    }
    return result;
}

function findLineCharRange(text: string, lineNumber: number): { start: number; end: number } {
    const lines = text.split('\n');
    const clampedIdx = Math.max(0, Math.min(lines.length - 1, lineNumber - 1));
    let start = 0;
    for (let i = 0; i < clampedIdx; i += 1) {
        start += lines[i].length + 1;
    }
    const end = start + (lines[clampedIdx]?.length ?? 0);
    return { start, end };
}

function formatError(err: unknown): string {
    return err instanceof Error ? err.message : String(err);
}

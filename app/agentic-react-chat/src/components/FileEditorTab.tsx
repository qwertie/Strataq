import React, { useEffect, useMemo, useRef, useState } from 'react';

import { useChatConfig, type FileEditorRenderProps } from '../config.js';
import { t } from '../i18n.js';
import { reactive } from '../reactivity.js';
import { getScaledFontSize } from '../theme.js';
import type { FileContextAction, WorkspaceAdapter } from '../types.js';

/** Props for `FileEditorTab`. */
export interface FileEditorTabProps {
    path: string;
    line?: number;
    workingFolder?: string;
    workspace?: WorkspaceAdapter;
    renderFileEditor?: (props: FileEditorRenderProps) => React.ReactNode;
    fileContextActions?: readonly FileContextAction[];
}

interface ContextMenuState {
    x: number;
    y: number;
}

/** Editable workspace file tab with dirty state, Ctrl+S save, pluggable editor, and menu. */
export const FileEditorTab = reactive(function FileEditorTab(p: FileEditorTabProps) {
    const config = useChatConfig();
    const [content, setContent] = useState('');
    const [savedContent, setSavedContent] = useState('');
    const [loading, setLoading] = useState(true);
    const [saving, setSaving] = useState(false);
    const [error, setError] = useState<string | undefined>();
    const [menuPos, setMenuPos] = useState<ContextMenuState | undefined>();

    const textareaRef = useRef<HTMLTextAreaElement>(null);
    const menuRef = useRef<HTMLDivElement>(null);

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

    useEffect(() => {
        if (!menuPos) {
            return;
        }
        document.addEventListener('mousedown', handlePointerDown);
        document.addEventListener('keydown', handleKeyDown);
        return () => {
            document.removeEventListener('mousedown', handlePointerDown);
            document.removeEventListener('keydown', handleKeyDown);
        };

        function handlePointerDown(event: MouseEvent) {
            if (
                menuRef.current
                && event.target instanceof Node
                && !menuRef.current.contains(event.target)
            ) {
                setMenuPos(undefined);
            }
        }

        function handleKeyDown(event: KeyboardEvent) {
            if (event.key === 'Escape') {
                setMenuPos(undefined);
            }
        }
    }, [menuPos]);

    return (
        <div className="arc-file-editor" onKeyDown={handleEditorKeyDown}>
            <div className="arc-file-editor-head" onContextMenu={handleHeaderContextMenu}>
                <span className="arc-file-editor-path" title={p.path} style={pathStyle}>
                    {p.path}
                    {dirty && <span className="arc-file-dirty" aria-label={t('Unsaved changes')}> *</span>}
                </span>
                <div className="arc-file-editor-actions" style={actionsRowStyle}>
                    <button
                        type="button"
                        className="arc-btn"
                        disabled={!dirty || saving || loading || readOnly}
                        onClick={() => void handleSave()}
                    >
                        {saving ? t('Saving...') : t('Save')}
                    </button>
                    {availableActions.length > 0 && (
                        <button
                            type="button"
                            className="arc-icon-btn"
                            aria-label={t('File actions')}
                            aria-haspopup="menu"
                            aria-expanded={Boolean(menuPos)}
                            title={t('File actions')}
                            onClick={handleMenuButtonClick}
                        >
                            &#x22EF;
                        </button>
                    )}
                </div>
            </div>

            {loading && (
                <div className="arc-file-status" style={statusStyle}>
                    {t('Loading file...')}
                </div>
            )}

            {!loading && error && (
                <div className="arc-error" style={panelErrorStyle}>
                    {error}
                </div>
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
                    <textarea
                        ref={textareaRef}
                        className="arc-file-editor-textarea"
                        aria-label={p.path}
                        value={content}
                        readOnly={readOnly}
                        spellCheck={false}
                        onChange={e => setContent(e.target.value)}
                    />
                )
            )}

            {menuPos && availableActions.length > 0 && (
                <div
                    ref={menuRef}
                    className="arc-context-menu"
                    role="menu"
                    style={{ left: menuPos.x, top: menuPos.y }}
                >
                    {availableActions.map(action => (
                        <button
                            key={action.id}
                            type="button"
                            role="menuitem"
                            className="arc-context-menu-item"
                            onClick={() => handleRunAction(action)}
                        >
                            {action.label}
                        </button>
                    ))}
                </div>
            )}
        </div>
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

    function handleEditorKeyDown(event: React.KeyboardEvent) {
        if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') {
            event.preventDefault();
            void handleSave();
        }
    }

    function handleHeaderContextMenu(event: React.MouseEvent) {
        if (availableActions.length === 0) {
            return;
        }
        event.preventDefault();
        setMenuPos({ x: event.clientX, y: event.clientY });
    }

    function handleMenuButtonClick(event: React.MouseEvent<HTMLButtonElement>) {
        if (menuPos) {
            setMenuPos(undefined);
            return;
        }
        const rect = event.currentTarget.getBoundingClientRect();
        setMenuPos({ x: rect.left, y: rect.bottom + 2 });
    }

    function handleRunAction(action: FileContextAction) {
        setMenuPos(undefined);
        void action.run(p.path, p.workingFolder);
    }
});

const pathStyle: React.CSSProperties = {
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
    minWidth: 0,
};

const actionsRowStyle: React.CSSProperties = {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 4,
    flexShrink: 0,
};

const statusStyle: React.CSSProperties = {
    padding: 12,
    fontSize: getScaledFontSize(0.929),
    color: 'var(--arc-text-muted)',
};

const panelErrorStyle: React.CSSProperties = {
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

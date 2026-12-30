import type { StyleProperties } from '@loyc/hydral/css';
import type {} from '@loyc/hydral-html';
import { c, isHtmlHead, m } from '@loyc/hydral/react';
import React, { useEffect, useRef, useState } from 'react';

import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';
import { getScaledFontSize } from '../theme.js';
import { t } from '../translation.js';
import type { StorageInfo, WorkspaceTools, WorkspaceFileEntry } from '../types.js';

/** Props for `WorkspaceFilesPanel`. */
export interface WorkspaceFilesPanelProps {
    workspace: WorkspaceTools;
    onOpenFile?(path: string): void;
    onOpenHtml?(path: string): void;
}

/** Workspace file manager showing storage usage, direct uploads, downloads, and deletions.
 *  Uploading (by choosing or dropping files) and downloading work on HTML heads only. */
export const WorkspaceFilesPanel = reactive(function WorkspaceFilesPanel(p: WorkspaceFilesPanelProps) {
    const [files, setFiles] = useState<WorkspaceFileEntry[]>([]);
    const [storageInfo, setStorageInfo] = useState<StorageInfo | undefined>();
    const [loading, setLoading] = useState(true);
    const [busy, setBusy] = useState(false);
    const [dragOver, setDragOver] = useState(false);
    const [error, setError] = useState<string | undefined>();
    const [refreshNonce, setRefreshNonce] = useState(0);

    const fileInputRef = useRef<HTMLInputElement>(null);

    useEffect(() => {
        let cancelled = false;
        setLoading(true);
        setError(undefined);
        const infoPromise = p.workspace.getStorageInfo
            ? p.workspace.getStorageInfo()
            : Promise.resolve(undefined);
        void Promise.all([p.workspace.listFiles(), infoPromise]).then(
            ([entries, info]) => {
                if (cancelled) {
                    return;
                }
                setFiles(entries);
                setStorageInfo(info);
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
    }, [p.workspace, refreshNonce]);

    const visibleFiles = files.filter(entry => !entry.isDirectory);
    const canUpload = !!p.workspace.uploadFiles && isHtmlHead();
    const canDownload = !!p.workspace.downloadFile && isHtmlHead();

    return (
        <c.Div className={cx('arc-workspace-files', dragOver && 'arc-drag-over')}
            htmlDiv={{ onDragOver: handleDragOver, onDragLeave: handleDragLeave, onDrop: handleDrop }}>
            <c.Div className="arc-workspace-files-head" style={headerStyle}>
                <c.Div className="arc-workspace-storage" style={storageStyle}>
                    {storageInfo ? formatStorageUsage(storageInfo) : t('Workspace files')}
                </c.Div>
                <c.Div style={headerButtonsStyle}>
                    {canUpload && (
                        <>
                            <c.Html>
                                <input ref={fileInputRef} type="file" multiple style={{ display: 'none' }}
                                    onChange={handleInputUpload} />
                            </c.Html>
                            <m.Button className="arc-btn arc-btn-primary" disabled={busy}
                                onClick={() => fileInputRef.current?.click()}>
                                {t('Upload')}
                            </m.Button>
                        </>
                    )}
                    <m.Button className="arc-btn" disabled={loading || busy}
                        onClick={() => setRefreshNonce(n => n + 1)}>
                        {t('Refresh')}
                    </m.Button>
                </c.Div>
            </c.Div>

            {canUpload && (
                <c.Div className="arc-workspace-dropzone" style={dropzoneStyle}>
                    {t('Drop files here to upload directly into workspace storage')}
                </c.Div>
            )}

            {error && (
                <c.Div className="arc-error" style={panelErrorStyle}>
                    {error}
                </c.Div>
            )}

            {loading && (
                <c.Div style={mutedStyle}>{t('Loading files...')}</c.Div>
            )}

            {!loading && visibleFiles.length === 0 && (
                <c.Div style={mutedStyle}>{t('No files in workspace.')}</c.Div>
            )}

            {!loading && visibleFiles.length > 0 && (
                <c.Div className="arc-workspace-file-list" role="list" style={listStyle}>
                    {visibleFiles.map(entry => (
                        <c.Div key={entry.path} role="listitem" className="arc-workspace-file-row" style={rowStyle}>
                            <m.Span className="arc-workspace-file-path" title={entry.path} style={filePathStyle}>
                                {entry.path}
                            </m.Span>
                            <m.Span className="arc-workspace-file-size" style={fileSizeStyle}>
                                {formatBytes(entry.size)}
                            </m.Span>
                            <c.Div className="arc-workspace-file-actions" style={rowActionsStyle}>
                                <m.Button className="arc-btn" onClick={() => handleOpen(entry.path)}>
                                    {t('Open')}
                                </m.Button>
                                {canDownload && (
                                    <m.Button className="arc-btn" disabled={busy}
                                        onClick={() => void handleDownload(entry.path)}>
                                        {t('Download')}
                                    </m.Button>
                                )}
                                {p.workspace.deleteFile && (
                                    <m.Button className="arc-btn arc-btn-danger" disabled={busy}
                                        onClick={() => void handleDelete(entry.path)}>
                                        {t('Delete')}
                                    </m.Button>
                                )}
                            </c.Div>
                        </c.Div>
                    ))}
                </c.Div>
            )}
        </c.Div>
    );

    function handleOpen(path: string) {
        if (isHtmlPath(path) && p.onOpenHtml) {
            p.onOpenHtml(path);
        } else {
            p.onOpenFile?.(path);
        }
    }

    async function uploadFileList(selected: readonly File[]) {
        if (!p.workspace.uploadFiles || selected.length === 0) {
            return;
        }
        setBusy(true);
        setError(undefined);
        try {
            await p.workspace.uploadFiles(selected);
            setRefreshNonce(n => n + 1);
        } catch (err) {
            setError(formatError(err));
        } finally {
            setBusy(false);
        }
    }

    function handleInputUpload(event: React.ChangeEvent<HTMLInputElement>) {
        const list = event.target.files ? Array.from(event.target.files) : [];
        event.target.value = '';
        void uploadFileList(list);
    }

    function handleDragOver(event: React.DragEvent) {
        if (!p.workspace.uploadFiles) {
            return;
        }
        event.preventDefault();
        setDragOver(true);
    }

    function handleDragLeave(event: React.DragEvent) {
        if (event.currentTarget.contains(event.relatedTarget as Node | null)) {
            return;
        }
        setDragOver(false);
    }

    function handleDrop(event: React.DragEvent) {
        if (!p.workspace.uploadFiles) {
            return;
        }
        event.preventDefault();
        setDragOver(false);
        const dropped = event.dataTransfer.files ? Array.from(event.dataTransfer.files) : [];
        void uploadFileList(dropped);
    }

    async function handleDownload(path: string) {
        if (!p.workspace.downloadFile) {
            return;
        }
        setBusy(true);
        setError(undefined);
        try {
            const blob = await p.workspace.downloadFile(path);
            triggerBlobDownload(blob, getFileName(path));
        } catch (err) {
            setError(formatError(err));
        } finally {
            setBusy(false);
        }
    }

    async function handleDelete(path: string) {
        if (!p.workspace.deleteFile) {
            return;
        }
        setBusy(true);
        setError(undefined);
        try {
            await p.workspace.deleteFile(path);
            setRefreshNonce(n => n + 1);
        } catch (err) {
            setError(formatError(err));
        } finally {
            setBusy(false);
        }
    }
});

const headerStyle: StyleProperties = {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
    flexWrap: 'wrap',
};

const storageStyle: StyleProperties = {
    fontSize: getScaledFontSize(0.893),
    color: 'var(--arc-text-muted)',
};

const headerButtonsStyle: StyleProperties = {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 6,
};

const dropzoneStyle: StyleProperties = {
    padding: '8px 10px',
    border: '1px dashed var(--arc-border-strong)',
    borderRadius: 'var(--arc-radius-sm)',
    fontSize: getScaledFontSize(0.857),
    color: 'var(--arc-text-muted)',
    textAlign: 'center',
};

const listStyle: StyleProperties = {
    display: 'flex',
    flexDirection: 'column',
    gap: 4,
};

const rowStyle: StyleProperties = {
    display: 'flex',
    alignItems: 'center',
    gap: 8,
    padding: '6px 8px',
    border: '1px solid var(--arc-border)',
    borderRadius: 'var(--arc-radius-sm)',
    background: 'var(--arc-bg)',
};

const filePathStyle: StyleProperties = {
    flex: 1,
    minWidth: 0,
    fontFamily: 'var(--arc-mono)',
    fontSize: getScaledFontSize(0.857),
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
};

const fileSizeStyle: StyleProperties = {
    fontSize: getScaledFontSize(0.821),
    color: 'var(--arc-text-muted)',
    whiteSpace: 'nowrap',
};

const rowActionsStyle: StyleProperties = {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 4,
    flexShrink: 0,
};

const mutedStyle: StyleProperties = {
    fontSize: getScaledFontSize(0.929),
    color: 'var(--arc-text-muted)',
};

const panelErrorStyle: StyleProperties = {
    marginLeft: 0,
};

/** Formats a byte count into a human-readable string (e.g. `124 KB`, `450 MB`). */
export function formatBytes(bytes: number): string {
    if (!Number.isFinite(bytes) || bytes <= 0) {
        return '0 B';
    }
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    let value = bytes;
    let unitIndex = 0;
    while (value >= 1024 && unitIndex < units.length - 1) {
        value /= 1024;
        unitIndex += 1;
    }
    const rounded = value >= 10 || unitIndex === 0 ? Math.round(value) : Math.round(value * 10) / 10;
    return `${rounded} ${units[unitIndex]}`;
}

function formatStorageUsage(info: StorageInfo): string {
    const used = formatBytes(info.usedBytes);
    if (info.freeBytes === undefined) {
        return t('{used} used', { used });
    }
    const free = formatBytes(info.freeBytes);
    if (info.approximate) {
        return t('{used} used · ~{free} free (approx.)', { used, free });
    }
    return t('{used} used · {free} free', { used, free });
}

function isHtmlPath(path: string): boolean {
    return /\.html?$/i.test(path);
}

function getFileName(path: string): string {
    const normalized = path.replace(/\\/g, '/');
    return normalized.split('/').pop() || 'download';
}

function triggerBlobDownload(blob: Blob, filename: string) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
}

function formatError(err: unknown): string {
    return err instanceof Error ? err.message : String(err);
}

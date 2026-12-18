import React, { useEffect, useRef, useState } from 'react';

import { t } from '../i18n.js';
import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';
import { getScaledFontSize } from '../theme.js';
import type { StorageInfo, WorkspaceAdapter, WorkspaceFileEntry } from '../types.js';

/** Props for `WorkspaceFilesPanel`. */
export interface WorkspaceFilesPanelProps {
    workspace: WorkspaceAdapter;
    onOpenFile?(path: string): void;
    onOpenHtml?(path: string): void;
}

/** Workspace file manager showing storage usage, direct uploads, downloads, and deletions. */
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

    return (
        <div
            className={cx('arc-workspace-files', dragOver && 'arc-drag-over')}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
        >
            <div className="arc-workspace-files-head" style={headerStyle}>
                <div className="arc-workspace-storage" style={storageStyle}>
                    {storageInfo ? formatStorageUsage(storageInfo) : t('Workspace files')}
                </div>
                <div style={headerButtonsStyle}>
                    {p.workspace.uploadFiles && (
                        <>
                            <input
                                ref={fileInputRef}
                                type="file"
                                multiple
                                style={{ display: 'none' }}
                                onChange={handleInputUpload}
                            />
                            <button
                                type="button"
                                className="arc-btn arc-btn-primary"
                                disabled={busy}
                                onClick={() => fileInputRef.current?.click()}
                            >
                                {t('Upload')}
                            </button>
                        </>
                    )}
                    <button
                        type="button"
                        className="arc-btn"
                        disabled={loading || busy}
                        onClick={() => setRefreshNonce(n => n + 1)}
                    >
                        {t('Refresh')}
                    </button>
                </div>
            </div>

            {p.workspace.uploadFiles && (
                <div className="arc-workspace-dropzone" style={dropzoneStyle}>
                    {t('Drop files here to upload directly into workspace storage')}
                </div>
            )}

            {error && (
                <div className="arc-error" style={panelErrorStyle}>
                    {error}
                </div>
            )}

            {loading && (
                <div style={mutedStyle}>{t('Loading files...')}</div>
            )}

            {!loading && visibleFiles.length === 0 && (
                <div style={mutedStyle}>{t('No files in workspace.')}</div>
            )}

            {!loading && visibleFiles.length > 0 && (
                <div className="arc-workspace-file-list" role="list" style={listStyle}>
                    {visibleFiles.map(entry => (
                        <div
                            key={entry.path}
                            role="listitem"
                            className="arc-workspace-file-row"
                            style={rowStyle}
                        >
                            <span className="arc-workspace-file-path" title={entry.path} style={filePathStyle}>
                                {entry.path}
                            </span>
                            <span className="arc-workspace-file-size" style={fileSizeStyle}>
                                {formatBytes(entry.size)}
                            </span>
                            <div className="arc-workspace-file-actions" style={rowActionsStyle}>
                                <button
                                    type="button"
                                    className="arc-btn"
                                    onClick={() => handleOpen(entry.path)}
                                >
                                    {t('Open')}
                                </button>
                                {p.workspace.downloadFile && (
                                    <button
                                        type="button"
                                        className="arc-btn"
                                        disabled={busy}
                                        onClick={() => void handleDownload(entry.path)}
                                    >
                                        {t('Download')}
                                    </button>
                                )}
                                {p.workspace.deleteFile && (
                                    <button
                                        type="button"
                                        className="arc-btn arc-btn-danger"
                                        disabled={busy}
                                        onClick={() => void handleDelete(entry.path)}
                                    >
                                        {t('Delete')}
                                    </button>
                                )}
                            </div>
                        </div>
                    ))}
                </div>
            )}
        </div>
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

const headerStyle: React.CSSProperties = {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
    flexWrap: 'wrap',
};

const storageStyle: React.CSSProperties = {
    fontSize: getScaledFontSize(0.893),
    color: 'var(--arc-text-muted)',
};

const headerButtonsStyle: React.CSSProperties = {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 6,
};

const dropzoneStyle: React.CSSProperties = {
    padding: '8px 10px',
    border: '1px dashed var(--arc-border-strong)',
    borderRadius: 'var(--arc-radius-sm)',
    fontSize: getScaledFontSize(0.857),
    color: 'var(--arc-text-muted)',
    textAlign: 'center',
};

const listStyle: React.CSSProperties = {
    display: 'flex',
    flexDirection: 'column',
    gap: 4,
};

const rowStyle: React.CSSProperties = {
    display: 'flex',
    alignItems: 'center',
    gap: 8,
    padding: '6px 8px',
    border: '1px solid var(--arc-border)',
    borderRadius: 'var(--arc-radius-sm)',
    background: 'var(--arc-bg)',
};

const filePathStyle: React.CSSProperties = {
    flex: 1,
    minWidth: 0,
    fontFamily: 'var(--arc-mono)',
    fontSize: getScaledFontSize(0.857),
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
};

const fileSizeStyle: React.CSSProperties = {
    fontSize: getScaledFontSize(0.821),
    color: 'var(--arc-text-muted)',
    whiteSpace: 'nowrap',
};

const rowActionsStyle: React.CSSProperties = {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 4,
    flexShrink: 0,
};

const mutedStyle: React.CSSProperties = {
    fontSize: getScaledFontSize(0.929),
    color: 'var(--arc-text-muted)',
};

const panelErrorStyle: React.CSSProperties = {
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

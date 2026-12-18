import React, { useEffect, useRef, useState } from 'react';

import { useChatConfig } from '../config.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { t } from '../i18n.js';
import { reactive } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import { getScaledFontSize } from '../theme.js';
import type { ImageAttachment } from '../types.js';
import { FolderCombo } from './FolderCombo.js';
import { ContextMeter } from './ContextMeter.js';
import { ModelPicker } from './ModelPicker.js';

/** Props for `Composer`. */
export interface ComposerProps {
    thread: ThreadViewModel;
    placeholder?: string;
    onOpenWorkspaceFiles?(): void;
    className?: string;
    style?: React.CSSProperties;
}

const REMOVE_BTN_STYLE: React.CSSProperties = {
    position: 'absolute',
    top: 4,
    right: 4,
    width: 20,
    height: 20,
    borderRadius: '50%',
    border: 'none',
    background: 'rgba(15, 23, 42, 0.72)',
    color: '#ffffff',
    cursor: 'pointer',
    display: 'inline-flex',
    alignItems: 'center',
    justifyContent: 'center',
    fontSize: getScaledFontSize(0.929),
    lineHeight: 1,
    padding: 0,
};

/** Message composer supporting image paste/drag-drop/picker, working-folder selector, model and
 *  effort picker, live `ContextMeter`, and send/stop controls. */
export const Composer = reactive(function Composer(p: ComposerProps) {
    const thread = p.thread;
    const vm = thread.vm;
    const { icons } = useChatConfig();
    const fileInputRef = useRef<HTMLInputElement>(null);
    const [dragOver, setDragOver] = useState(false);

    const caps = thread.capabilities;
    const visionDisabled = caps.supportsVision === false;
    const visionTooltip = visionDisabled
        ? (caps.visionDisabledReason ?? t('Pictures are not available for this model'))
        : t('Attach picture');
    const runningSubagents = thread.runningSubagents;
    const [confirmingStop, setConfirmingStop] = useState(false);
    useEffect(() => setConfirmingStop(false), [thread.id, thread.isBusy]);

    // A blank prompt resumes a conversation that has follow-ups queued or was cut off
    const canSend = thread.hasDraft || thread.isResumable;
    const workspace = vm.workspace;

    return (
        <div
            {...makePartProps(p, cx('arc-composer', dragOver && 'arc-composer-drag-over'))}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
        >
            {thread.draftPictures.length > 0 && (
                <div className="arc-pictures-row">
                    {thread.draftPictures.map((pic, idx) => (
                        <div
                            key={pic.name ? `${pic.name}-${idx}` : idx}
                            className="arc-picture-thumb"
                        >
                            <img
                                src={pic.url}
                                alt={pic.name ?? t('Attached picture {n}', { n: idx + 1 })}
                            />
                            <button
                                type="button"
                                style={REMOVE_BTN_STYLE}
                                title={t('Remove picture')}
                                aria-label={t('Remove picture')}
                                onClick={() => removePictureAt(idx)}
                            >
                                ×
                            </button>
                        </div>
                    ))}
                </div>
            )}

            <textarea
                className="arc-composer-input"
                value={thread.draftText}
                placeholder={p.placeholder ?? t('Message... (Enter to send, Shift+Enter for newline)')}
                aria-label={t('Message input')}
                onChange={e => thread.setDraftText(e.target.value)}
                onKeyDown={handleKeyDown}
                onPaste={handlePaste}
            />

            <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                multiple
                disabled={visionDisabled}
                style={{ display: 'none' }}
                onChange={handleFileInputChange}
            />

            <div className="arc-composer-toolbar">
                {workspace?.supportsFolders && (
                    <FolderCombo key={thread.id}
                        value={{
                            get: () => thread.workingFolder ?? '',
                            set: value => thread.setWorkingFolder(value || undefined),
                        }}
                        listFolders={() => vm.catalog.listWorkingFolders([thread.workingFolder])}
                        browse={workspace.pickFolder ? handleBrowseFolder : undefined}
                    />
                )}

                {workspace?.mode === 'browser' && p.onOpenWorkspaceFiles && (
                    <button
                        type="button"
                        className="arc-btn"
                        onClick={p.onOpenWorkspaceFiles}
                    >
                        {icons.folder}
                        <span>{t('Files')}</span>
                    </button>
                )}

                <div className="arc-toolbar-spacer" />

                <ContextMeter usage={thread.contextUsage} />

                <button
                    type="button"
                    className="arc-icon-btn"
                    disabled={visionDisabled}
                    title={visionTooltip}
                    aria-label={visionTooltip}
                    onClick={() => fileInputRef.current?.click()}
                >
                    {icons.picture}
                </button>

                <ModelPicker thread={thread} />

                {thread.isBusy && (confirmingStop && runningSubagents > 0 ? (
                    <span className="arc-stop-confirm">
                        <span>{t('Also stop {n} running subagent(s)?', { n: runningSubagents })}</span>
                        <button type="button" className="arc-btn arc-btn-danger" onClick={stopAll}>
                            {t('Stop all')}
                        </button>
                        <button type="button" className="arc-btn" onClick={() => setConfirmingStop(false)}>
                            {t('Cancel')}
                        </button>
                    </span>
                ) : (
                    <button
                        type="button"
                        className="arc-btn arc-btn-danger"
                        onClick={() => (runningSubagents > 0 ? setConfirmingStop(true) : thread.stop())}
                    >
                        {icons.stop}
                        <span>{t('Stop')}</span>
                    </button>
                ))}
                <button
                    type="button"
                    className="arc-btn arc-btn-primary"
                    disabled={!canSend}
                    onClick={submitMessage}
                >
                    {icons.send}
                    <span>{thread.hasDraft || !thread.isResumable ? t('Send') : t('Resume')}</span>
                </button>
            </div>
        </div>
    );

    function submitMessage() {
        if (!canSend) {
            return;
        }
        void (thread.hasDraft ? thread.send(thread.draftText, thread.draftPictures) : thread.resume());
    }

    function stopAll() {
        setConfirmingStop(false);
        thread.stop();
    }

    function handleKeyDown(event: React.KeyboardEvent<HTMLTextAreaElement>) {
        if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            submitMessage();
        }
    }

    function handlePaste(event: React.ClipboardEvent<HTMLTextAreaElement>) {
        if (visionDisabled) {
            return;
        }
        const imageFiles = extractImageFilesFromClipboard(event.clipboardData);
        if (imageFiles.length === 0) {
            return;
        }
        event.preventDefault();
        void attachImageFiles(imageFiles);
    }

    function handleDragOver(event: React.DragEvent<HTMLDivElement>) {
        if (visionDisabled) {
            return;
        }
        const types = Array.from(event.dataTransfer?.types ?? []);
        const hasFiles = types.includes('Files') || (event.dataTransfer?.files?.length ?? 0) > 0;
        if (hasFiles) {
            event.preventDefault();
            setDragOver(true);
        }
    }

    function handleDragLeave(event: React.DragEvent<HTMLDivElement>) {
        if (
            !(event.relatedTarget instanceof Node)
            || !event.currentTarget.contains(event.relatedTarget)
        ) {
            setDragOver(false);
        }
    }

    function handleDrop(event: React.DragEvent<HTMLDivElement>) {
        event.preventDefault();
        setDragOver(false);
        if (visionDisabled) {
            return;
        }
        const imageFiles = filterImageFiles(event.dataTransfer.files);
        if (imageFiles.length > 0) {
            void attachImageFiles(imageFiles);
        }
    }

    function handleFileInputChange(event: React.ChangeEvent<HTMLInputElement>) {
        const files = event.target.files ? filterImageFiles(event.target.files) : [];
        event.target.value = '';
        if (!visionDisabled && files.length > 0) {
            void attachImageFiles(files);
        }
    }

    async function attachImageFiles(files: readonly File[]) {
        const loaded = await readImageFiles(files);
        if (loaded.length > 0) {
            thread.setDraftPictures([...thread.draftPictures, ...loaded]);
        }
    }

    function removePictureAt(index: number) {
        const next = thread.draftPictures.filter((_, i) => i !== index);
        thread.setDraftPictures(next);
    }

    async function handleBrowseFolder() {
        if (!workspace?.pickFolder) {
            return;
        }
        try {
            const chosen = await workspace.pickFolder(thread.workingFolder);
            if (chosen) {
                thread.setWorkingFolder(chosen);
            }
        } catch {
            // Ignore OS picker cancellation or rejection.
        }
    }
});

function extractImageFilesFromClipboard(data: DataTransfer | null): File[] {
    if (!data) {
        return [];
    }
    const found: File[] = [];
    if (data.items && data.items.length > 0) {
        for (let i = 0; i < data.items.length; i++) {
            const item = data.items[i];
            if (item.kind === 'file' && item.type.startsWith('image/')) {
                const file = item.getAsFile();
                if (file) {
                    found.push(file);
                }
            }
        }
    }
    if (found.length === 0 && data.files && data.files.length > 0) {
        return filterImageFiles(data.files);
    }
    return found;
}

function filterImageFiles(fileList: FileList): File[] {
    const out: File[] = [];
    for (let i = 0; i < fileList.length; i++) {
        const file = fileList[i];
        if (file.type.startsWith('image/')) {
            out.push(file);
        }
    }
    return out;
}

async function readImageFiles(files: readonly File[]): Promise<ImageAttachment[]> {
    const settled = await Promise.all(files.map(readOneImageFile));
    const out: ImageAttachment[] = [];
    for (const item of settled) {
        if (item) {
            out.push(item);
        }
    }
    return out;
}

function readOneImageFile(file: File): Promise<ImageAttachment | undefined> {
    return new Promise(resolve => {
        const reader = new FileReader();
        reader.onload = () => {
            if (typeof reader.result === 'string') {
                resolve({
                    url: reader.result,
                    name: file.name || undefined,
                    mimeType: file.type || undefined,
                });
            } else {
                resolve(undefined);
            }
        };
        reader.onerror = () => resolve(undefined);
        reader.readAsDataURL(file);
    });
}

import type { StyleProperties } from '@loyc/hydral/css';
import type {} from '@loyc/hydral-html';
import { c, e, isHtmlHead, m, type ElementKeyEvent } from '@loyc/hydral/react';
import React, { useEffect, useRef, useState, type CSSProperties } from 'react';

import { Slot, useChatConfig } from '../config.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { t } from '../translation.js';
import { reactive } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import { getScaledFontSize } from '../theme.js';
import type { ImageAttachment } from '../types.js';
import { FolderCombo } from './FolderCombo.js';
import { ContextMeter } from './ContextMeter.js';
import { ModelPicker } from './ModelPicker.js';

/** Props for `PromptArea`. */
export interface PromptAreaProps {
    thread: ThreadViewModel;
    placeholder?: string;
    onOpenWorkspaceFiles?(): void;
    /** Whether to show the `ModelPicker` (default: true), e.g. false where the app picks the
     *  model. */
    showModelPicker?: boolean;
    /** Whether the user can attach pictures, by pasting, dropping or choosing them (default: true;
     *  choosing works on HTML heads only). */
    allowPictures?: boolean;
    className?: string;
    style?: React.CSSProperties;
}

const REMOVE_BTN_STYLE: StyleProperties = {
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

/** Prompt area for messages, supporting image paste/drag-drop/picker, working-folder selector,
 *  model and effort picker, live `ContextMeter`, and send/stop controls. Enter sends the message
 *  (Shift+Enter starts a new line), and pictures can be pasted and dropped, on HTML heads. */
export const PromptArea = reactive(function PromptArea(p: PromptAreaProps) {
    const thread = p.thread;
    const vm = thread.vm;
    const { icons } = useChatConfig();
    const fileInputRef = useRef<HTMLInputElement>(null);
    const [dragOver, setDragOver] = useState(false);

    const caps = thread.capabilities;
    const allowPictures = p.allowPictures !== false;
    const visionDisabled = caps.supportsVision === false || !allowPictures;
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
        <c.Div {...makePartProps(p, cx('arc-prompt-area', dragOver && 'arc-prompt-area-drag-over'))}
            htmlDiv={{ onDragOver: handleDragOver, onDragLeave: handleDragLeave, onDrop: handleDrop }}>
            <Slot name="prompt.above" context={{ thread }} />
            {thread.draftPictures.length > 0 && (
                <c.Div className="arc-pictures-row">
                    {thread.draftPictures.map((pic, idx) => {
                        const name = pic.name ?? t('Attached picture {n}', { n: idx + 1 });
                        return (
                            <c.Div key={pic.name ? `${pic.name}-${idx}` : idx} className="arc-picture-thumb">
                                <c.Html fallback={<m.Span>{name}</m.Span>}><img src={pic.url} alt={name} /></c.Html>
                                <m.Button style={REMOVE_BTN_STYLE} title={t('Remove picture')}
                                    aria-label={t('Remove picture')} onClick={() => removePictureAt(idx)}>
                                    ×
                                </m.Button>
                            </c.Div>
                        );
                    })}
                </c.Div>
            )}

            <e.TextArea className="arc-prompt-area-input" label={t('Message input')} labelPlacement="none"
                placeholder={p.placeholder ?? t('Message... (Enter to send, Shift+Enter for newline)')}
                value={{ get: () => thread.draftText, set: text => thread.setDraftText(text) }}
                onKeyDownCapture={handleKeyDown} htmlTextArea={{ onPaste: handlePaste }} />

            <c.Div className="arc-prompt-area-toolbar">
                <Slot name="prompt.toolbar.start" context={{ thread }} />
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
                    <m.Button className="arc-btn" onClick={p.onOpenWorkspaceFiles}>
                        {icons.folder}
                        <m.Span>{t('Files')}</m.Span>
                    </m.Button>
                )}

                <c.Div className="arc-toolbar-spacer" />

                <ContextMeter usage={thread.contextUsage} />

                {allowPictures && isHtmlHead() && (
                    <>
                        <c.Html>
                            <input ref={fileInputRef} type="file" accept="image/*" multiple disabled={visionDisabled}
                                style={{ display: 'none' }} onChange={handleFileInputChange} />
                        </c.Html>
                        <m.Button className="arc-icon-btn" disabled={visionDisabled} title={visionTooltip}
                            aria-label={visionTooltip} onClick={() => fileInputRef.current?.click()}>
                            {icons.picture}
                        </m.Button>
                    </>
                )}

                {p.showModelPicker !== false && <ModelPicker thread={thread} />}

                {thread.isBusy && (confirmingStop && runningSubagents > 0 ? (
                    <c.Div className="arc-stop-confirm">
                        <m.Span>{t('Also stop {n} running subagent(s)?', { n: runningSubagents })}</m.Span>
                        <m.Button className="arc-btn arc-btn-danger" onClick={stopAll}>
                            {t('Stop all')}
                        </m.Button>
                        <m.Button className="arc-btn" onClick={() => setConfirmingStop(false)}>
                            {t('Cancel')}
                        </m.Button>
                    </c.Div>
                ) : (
                    <m.Button className="arc-btn arc-btn-danger"
                        onClick={() => (runningSubagents > 0 ? setConfirmingStop(true) : thread.stop())}>
                        {icons.stop}
                        <m.Span>{t('Stop')}</m.Span>
                    </m.Button>
                ))}
                <m.Button className="arc-btn arc-btn-primary" disabled={!canSend} onClick={submitMessage}>
                    {icons.send}
                    <m.Span>{thread.hasDraft || !thread.isResumable ? t('Send') : t('Resume')}</m.Span>
                </m.Button>
                <Slot name="prompt.toolbar.end" context={{ thread }} />
            </c.Div>
        </c.Div>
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

    // In the capture phase, since a terminal's text area handles Enter before the event bubbles
    function handleKeyDown(event: ElementKeyEvent) {
        if (isSendKey(event)) {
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

/** Whether a key pressed in a prompt sends it: Enter without Shift, unless it confirms text in an
 *  input method (IME). */
export function isSendKey(event: ElementKeyEvent & { nativeEvent?: { isComposing?: boolean } }): boolean {
    return event.key === 'Enter' && !event.shiftKey && !event.nativeEvent?.isComposing;
}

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

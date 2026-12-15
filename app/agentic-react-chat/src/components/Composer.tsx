import React, { useEffect, useRef, useState } from 'react';

import { useChatConfig } from '../config.js';
import type { ChatController } from '../core/ChatController.js';
import { t } from '../i18n.js';
import { reactive, useWatched } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import type { AgentHarness, EffortLevel, ImageAttachment } from '../types.js';
import { FolderCombo } from './FolderCombo.js';
import { ContextMeter } from './ContextMeter.js';

/** Props for `Composer`. */
export interface ComposerProps {
    controller: ChatController;
    placeholder?: string;
    onOpenWorkspaceFiles?(): void;
    className?: string;
    style?: React.CSSProperties;
}

const EFFORT_LABELS: Record<EffortLevel, string> = {
    none: 'Off',
    minimal: 'Minimal',
    low: 'Low',
    medium: 'Medium',
    high: 'High',
    xhigh: 'Extra high',
    max: 'Max',
};
/** Effort levels offered for models that don't list theirs. */
const DEFAULT_EFFORTS: readonly EffortLevel[] = ['none', 'low', 'medium', 'high'];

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
    fontSize: 13,
    lineHeight: 1,
    padding: 0,
};

/** Message composer supporting image paste/drag-drop/picker, working-folder selector, effort
 *  picker, live `ContextMeter`, and send/stop controls. */
export const Composer = reactive(function Composer(p: ComposerProps) {
    const controller = useWatched(p.controller);
    const { icons } = useChatConfig();
    const fileInputRef = useRef<HTMLInputElement>(null);
    const [dragOver, setDragOver] = useState(false);

    const caps = controller.capabilities;
    const visionDisabled = caps.supportsVision === false;
    const visionTooltip = visionDisabled
        ? (caps.visionDisabledReason ?? t('Pictures are not available for this model'))
        : t('Attach picture');
    const efforts = controller.modelInfo?.efforts ?? DEFAULT_EFFORTS;
    const runningSubagents = controller.runningSubagents;
    const [confirmingStop, setConfirmingStop] = useState(false);
    useEffect(() => setConfirmingStop(false), [controller.activeThreadId, controller.busy]);
    const modelChoices = listModelChoices(controller);
    const harnessIds = [...new Set(modelChoices.map(choice => choice.harness.id))];

    const canSend = controller.composerDraft.trim().length > 0 || controller.composerPictures.length > 0;
    const workspace = controller.workspace;

    return (
        <div
            {...makePartProps(p, cx('arc-composer', dragOver && 'arc-composer-drag-over'))}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
        >
            {controller.composerPictures.length > 0 && (
                <div className="arc-pictures-row">
                    {controller.composerPictures.map((pic, idx) => (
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
                value={controller.composerDraft}
                placeholder={p.placeholder ?? t('Message... (Enter to send, Shift+Enter for newline)')}
                aria-label={t('Message input')}
                onChange={e => controller.setComposerDraft(e.target.value)}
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
                    <FolderCombo key={controller.activeThreadId ?? 'new'}
                        value={{
                            get: () => controller.workingFolder ?? '',
                            set: value => controller.setWorkingFolder(value || undefined),
                        }}
                        listFolders={() => controller.listWorkingFolders()}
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

                <ContextMeter usage={controller.contextUsage} />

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

                {modelChoices.length > 1 && (
                    <select
                        className="arc-select"
                        value={makeChoiceKey(controller.harness.id, controller.model)}
                        aria-label={t('Model')}
                        title={t('Model')}
                        onChange={e => {
                            const choice = modelChoices.find(item => item.key === e.target.value);
                            if (choice) {
                                controller.setModel(choice.model, choice.harness.id);
                            }
                        }}
                    >
                        {harnessIds.length > 1
                            ? harnessIds.map(id => (
                                <optgroup key={id} label={controller.harnesses.find(h => h.id === id)?.name ?? id}>
                                    {renderModelOptions(modelChoices.filter(choice => choice.harness.id === id))}
                                </optgroup>
                            ))
                            : renderModelOptions(modelChoices)}
                    </select>
                )}

                {efforts.length > 0 && (
                    <select
                        className="arc-select"
                        value={controller.effort ?? ''}
                        aria-label={t('Effort')}
                        title={t('Reasoning effort')}
                        onChange={e => controller.setEffort(efforts.find(effort => effort === e.target.value))}
                    >
                        <option value="">{t('Default')}</option>
                        {efforts.map(effort => <option key={effort} value={effort}>{t(EFFORT_LABELS[effort])}</option>)}
                    </select>
                )}

                {controller.busy && (confirmingStop && runningSubagents > 0 ? (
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
                        onClick={() => (runningSubagents > 0 ? setConfirmingStop(true) : controller.stop())}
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
                    <span>{t('Send')}</span>
                </button>
            </div>
        </div>
    );

    function submitMessage() {
        if (!canSend) {
            return;
        }
        void controller.send(controller.composerDraft, controller.composerPictures);
    }

    function stopAll() {
        setConfirmingStop(false);
        controller.stop();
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
        const threadId = controller.activeThreadId;
        const loaded = await readImageFiles(files);
        if (loaded.length > 0 && controller.activeThreadId === threadId) {
            controller.setComposerPictures([...controller.composerPictures, ...loaded]);
        }
    }

    function removePictureAt(index: number) {
        const next = controller.composerPictures.filter((_, i) => i !== index);
        controller.setComposerPictures(next);
    }

    async function handleBrowseFolder() {
        if (!workspace?.pickFolder) {
            return;
        }
        try {
            const threadId = controller.activeThreadId;
            const chosen = await workspace.pickFolder(controller.workingFolder);
            if (chosen && threadId === controller.activeThreadId) {
                controller.setWorkingFolder(chosen);
            }
        } catch {
            // Ignore OS picker cancellation or rejection.
        }
    }
});

interface ModelChoice {
    key: string;
    harness: AgentHarness;
    /** `undefined` for the default model of a harness that lists none. */
    model: string | undefined;
    label: string;
}

/** Lists each harness's models, or the harness itself if it lists none. */
function listModelChoices(controller: ChatController): ModelChoice[] {
    return controller.harnesses.flatMap((harness): ModelChoice[] => {
        const listed = controller.models.filter(model => model.harnessId === harness.id);
        return listed.length > 0
            ? listed.map(model => ({
                key: makeChoiceKey(harness.id, model.id), harness, model: model.id, label: model.name ?? model.id,
            }))
            : [{
                key: makeChoiceKey(harness.id, undefined), harness, model: undefined, label: harness.name ?? harness.id,
            }];
    });
}

function makeChoiceKey(harnessId: string, model: string | undefined): string {
    return `${harnessId}\n${model ?? ''}`;
}

function renderModelOptions(choices: readonly ModelChoice[]) {
    return choices.map(choice => <option key={choice.key} value={choice.key}>{choice.label}</option>);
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

import React from 'react';

import { useChatConfig } from '../config.js';
import { t } from '../i18n.js';
import { reactive } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import type { MarginNote, PartStyle } from '../types.js';

/** Props for `MarginNotes`. */
export interface MarginNotesProps extends PartStyle {
    notes: readonly MarginNote[];
    onUpdateNote?: (noteId: string, text: string) => void;
    onDeleteNote?: (noteId: string) => void;
    onCopyToChat?: (noteId: string) => void;
}

/** Renders user notes-to-self for a single block (which `BlockGutter` floats at its right), with
 *  inline editing, deletion, and a `⛛` copy-to-chat button that transitions to `✓` once copied. */
export const MarginNotes = reactive(function MarginNotes(p: MarginNotesProps) {
    const config = useChatConfig();

    if (p.notes.length === 0) {
        return null;
    }

    return (
        <aside
            {...makePartProps(p, 'arc-margin-notes')}
            aria-label={t('Margin notes')}
        >
            {p.notes.map(note => {
                const copied = Boolean(note.copiedToChat);
                return (
                    <div
                        key={note.id}
                        className={cx('arc-margin-note', copied && 'arc-margin-note-copied')}
                        data-note-id={note.id}
                    >
                        <textarea
                            className="arc-margin-note-input"
                            aria-label={t('Margin note')}
                            placeholder={t('Write a note...')}
                            value={note.text}
                            rows={2}
                            onChange={e => p.onUpdateNote?.(note.id, e.target.value)}
                        />
                        <div className="arc-margin-note-actions">
                            <button
                                type="button"
                                className={cx('arc-note-btn arc-note-copy', copied && 'arc-note-copied')}
                                title={copied ? t('Copied to chat') : t('Copy note to chat')}
                                aria-label={copied ? t('Copied to chat') : t('Copy note to chat')}
                                disabled={copied}
                                onClick={() => p.onCopyToChat?.(note.id)}
                            >
                                {copied ? config.icons.copied : config.icons.copyToChat}
                            </button>
                            <button
                                type="button"
                                className="arc-note-btn arc-note-delete"
                                title={t('Delete note')}
                                aria-label={t('Delete note')}
                                onClick={() => p.onDeleteNote?.(note.id)}
                            >
                                {config.icons.close}
                            </button>
                        </div>
                    </div>
                );
            })}
        </aside>
    );
});

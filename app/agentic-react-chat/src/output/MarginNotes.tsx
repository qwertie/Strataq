import { c, e, m } from '@loyc/hydral/react';
import type {} from '@loyc/hydral-html';
import React from 'react';

import { Slot, useChatConfig } from '../config.js';
import { reactive } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import { t } from '../translation.js';
import type { MarginNote, PartStyle } from '../types.js';

/** Props for `MarginNotes`. */
export interface MarginNotesProps extends PartStyle {
    notes: readonly MarginNote[];
    onUpdateNote?: (noteId: string, text: string) => void;
    onDeleteNote?: (noteId: string) => void;
    onCopyToChat?: (noteId: string) => void;
}

/** Renders user notes-to-self for a single block (which `BlockGutter` floats at its right, or puts
 *  under the block on heads without floats), with inline editing, deletion, and a `⛛`
 *  copy-to-chat button that transitions to `✓` once copied. */
export const MarginNotes = reactive(function MarginNotes(p: MarginNotesProps) {
    const config = useChatConfig();

    if (p.notes.length === 0) {
        return null;
    }

    return (
        <c.FlexCol {...makePartProps(p, 'arc-margin-notes')} role="complementary" aria-label={t('Margin notes')}>
            {p.notes.map(note => {
                const copied = Boolean(note.copiedToChat);
                const copyLabel = copied ? t('Copied to chat') : t('Copy note to chat');
                return (
                    <c.FlexCol key={note.id} className={cx('arc-margin-note', copied && 'arc-margin-note-copied')}
                        htmlDiv={{ ['data-note-id' as string]: note.id }}>
                        <e.TextArea
                            className="arc-margin-note-input"
                            label={t('Margin note')}
                            labelPlacement="none"
                            placeholder={t('Write a note...')}
                            value={{
                                get: () => note.text,
                                set: p.onUpdateNote && (text => p.onUpdateNote?.(note.id, text)),
                            }}
                            htmlTextArea={{ rows: 2 }}
                        />
                        <c.FlexRow className="arc-margin-note-actions">
                            <Slot name="note.actions" context={{ note }} />
                            <m.Button
                                className={cx('arc-note-btn arc-note-copy', copied && 'arc-note-copied')}
                                title={copyLabel}
                                aria-label={copyLabel}
                                disabled={copied}
                                onClick={() => p.onCopyToChat?.(note.id)}
                            >
                                {copied ? config.icons.copied : config.icons.copyToChat}
                            </m.Button>
                            <m.Button
                                className="arc-note-btn arc-note-delete"
                                title={t('Delete note')}
                                aria-label={t('Delete note')}
                                onClick={() => p.onDeleteNote?.(note.id)}
                            >
                                {config.icons.close}
                            </m.Button>
                        </c.FlexRow>
                    </c.FlexCol>
                );
            })}
        </c.FlexCol>
    );
});

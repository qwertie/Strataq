import React from 'react';

import type { ChatController } from '../core/ChatController.js';
import { t } from '../i18n.js';
import { reactive, useWatched } from '../reactivity.js';
import { makePartProps } from '../styles.js';
import type { PartStyle } from '../types.js';
import { UserMessageContent } from './MessageList.js';

/** Props for `FollowupQueue`. */
export interface FollowupQueueProps extends PartStyle {
    controller: ChatController;
}

/** Messages sent while the agent works, awaiting delivery, each with Edit, Send soon (a toggle)
 *  and Interrupt buttons. `AgentChat` pins it above the composer. */
export const FollowupQueue = reactive(function FollowupQueue(p: FollowupQueueProps) {
    const controller = useWatched(p.controller);
    if (controller.followups.length === 0) {
        return null;
    }
    return (
        <div {...makePartProps(p, 'arc-followups')}>
            {controller.followups.map(followup => (
                <div key={followup.id} className="arc-followup">
                    <UserMessageContent text={followup.text} pictures={followup.pictures} />
                    <div className="arc-followup-actions">
                        <button type="button" className="arc-btn"
                            onClick={() => controller.editFollowup(followup.id)}>
                            {t('Edit')}
                        </button>
                        <button type="button" className="arc-btn" aria-pressed={followup.soon}
                            onClick={() => controller.setFollowupSoon(followup.id, !followup.soon)}>
                            {t('Send soon')}
                            <span className="arc-followup-check" aria-hidden="true">{followup.soon ? '✓' : ''}</span>
                        </button>
                        <button type="button" className="arc-btn"
                            onClick={() => controller.interruptWithFollowup(followup.id)}>
                            {t('Interrupt')}
                        </button>
                    </div>
                </div>
            ))}
        </div>
    );
});

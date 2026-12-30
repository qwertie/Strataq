import { c, m } from '@loyc/hydral/react';
import React from 'react';

import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { t } from '../translation.js';
import { reactive } from '../reactivity.js';
import { makePartProps } from '../styles.js';
import type { PartStyle } from '../types.js';
import { UserMessageContent } from '../output/turn-renderers.js';

/** Props for `FollowupQueue`. */
export interface FollowupQueueProps extends PartStyle {
    thread: ThreadViewModel;
}

/** Messages sent while the agent works, awaiting delivery, each with Edit, Send soon (a toggle)
 *  and Interrupt buttons. `AgentChat` pins it above the prompt area. */
export const FollowupQueue = reactive(function FollowupQueue(p: FollowupQueueProps) {
    const thread = p.thread;
    if (thread.followups.length === 0) {
        return null;
    }
    return (
        <c.Div {...makePartProps(p, 'arc-followups')}>
            {thread.followups.map(followup => (
                <c.Div key={followup.id} className="arc-followup">
                    <UserMessageContent text={followup.text} pictures={followup.pictures} />
                    <c.Div className="arc-followup-actions">
                        <m.Button className="arc-btn" onClick={() => thread.editFollowup(followup.id)}>
                            {t('Edit')}
                        </m.Button>
                        <m.Button className="arc-btn" aria-pressed={followup.soon}
                            onClick={() => thread.setFollowupSoon(followup.id, !followup.soon)}>
                            {t('Send soon')}
                            <m.Span className="arc-followup-check" aria-hidden>{followup.soon ? '✓' : ''}</m.Span>
                        </m.Button>
                        <m.Button className="arc-btn" onClick={() => thread.interruptWithFollowup(followup.id)}>
                            {t('Interrupt')}
                        </m.Button>
                    </c.Div>
                </c.Div>
            ))}
        </c.Div>
    );
});

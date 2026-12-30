import { c } from '@loyc/hydral/react';
import React, { useEffect } from 'react';

import type { ArcViewModel } from '../core/ArcViewModel.js';
import { SubagentHeader } from '../output/SubagentHeader.js';
import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';
import { t } from '../translation.js';
import { ThreadTranscript } from './ThreadTranscript.js';

/** Props for `SubagentTab`. */
export interface SubagentTabProps {
    vm: ArcViewModel;
    /** `ThreadMeta.id` of a subagent's conversation. */
    threadId: string;
    className?: string;
}

/** A subagent's conversation, read-only and live, for a pane. */
export const SubagentTab = reactive(function SubagentTab(p: SubagentTabProps) {
    const thread = p.vm.findThread(p.threadId);
    useEffect(() => {
        void p.vm.getThread(p.threadId).load();
    }, [p.vm, p.threadId]);
    const meta = thread?.meta;
    const agent = meta?.agent;
    const parent = meta?.parentId === undefined ? undefined : p.vm.findThread(meta.parentId);
    return (
        <c.Div className={cx('arc-subagent-tab', p.className)}>
            {agent && (
                <c.Div className="arc-subagent-tab-header" title={t("Only the subagent's report reaches the agent")}>
                    <SubagentHeader agent={agent} onStop={parent && (() => parent.stopAgent(agent.id))} />
                </c.Div>
            )}
            {thread && <ThreadTranscript thread={thread} emptyState={t('No messages yet')} />}
        </c.Div>
    );
});

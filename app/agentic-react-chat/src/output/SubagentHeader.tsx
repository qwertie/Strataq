import { c, m } from '@loyc/hydral/react';
import React from 'react';

import { t } from '../translation.js';
import type { SubagentRecord, SubagentStatus } from '../types.js';

const STATUS_LABELS: Record<SubagentStatus, string> = {
    running: 'Running',
    done: 'Done',
    stopped: 'Stopped',
    failed: 'Failed',
};

/** Props for `SubagentHeader`. */
export interface SubagentHeaderProps {
    agent: Pick<SubagentRecord, 'id' | 'name' | 'model' | 'status'>;
    /** Stops the subagent; without it, there is no Stop button. */
    onStop?(): void;
}

/** A subagent's name, model and status, with a Stop button while it runs. */
export function SubagentHeader(p: SubagentHeaderProps) {
    const { agent } = p;
    return (
        <c.FlexRow className="arc-subagent-header" gap={8}>
            <m.Span className="arc-subagent-name">
                {[agent.name ?? t('Subagent'), agent.model].filter(Boolean).join(' · ')}
            </m.Span>
            <m.Span className="arc-subagent-status">{t(STATUS_LABELS[agent.status])}</m.Span>
            {agent.status === 'running' && p.onStop && (
                <m.Button className="arc-btn arc-btn-danger" onClick={p.onStop}>
                    {t('Stop')}
                </m.Button>
            )}
        </c.FlexRow>
    );
}

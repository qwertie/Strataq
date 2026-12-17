import React from 'react';

import { t } from '../i18n.js';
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
        <span className="arc-subagent-header">
            <span className="arc-subagent-name">
                {[agent.name ?? t('Subagent'), agent.model].filter(Boolean).join(' · ')}
            </span>
            <span className="arc-subagent-status">{t(STATUS_LABELS[agent.status])}</span>
            {agent.status === 'running' && p.onStop && (
                <button type="button" className="arc-btn arc-btn-danger" onClick={p.onStop}>
                    {t('Stop')}
                </button>
            )}
        </span>
    );
}

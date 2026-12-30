import { AgentChat } from 'agentic-react-chat';

import type { DemoViewProps } from './view-parts.js';

/** ARC's assembled shell, `AgentChat`, as an app gets it out of the box. */
export function DefaultView(p: DemoViewProps) {
    return (
        <AgentChat
            vm={p.vm}
            initialSidebarOpen={!p.isPhone && !matchMedia('(max-width: 720px)').matches}
            placeholder={p.placeholder}
            emptyState={p.gate}
        />
    );
}

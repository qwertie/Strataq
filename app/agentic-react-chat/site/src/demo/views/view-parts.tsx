import { c } from '@loyc/hydral/react';
import {
    FollowupQueue, PromptArea, ThreadTranscript, useShellProps, type ArcViewModel,
    type PromptAreaProps, type ThreadTranscriptProps, type ThreadViewModel,
} from 'agentic-react-chat';
import type { ReactNode } from 'react';

/** What every view of the demo gets. All views share one `ArcViewModel`, and so the same
 *  conversations. */
export interface DemoViewProps {
    vm: ArcViewModel;
    /** Shown in an empty conversation: the model's Load button and download progress. */
    gate: ReactNode;
    placeholder: string;
    /** Whether the view is in a phone's frame, which is narrow even if the page is wide. */
    isPhone?: boolean;
}

/** The root of a view assembled from ARC's parts: an `arc-shell` in the ambient `ChatConfig`'s
 *  theme, as `AgentChat` makes. */
export function ViewShell(p: { className: string; children?: ReactNode }) {
    const shellProps = useShellProps({ className: `demo-view ${p.className}` });
    return <c.Div {...shellProps}>{p.children}</c.Div>;
}

/** A conversation's transcript with a prompt area pinned under it, as in `AgentChat`, and
 *  `abovePrompt` between them. */
export function ChatPane(p: {
    thread: ThreadViewModel;
    gate: ReactNode;
    placeholder: string;
    abovePrompt?: ReactNode;
    turnFilter?: ThreadTranscriptProps['turnFilter'];
    promptProps?: Partial<PromptAreaProps>;
}) {
    return (
        <ThreadTranscript
            thread={p.thread}
            emptyState={p.gate}
            turnFilter={p.turnFilter}
            footer={(
                <c.Div className="arc-prompt-area-dock">
                    <FollowupQueue thread={p.thread} />
                    {p.abovePrompt}
                    <PromptArea thread={p.thread} placeholder={p.placeholder} {...p.promptProps} />
                </c.Div>
            )}
        />
    );
}

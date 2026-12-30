import { c, m } from '@loyc/hydral/react';
import { reactive, type ThreadViewModel } from 'agentic-react-chat';
import { useEffect, useRef, useState, type ReactNode } from 'react';

import { ChatPane, ViewShell, type DemoViewProps } from './view-parts.js';

/** Shows one step of the conversation at a time (a prompt and the agent's reply), with Previous
 *  and Next buttons above the prompt area. Sending a prompt moves to its new step. */
export const WizardView = reactive(function WizardView(p: DemoViewProps) {
    const thread = p.vm.active;
    return (
        <ViewShell className="demo-wizard">
            {thread && <WizardSteps key={thread.id} thread={thread} gate={p.gate} placeholder={p.placeholder} />}
        </ViewShell>
    );
});

const WizardSteps = reactive(function WizardSteps(p: {
    thread: ThreadViewModel;
    gate: ReactNode;
    placeholder: string;
}) {
    const thread = p.thread;
    const starts = getStepStarts(thread);
    // The first turn of the step shown, or undefined to follow the latest step
    const [chosen, setChosen] = useState<number>();
    const index = chosen === undefined
        ? starts.length - 1
        : Math.max(0, starts.findLastIndex(turnIndex => turnIndex <= chosen));
    const start = starts[index] ?? 0;
    const end = starts[index + 1] ?? Infinity;
    const canGoBack = index > 0 || thread.hasEarlierTurns;
    const canGoOn = index < starts.length - 1;

    // A new step starts when the user sends a prompt (loading earlier turns adds steps before)
    const latestStart = starts.at(-1);
    const shownLatest = useRef(latestStart);
    useEffect(() => {
        if (latestStart !== undefined && latestStart > (shownLatest.current ?? -1)) {
            setChosen(undefined);
        }
        shownLatest.current = latestStart;
    }, [latestStart]);

    return (
        <>
            <c.Div className="demo-wizard-head">
                <m.Span className="demo-wizard-title">{thread.title}</m.Span>
                {starts.length > 0 && (
                    <m.Span className="demo-wizard-step">
                        Step {index + 1} of {starts.length}{thread.hasEarlierTurns ? '+' : ''}
                    </m.Span>
                )}
                <c.Html>
                    <span className="demo-wizard-dots" aria-hidden="true">
                        {starts.slice(-12).map(dotStart => (
                            <i key={dotStart} className={dotStart === start ? 'is-current' : undefined} />
                        ))}
                    </span>
                </c.Html>
                <m.Button className="demo-btn" onClick={() => void thread.vm.newThread()}>Start over</m.Button>
            </c.Div>
            <ChatPane
                thread={thread}
                gate={p.gate}
                placeholder={p.placeholder}
                turnFilter={(_turn, turnIndex) => turnIndex >= start && turnIndex < end}
                abovePrompt={starts.length > 0 && (
                    <c.Div className="demo-wizard-nav" role="navigation" aria-label="Steps">
                        <m.Button className="demo-btn" disabled={!canGoBack} onClick={() => void goBack()}>
                            ← Previous
                        </m.Button>
                        <m.Button className="demo-btn" disabled={!canGoOn}
                            onClick={() => setChosen(index + 1 === starts.length - 1 ? undefined : starts[index + 1])}>
                            Next →
                        </m.Button>
                    </c.Div>
                )}
            />
        </>
    );

    async function goBack() {
        if (index > 0) {
            setChosen(starts[index - 1]);
        } else {
            await thread.loadEarlierTurns();
            const earlier = getStepStarts(thread).filter(turnIndex => turnIndex < start);
            setChosen(earlier.at(-1) ?? start);
        }
    }
});

/** Gets the index (in the conversation) of the first turn of each loaded step: each prompt of the
 *  user, plus the first loaded turn if earlier turns aren't loaded. */
function getStepStarts(thread: ThreadViewModel): number[] {
    const first = thread.firstTurnIndex;
    const starts = thread.turns.flatMap((turn, i) => (turn.role === 'user' && turn.sender !== 'harness'
        ? [first + i]
        : []));
    if (thread.turns.length > 0 && starts[0] !== first) {
        starts.unshift(first);
    }
    return starts;
}

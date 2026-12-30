import { c, e, m, type ElementKeyEvent } from '@loyc/hydral/react';
import { ChatConfig, isSendKey, reactive, ThreadTranscript, type ThreadViewModel } from 'agentic-react-chat';
import { useState, type CSSProperties } from 'react';

import { FakeCompany } from './FakeCompany.js';
import { ViewShell, type DemoViewProps } from './view-parts.js';

/** A company's homepage with a support chat floating over it: one conversation (the selected one,
 *  shared with the other views) under a "Talk to us" banner, with a plain text box and Send, and
 *  without the buttons beside its blocks. It starts as a launcher in the bottom-right corner, to
 *  which a marquee of lights points. */
export const CustomerServiceView = reactive(function CustomerServiceView(p: DemoViewProps) {
    const thread = p.vm.active;
    const [isOpen, setOpen] = useState(false);
    return (
        <ViewShell className="demo-service">
            <c.Html fallback={<ShopSign />}><FakeCompany /></c.Html>
            {isOpen ? (
                <c.Div className="demo-service-chat" role="complementary" aria-label="Customer service">
                    <c.Div className="demo-talk-banner">
                        <c.Html><span className="demo-talk-avatar" aria-hidden="true">☺</span></c.Html>
                        <c.Div className="demo-talk-text">
                            <m.Span className="demo-talk-title" class="strong">Talk to us</m.Span>
                            <m.Span class="small">Our genuine fake humans reply in seconds</m.Span>
                        </c.Div>
                        <m.Button className="demo-talk-close" aria-label="Minimize chat" title="Minimize chat"
                            onClick={() => setOpen(false)}>
                            <c.Html fallback={<m.Span>▾</m.Span>}><ChevronDownIcon /></c.Html>
                        </m.Button>
                    </c.Div>
                    {thread && (
                        <ChatConfig blockControls={false}>
                            <ThreadTranscript
                                thread={thread}
                                emptyState={p.gate}
                                footer={<SimplePrompt thread={thread} placeholder="Ask about our fakes…" />}
                            />
                        </ChatConfig>
                    )}
                </c.Div>
            ) : (
                <c.Html fallback={
                    <m.Button className="demo-btn demo-btn-primary demo-shop-chat" onClick={() => setOpen(true)}>
                        Chat with us!
                    </m.Button>
                }>
                    <ChatLauncher onOpen={() => setOpen(true)} />
                </c.Html>
            )}
        </ViewShell>
    );
});

/** The shop in heads that can't show its homepage. */
function ShopSign() {
    return (
        <c.Div className="demo-shop-sign">
            <m.Span className="demo-shop-name">Fake Company Ltd</m.Span>
            <m.Span>Genuinely fake since 2019. Luxury, minus the luxury.</m.Span>
        </c.Div>
    );
}

/** The round button that opens the chat, under a tacky marquee whose chasing bulbs point at it. */
function ChatLauncher(p: { onOpen(): void }) {
    return (
        <div className="demo-launcher-area">
            <div className="demo-marquee" aria-hidden="true">
                <Bulbs count={MARQUEE_BULBS} className="demo-marquee-bulbs" />
                <span className="demo-marquee-text">Chat with us!</span>
                <Bulbs count={MARQUEE_BULBS} className="demo-marquee-bulbs" />
            </div>
            <svg className="demo-marquee-arrow" viewBox="0 0 92 68" width="92" height="68" aria-hidden="true">
                {ARROW_BULBS.map(([x, y, step]) => (
                    <circle key={`${x},${y}`} className="demo-bulb demo-arrow-bulb" cx={x} cy={y} r="4"
                        style={{ '--i': step } as CSSProperties} />
                ))}
            </svg>
            <button type="button" className="demo-launcher" aria-label="Chat with us" onClick={p.onOpen}>
                <ChatIcon />
            </button>
        </div>
    );
}

/** A row of light bulbs that chase each other in threes. */
function Bulbs(p: { count: number; className: string }) {
    return (
        <span className={p.className}>
            {Array.from({ length: p.count }, (_, i) => (
                <i key={i} className="demo-bulb" style={{ '--i': i % 3 } as CSSProperties} />
            ))}
        </span>
    );
}

const MARQUEE_BULBS = 11;

/** The bulbs of the arrow from the marquee down to the launcher (x, y and when each lights): a
 *  curve, then the wings of its head. */
const ARROW_BULBS: readonly (readonly [number, number, number])[] = [
    [8, 4, 0], [28, 6, 1], [45, 10, 2], [57, 18, 3], [67, 30, 4], [72, 44, 5], [74, 62, 6],
    [63, 51, 6], [85, 51, 6],
];

function ChatIcon() {
    return (
        <svg viewBox="0 0 24 24" width="30" height="30" aria-hidden="true">
            <path fill="currentColor" d="M12 3C6.5 3 2 6.6 2 11c0 2.4 1.3 4.6 3.4 6.1-.2 1.5-.9 2.9-2 3.9 2.2 0
                4.2-.8 5.6-2 1 .3 2 .4 3 .4 5.5 0 10-3.6 10-8S17.5 3 12 3Z" />
            <circle cx="8" cy="11" r="1.3" fill="#db2777" />
            <circle cx="12" cy="11" r="1.3" fill="#db2777" />
            <circle cx="16" cy="11" r="1.3" fill="#db2777" />
        </svg>
    );
}

function ChevronDownIcon() {
    return (
        <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
            <path d="m6 9 6 6 6-6" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round"
                strokeLinejoin="round" />
        </svg>
    );
}

/** A text box and a Send button: no model picker, pictures or other extras. */
const SimplePrompt = reactive(function SimplePrompt(p: { thread: ThreadViewModel; placeholder: string }) {
    const thread = p.thread;
    return (
        <c.Div className="demo-simple-prompt">
            <e.TextBox
                label="Message"
                labelPlacement="none"
                placeholder={p.placeholder}
                value={{ get: () => thread.draftText, set: text => thread.setDraftText(text) }}
                onKeyDownCapture={handleKeyDown}
            />
            <m.Button className="demo-btn demo-btn-primary" primary disabled={!thread.draftText.trim()} onClick={send}>
                Send
            </m.Button>
        </c.Div>
    );

    function send() {
        void thread.send(thread.draftText);
    }

    function handleKeyDown(event: ElementKeyEvent) {
        if (isSendKey(event)) {
            event.preventDefault();
            send();
        }
    }
});

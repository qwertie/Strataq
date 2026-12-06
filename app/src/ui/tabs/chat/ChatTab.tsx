import { observer } from '@legendapp/state/react';
import { useEffect, useRef, useState } from 'react';

import { Button, NumberField, Select, TextArea } from '../../common/fields.tsx';
import { Expander, FlexColumn, FlexRow } from '../../common/layout.tsx';
import { Markdown } from '../../common/Markdown.tsx';
import { server$ } from '../../data/server.ts';
import { chat$, sendMessage, stopAnswer, type ChatTurn } from './chat-store.ts';

/** Reasoning effort choices; empty means the model's default. */
const EFFORTS = [['none', 'Off'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High']] as const;

/** The Chat tab: a conversation with the loaded model, kept in the browser. */
export const ChatTab = observer(function ChatTab() {
    const turns = chat$.turns.get(), busy = chat$.busy.get();
    const model = server$.status.get()?.model;
    const [draft, setDraft] = useState('');
    const log = useRef<HTMLDivElement>(null);
    // Follow the answer as it streams in, unless the reader scrolled up
    useEffect(() => {
        const el = log.current;
        if (el && el.scrollHeight - el.scrollTop - el.clientHeight < 120)
            el.scrollTop = el.scrollHeight;
    });
    const send = () => {
        if (draft.trim() && !busy && model) {
            void sendMessage(draft.trim());
            setDraft('');
        }
    };

    return (
        <div className="chat">
            <div className="chat-log" ref={log}>
                {!turns.length && <div className="muted" style={{ margin: 'auto' }}>
                    {model ? `Ask ${model.modelName} something.` : 'Load a model on the Models tab to chat with it.'}
                </div>}
                {turns.map((t, i) => <Turn key={i} turn={t} streaming={busy && i === turns.length - 1}/>)}
            </div>
            <FlexColumn gap={6} className="composer">
                <textarea rows={3} value={draft} placeholder="Message (Enter sends, Shift+Enter starts a new line)"
                    onChange={e => setDraft(e.target.value)}
                    onKeyDown={e => {
                        if (e.key === 'Enter' && !e.shiftKey) {
                            e.preventDefault();
                            send();
                        }
                    }}/>
                <FlexRow align="flex-end" wrap>
                    <Select label="Thinking" value={chat$.settings.effort} choices={EFFORTS} emptyLabel="Default"
                        style={{ width: 120 }}/>
                    <NumberField label="Temperature" value={chat$.settings.temperature} min={0} max={2}
                        placeholder="default" style={{ width: 110 }}/>
                    <NumberField label="Max tokens" value={chat$.settings.maxTokens} min={1} placeholder="no limit"
                        style={{ width: 120 }}/>
                    <div style={{ flex: 1 }}/>
                    <Button disabled={busy || !turns.length} onClick={() => chat$.turns.set([])}>New chat</Button>
                    {busy ? <Button variant="danger" onClick={stopAnswer}>Stop</Button>
                        : <Button variant="primary" disabled={!draft.trim() || !model} onClick={send}>Send</Button>}
                </FlexRow>
                <Expander title="System prompt">
                    <TextArea value={chat$.settings.systemPrompt} rows={3}
                        placeholder="Instructions the model reads before the conversation"/>
                </Expander>
            </FlexColumn>
        </div>);
});

/** One message: the reader's, or the model's with its reasoning (collapsed once the answer starts). */
function Turn(p: { turn: ChatTurn; streaming: boolean }) {
    const t = p.turn;
    if (t.role === 'user')
        return <div className="bubble bubble-user">{t.content}</div>;
    const thinkingNow = p.streaming && !t.content;
    return (
        <div className="bubble bubble-assistant">
            {t.reasoning &&
                <details open={thinkingNow}>
                    <summary className="muted small">{thinkingNow ? 'Thinking…' : 'Thoughts'}</summary>
                    <div className="thinking">{t.reasoning}</div>
                </details>}
            <Markdown text={t.content}/>
            {t.toolCalls?.map((c, i) => <pre key={i}>🔧 {c}</pre>)}
            {p.streaming && !t.content && !t.reasoning && <span className="muted">…</span>}
            {t.error && <div className="error-box">{t.error}</div>}
            {t.stats && <div className="muted small">{t.stats}</div>}
        </div>);
}

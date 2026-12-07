import { observer } from '@legendapp/state/react';
import { useEffect, useRef, useState } from 'react';

import { formatInt, formatSeconds } from '../../../base/format.ts';
import { Button, NumberField, Select, TextArea } from '../../common/fields.tsx';
import { Expander, FlexColumn, FlexRow } from '../../common/layout.tsx';
import { Markdown } from '../../common/Markdown.tsx';
import { getPictureFiles, readPictureFile } from '../../common/pictures.ts';
import { server$ } from '../../data/server.ts';
import { chat$, sendMessage, stopAnswer, type ChatTurn, type ToolRun } from './chat-store.ts';
import { ToolServers } from './ToolServers.tsx';

/** Reasoning effort choices; empty means the model's default. */
const EFFORTS = [['none', 'Off'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High']] as const;

/** The Chat tab: a conversation with the loaded model, kept in the browser. */
export const ChatTab = observer(function ChatTab() {
    const turns = chat$.turns.get(), busy = chat$.busy.get();
    const model = server$.status.get()?.model;
    const servers = chat$.settings.mcpServers.get();
    const [draft, setDraft] = useState('');
    /** Pictures to send with the next message, as data: URLs. */
    const [pictures, setPictures] = useState<string[]>([]);
    const [pictureError, setPictureError] = useState<string>();
    const log = useRef<HTMLDivElement>(null);
    const fileBox = useRef<HTMLInputElement>(null);
    // Follow the answer as it streams in, unless the reader scrolled up
    useEffect(() => {
        const el = log.current;
        if (el && el.scrollHeight - el.scrollTop - el.clientHeight < 120)
            el.scrollTop = el.scrollHeight;
    });
    const canSend = (draft.trim() || pictures.length) && !busy && model;
    const send = () => {
        if (canSend) {
            void sendMessage(draft.trim(), pictures);
            setDraft('');
            setPictures([]);
        }
    };
    const attach = async (files: File[]) => {
        setPictureError(undefined);
        try {
            const added = await Promise.all(files.map(readPictureFile));
            setPictures(old => [...old, ...added]);
        } catch {
            setPictureError('The browser could not read that picture.');
        }
    };
    const picturesOff = model?.picturesOff;

    return (
        <div className="chat" onDragOver={e => e.preventDefault()} onDrop={e => {
            const files = getPictureFiles(e.dataTransfer.files);
            if (files.length) {
                e.preventDefault();
                void attach(files);
            }
        }}>
            <div className="chat-log" ref={log}>
                {!turns.length && <div className="muted" style={{ margin: 'auto' }}>
                    {model ? `Ask ${model.modelName} something.` : 'Load a model on the Models tab to chat with it.'}
                </div>}
                {turns.map((t, i) => <Turn key={i} turn={t} streaming={busy && i === turns.length - 1}/>)}
            </div>
            <FlexColumn gap={6} className="composer">
                {pictures.length > 0 && <div className="chat-pictures">
                    {pictures.map((url, i) =>
                        <span key={i} className="chat-picture">
                            <img src={url} alt={`Picture ${i + 1}`}/>
                            <button type="button" title="Remove this picture"
                                onClick={() => setPictures(old => old.filter((_, j) => j !== i))}>×</button>
                        </span>)}
                </div>}
                {pictureError && <div className="error-box">{pictureError}</div>}
                <textarea rows={3} value={draft}
                    placeholder="Message (Enter sends, Shift+Enter starts a new line; paste or drop pictures here)"
                    onChange={e => setDraft(e.target.value)}
                    onPaste={e => {
                        const files = getPictureFiles(e.clipboardData.files);
                        if (files.length) {
                            e.preventDefault();
                            void attach(files);
                        }
                    }}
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
                    <input ref={fileBox} type="file" accept="image/*" multiple hidden onChange={e => {
                        void attach(getPictureFiles(e.target.files));
                        e.target.value = '';
                    }}/>
                    <Button disabled={!model || !!picturesOff}
                        title={picturesOff ?? 'Send pictures with the message (you can also paste or drop them)'}
                        onClick={() => fileBox.current?.click()}>Add picture</Button>
                    <Button disabled={busy || !turns.length} onClick={() => chat$.turns.set([])}>New chat</Button>
                    {busy ? <Button variant="danger" onClick={stopAnswer}>Stop</Button>
                        : <Button variant="primary" disabled={!canSend} onClick={send}>Send</Button>}
                </FlexRow>
                <Expander title="System prompt">
                    <TextArea value={chat$.settings.systemPrompt} rows={3}
                        placeholder="Instructions the model reads before the conversation"/>
                </Expander>
                <Expander title={`Tools${servers?.length ? `: ${servers.join(', ')}` : ''}`}>
                    <ToolServers/>
                </Expander>
            </FlexColumn>
        </div>);
});

/** One message: the reader's, or the model's with its reasoning (collapsed once the answer starts). */
function Turn(p: { turn: ChatTurn; streaming: boolean }) {
    const t = p.turn;
    if (t.role === 'user')
        return (
            <div className="bubble bubble-user">
                {!!t.pictures?.length && <div className="chat-pictures">
                    {t.pictures.map((url, i) => <img key={i} src={url} alt={`Picture ${i + 1}`}/>)}
                </div>}
                {t.content}
            </div>);
    const thinkingNow = p.streaming && !t.content;
    return (
        <div className="bubble bubble-assistant">
            {t.reasoning &&
                <details open={thinkingNow}>
                    <summary className="muted small">{thinkingNow ? 'Thinking…' : 'Thoughts'}</summary>
                    <div className="thinking">{t.reasoning}</div>
                </details>}
            <Markdown text={t.content}/>
            {t.tools?.map(r => <ToolRunView key={r.id} run={r} streaming={p.streaming}/>)}
            {t.notice && <div className="muted small">{t.notice}</div>}
            {p.streaming && !t.content && !t.reasoning && !t.tools && <span className="muted">…</span>}
            {t.error && <div className="error-box">{t.error}</div>}
            {t.stats && <div className="muted small">{t.stats}</div>}
        </div>);
}

/** A tool call of the model, collapsed to a line that names the tool and says what came of the call. */
function ToolRunView(p: { run: ToolRun; streaming: boolean }) {
    const r = p.run.result;
    const outcome = !r ? (p.streaming ? 'running…' : 'not run')
        : `${r.ok ? '' : 'failed · '}${formatInt(r.chars)} characters${r.truncated ? ' (cut for the model)' : ''} · `
            + formatSeconds(r.ms / 1000);
    return (
        <details className="tool-run">
            <summary className="muted small">🔧 {p.run.name} · {outcome}</summary>
            <pre>{JSON.stringify(p.run.arguments, null, 1)}</pre>
            {r && <pre className={r.ok ? undefined : 'error-box'}>{r.text}</pre>}
            {!!r?.pictures?.length && <div className="chat-pictures">
                {r.pictures.map((url, i) => <img key={i} src={url} alt={`Picture ${i + 1} from the tool`}/>)}
            </div>}
        </details>);
}

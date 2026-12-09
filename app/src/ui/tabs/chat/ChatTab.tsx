import { observer } from '@legendapp/state/react';
import { useEffect, useRef, useState } from 'react';

import { formatInt, formatSeconds } from '../../../base/format.ts';
import { Button, NumberField, Select, TextArea } from '../../common/fields.tsx';
import { Expander, FlexColumn, FlexRow } from '../../common/layout.tsx';
import { Markdown } from '../../common/Markdown.tsx';
import { getPictureFiles, readPictureFile } from '../../common/pictures.ts';
import { server$ } from '../../data/server.ts';
import { t } from '../../i18n.ts';
import { ErrorBox } from '../../parts/ErrorBox.tsx';
import { chat$, sendMessage, stopAnswer, type ChatTurn, type ToolRun } from './chat-store.ts';
import { ToolServers } from './ToolServers.tsx';

/** Reasoning effort choices; empty means the model's default. */
const EFFORTS = [['none', t('Off')], ['low', t('Low')], ['medium', t('Medium')], ['high', t('High')]] as const;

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
            setPictureError(t('The browser could not read that picture.'));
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
                    {model ? t('Ask {model} something.', { model: model.modelName })
                        : t('Load a model on the Models tab to chat with it.')}
                </div>}
                {turns.map((t, i) => <Turn key={i} turn={t} streaming={busy && i === turns.length - 1}/>)}
            </div>
            <FlexColumn gap={6} className="composer">
                {pictures.length > 0 && <div className="chat-pictures">
                    {pictures.map((url, i) =>
                        <span key={i} className="chat-picture">
                            <img src={url} alt={t('Picture {n}', { n: i + 1 })}/>
                            <button type="button" title={t('Remove this picture')}
                                onClick={() => setPictures(old => old.filter((_, j) => j !== i))}>×</button>
                        </span>)}
                </div>}
                {pictureError && <div className="error-box">{pictureError}</div>}
                <textarea rows={3} value={draft}
                    placeholder={t('Message (Enter sends, Shift+Enter starts a new line; paste or drop pictures here)')}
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
                    <Select label={t('Thinking')} value={chat$.settings.effort} choices={EFFORTS}
                        emptyLabel={t('Default')} style={{ width: 120 }}/>
                    <NumberField label={t('Temperature')} value={chat$.settings.temperature} min={0} max={2}
                        placeholder={t('default')} style={{ width: 110 }}/>
                    <NumberField label={t('Max tokens')} value={chat$.settings.maxTokens} min={1}
                        placeholder={t('no limit')} style={{ width: 120 }}/>
                    <div style={{ flex: 1 }}/>
                    <input ref={fileBox} type="file" accept="image/*" multiple hidden onChange={e => {
                        void attach(getPictureFiles(e.target.files));
                        e.target.value = '';
                    }}/>
                    <Button disabled={!model || !!picturesOff}
                        title={picturesOff ?? t('Send pictures with the message (you can also paste or drop them)')}
                        onClick={() => fileBox.current?.click()}>{t('Add picture')}</Button>
                    <Button disabled={busy || !turns.length} onClick={() => chat$.turns.set([])}>
                        {t('New chat')}
                    </Button>
                    {busy ? <Button variant="danger" onClick={stopAnswer}>{t('Stop')}</Button>
                        : <Button variant="primary" disabled={!canSend} onClick={send}>{t('Send')}</Button>}
                </FlexRow>
                <Expander title={t('System prompt')}>
                    <TextArea value={chat$.settings.systemPrompt} rows={3}
                        placeholder={t('Instructions the model reads before the conversation')}/>
                </Expander>
                <Expander title={t('Tools') + (servers?.length ? `: ${servers.join(', ')}` : '')}>
                    <ToolServers/>
                </Expander>
            </FlexColumn>
        </div>);
});

/** One message: the reader's, or the model's with its reasoning (collapsed once the answer starts). */
function Turn(p: { turn: ChatTurn; streaming: boolean }) {
    const turn = p.turn;
    if (turn.role === 'user')
        return (
            <div className="bubble bubble-user">
                {!!turn.pictures?.length && <div className="chat-pictures">
                    {turn.pictures.map((url, i) => <img key={i} src={url} alt={t('Picture {n}', { n: i + 1 })}/>)}
                </div>}
                {turn.content}
            </div>);
    const thinkingNow = p.streaming && !turn.content;
    return (
        <div className="bubble bubble-assistant">
            {turn.reasoning &&
                <details open={thinkingNow}>
                    <summary className="muted small">{thinkingNow ? t('Thinking…') : t('Thoughts')}</summary>
                    <div className="thinking">{turn.reasoning}</div>
                </details>}
            <Markdown text={turn.content}/>
            {turn.tools?.map(r => <ToolRunView key={r.id} run={r} streaming={p.streaming}/>)}
            {turn.notice && <div className="muted small">{turn.notice}</div>}
            {p.streaming && !turn.content && !turn.reasoning && !turn.tools && <span className="muted">…</span>}
            <ErrorBox error={turn.error}/>
            {turn.stats && <div className="muted small">{turn.stats}</div>}
        </div>);
}

/** A tool call of the model, collapsed to a line that names the tool and says what came of the call. */
function ToolRunView(p: { run: ToolRun; streaming: boolean }) {
    const r = p.run.result;
    const outcome = !r ? (p.streaming ? t('running…') : t('not run'))
        : (r.ok ? '' : t('failed') + ' · ') + t('{n} characters', { n: formatInt(r.chars) })
            + (r.truncated ? ' ' + t('(cut for the model)') : '') + ' · ' + formatSeconds(r.ms / 1000);
    return (
        <details className="tool-run">
            <summary className="muted small">🔧 {p.run.name} · {outcome}</summary>
            <pre>{JSON.stringify(p.run.arguments, null, 1)}</pre>
            {r && <pre className={r.ok ? undefined : 'error-box'}>{r.text}</pre>}
            {!!r?.pictures?.length && <div className="chat-pictures">
                {r.pictures.map((url, i) =>
                    <img key={i} src={url} alt={t('Picture {n} from the tool', { n: i + 1 })}/>)}
            </div>}
        </details>);
}

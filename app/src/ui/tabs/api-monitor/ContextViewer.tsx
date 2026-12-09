import { observer } from '@legendapp/state/react';
import { useWatched, WatchableSet, type DataTableColumn } from 'datatable-tree';
import { useState } from 'react';

import { type HeldConversation } from '../../../base/engine-types.ts';
import { formatBytes, formatInt, formatTime } from '../../../base/format.ts';
import { Button, Checkbox } from '../../common/fields.tsx';
import { FlexColumn, FlexRow, Section } from '../../common/layout.tsx';
import { Table } from '../../common/Table.tsx';
import { callApi } from '../../data/server.ts';
import { t } from '../../i18n.ts';

/** Tokens drawn at once in the colored view; more would make the page slow. */
const TOKENS_PER_PAGE = 8000;

/** Lists the conversations the engine holds and shows the raw tokens of one: exactly the context the model
 *  continues from, as plain text or as colored tokens. Read on request only, since it pauses the engine
 *  briefly. */
export const ContextViewer = observer(function ContextViewer() {
    const [conversations, setConversations] = useState<HeldConversation[]>();
    const [context, setContext] = useState<{ id: string; tokens: number[]; text: string; pieces: string[] }>();
    const [asTokens, setAsTokens] = useState(false);
    const [page, setPage] = useState(0);
    const [error, setError] = useState('');
    const [selection] = useState(() => new WatchableSet<string>());
    useWatched(selection);

    return (
        <Section title={t('Context in VRAM')} info={t('The conversations the engine keeps (in the GPU, RAM or on '
            + 'the SSD) so that a client continuing one does not make it read the whole prompt again. Select one to '
            + 'see its raw context.', 'context.help')}
            actions={<Button onClick={() => run(async () =>
                setConversations(await callApi<HeldConversation[]>('GET', '/api/context')))}>{t('Refresh')}</Button>}>
            <FlexColumn gap={10}>
                {error && <div className="error-box">{error}</div>}
                {conversations && <Table<HeldConversation, string> list={conversations} columns={COLUMNS}
                    selection={selection}
                    selMode="single" getSelKey={c => c.id} getKey={c => c.id} maxHeight="25vh"
                    onClickItem={node => void run(async () => {
                        setContext(await callApi('GET', `/api/context/${encodeURIComponent(node.item.id)}`));
                        setPage(0);
                    })}
                    empty={<>{t('The engine holds no conversations.')}</>}/>}
                {context && <>
                    <FlexRow align="center" wrap>
                        <b>{context.id}</b>
                        <span className="muted">{t('{n} tokens', { n: formatInt(context.tokens.length) })}</span>
                        <Checkbox label={t('Show tokens')} value={{ get: () => asTokens, set: v => setAsTokens(!!v) }}/>
                        <div style={{ flex: 1 }}/>
                        {asTokens && context.tokens.length > TOKENS_PER_PAGE && <>
                            <Button disabled={page === 0} onClick={() => setPage(page - 1)}>◀</Button>
                            <span className="small">
                                {t('page {n} of {count}', { n: page + 1,
                                    count: Math.ceil(context.tokens.length / TOKENS_PER_PAGE) })}
                            </span>
                            <Button disabled={(page + 1) * TOKENS_PER_PAGE >= context.tokens.length}
                                onClick={() => setPage(page + 1)}>▶</Button>
                        </>}
                        <Button onClick={() => download(context.id, context.text)}>{t('Save .txt')}</Button>
                    </FlexRow>
                    <div className="token-view">
                        {asTokens
                            ? context.pieces.slice(page * TOKENS_PER_PAGE, (page + 1) * TOKENS_PER_PAGE)
                                .map((piece, i) => {
                                const id = context.tokens[page * TOKENS_PER_PAGE + i];
                                return <span key={i} className="token" title={t('token {id}', { id })}
                                    style={{ background: `hsl(${(id * 47) % 360} 70% 55% / 0.28)` }}>{piece}</span>;
                            })
                            : context.text}
                    </div>
                </>}
            </FlexColumn>
        </Section>);

    async function run(action: () => Promise<void>) {
        try {
            await action();
            setError('');
        } catch (e) {
            setError((e as Error).message);
        }
    }
});

/** Columns of the held-conversations table. */
const COLUMNS: DataTableColumn<HeldConversation>[] = [
    { name: 'id', heading: t('Conversation'), width: 140 },
    { name: 'place', heading: t('Where'), width: 70 },
    { name: 'state', heading: t('State'), width: 90 },
    {
        name: 'count', heading: t('Tokens'), width: 140,
        getValue: c => `${formatInt(c.count)} / ${formatInt(c.capacity)}`,
    },
    { name: 'bytes', heading: t('Size'), width: 90, renderCell: (_, p) => formatBytes(p.value as number) },
    {
        name: 'lastTokensAt', heading: t('Last used'), width: 100,
        renderCell: (_, p) => (p.value ? formatTime((p.value as number) * 1000) : '–'),
    },
];

function download(name: string, text: string) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type: 'text/plain' }));
    a.download = `${name}.txt`;
    a.click();
    URL.revokeObjectURL(a.href);
}

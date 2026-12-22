import { type DownloadState } from '../../../base/downloads.ts';
import { formatBytes, formatBytesPrecisely } from '../../../base/format.ts';
import { askToConfirm } from '../../common/Dialog.tsx';
import { Button } from '../../common/fields.tsx';
import { Icon } from '../../common/Icon.tsx';
import { FlexColumn, FlexRow } from '../../common/layout.tsx';
import { ProgressBar } from '../../common/ProgressBar.tsx';
import { t } from '../../i18n.ts';
import { ErrorBox } from '../../parts/ErrorBox.tsx';

/** Calls one of the server's downloads routes and shows the downloads it answers with. */
export type CallDownloadsApi = (method: string, url: string, body?: unknown) => Promise<void>;

/** Statuses of a download that has not stopped: it can be paused, and its progress changes by itself. */
export const RUNNING_STATUSES: readonly string[] = ['queued', 'downloading', 'waiting'];

/** What each status of a download is called on the page. */
const STATUS_WORDS: Record<DownloadState['status'], string> = {
    queued: t('Waiting for its turn'), downloading: t('Downloading'), paused: t('Paused'),
    waiting: t('Waiting to try again'), done: t('Done'), failed: t('Failed'),
};

/** The server's downloads, each with its progress, its folder and buttons that pause, resume or remove it, and a
 *  button that sets a finished model up (`onSetUp`). */
export function DownloadList(p: {
    downloads: DownloadState[];
    act: CallDownloadsApi;
    onSetUp(modelFile: string): void;
}) {
    return (
        <FlexColumn gap={14}>
            {p.downloads.map(d =>
                <DownloadRow key={d.id} download={d} act={p.act} onSetUp={p.onSetUp}/>)}
        </FlexColumn>);
}

/** Shows one download: its progress, status and buttons. */
function DownloadRow(p: {
    download: DownloadState; act: CallDownloadsApi; onSetUp(modelFile: string): void;
}) {
    const d = p.download, url = `/api/downloads/${encodeURIComponent(d.id)}`;
    const fraction = d.totalBytes ? d.doneBytes / d.totalBytes : 0;
    const modelFile = d.status === 'done' ? d.modelFile : undefined;
    return (
        <FlexColumn gap={4}>
            <FlexRow align="center" wrap>
                <b>{d.title}</b>
                <span className={d.status === 'failed' ? 'issue-error' : 'muted'}>{STATUS_WORDS[d.status]}</span>
                <span className="small muted" style={{ flex: 1 }}>
                    {Math.floor(fraction * 100)}% · {t('{done} of {total}', { done: formatBytes(d.doneBytes),
                        total: formatBytes(d.totalBytes) })}
                    {d.status === 'downloading' && d.speed != null && ` · ${formatBytesPrecisely(d.speed)}/s`}
                </span>
                {RUNNING_STATUSES.includes(d.status) &&
                    <Button onClick={() => p.act('POST', `${url}/pause`)}>{t('Pause')}</Button>}
                {(d.status === 'paused' || d.status === 'failed') &&
                    <Button onClick={() => p.act('POST', `${url}/resume`)}>{t('Resume')}</Button>}
                {modelFile &&
                    <Button variant="primary" onClick={() => p.onSetUp(modelFile)}>{t('Set up')}</Button>}
                <Button variant="danger" onClick={remove}>{t('Remove')}</Button>
            </FlexRow>
            {d.status !== 'done' && <ProgressBar fraction={fraction} label={d.title}/>}
            <FlexRow align="center" gap={6} wrap className="muted small">
                {d.status === 'done' ? t('Saved in') : t('Going to')} <code>{d.folder}</code>
                <Button className="icon-button" title={t('Copy the folder\'s path')}
                    onClick={() => navigator.clipboard?.writeText(d.folder)}><Icon name="copy" size={14}/></Button>
                <Button onClick={() => p.act('POST', `${url}/open-folder`)}>{t('Open folder')}</Button>
            </FlexRow>
            {d.status === 'failed' ? <ErrorBox error={d.message} inline/>
                : d.message && <span className="muted small">{d.message}</span>}
        </FlexColumn>);

    async function remove() {
        if (await askToConfirm({ title: t('Remove download'), confirmLabel: t('Remove'), danger: true,
            message: t('Remove {name} from the list? The files it has finished are kept; the parts of unfinished files '
                + 'are deleted.', { name: d.title }, 'downloads.remove-question') }))
            await p.act('DELETE', url);
    }
}

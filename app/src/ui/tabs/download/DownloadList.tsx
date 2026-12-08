import { type DownloadState } from '../../../base/downloads.ts';
import { formatBytes, formatBytesPrecisely } from '../../../base/format.ts';
import { askToConfirm } from '../../common/Dialog.tsx';
import { Button } from '../../common/fields.tsx';
import { FlexColumn, FlexRow } from '../../common/layout.tsx';
import { ProgressBar } from '../../common/ProgressBar.tsx';

/** Calls one of the server's downloads routes and shows the downloads it answers with. */
export type CallDownloadsApi = (method: string, url: string, body?: unknown) => Promise<void>;

/** Statuses of a download that has not stopped: it can be paused, and its progress changes by itself. */
export const RUNNING_STATUSES: readonly string[] = ['queued', 'downloading', 'waiting'];

/** What each status of a download is called on the page. */
const STATUS_WORDS: Record<DownloadState['status'], string> = {
    queued: 'Waiting for its turn', downloading: 'Downloading', paused: 'Paused',
    waiting: 'Waiting to try again', done: 'Done', failed: 'Failed',
};

/** The server's downloads, each with its progress, its folder and buttons that pause, resume or remove it, and a
 *  button that makes a model configuration of a finished model (`onMakeModelConfig`). */
export function DownloadList(p: {
    downloads: DownloadState[];
    act: CallDownloadsApi;
    onMakeModelConfig(modelFile: string): void;
}) {
    return (
        <FlexColumn gap={14}>
            {p.downloads.map(d =>
                <DownloadRow key={d.id} download={d} act={p.act} onMakeModelConfig={p.onMakeModelConfig}/>)}
        </FlexColumn>);
}

/** Shows one download: its progress, status and buttons. */
function DownloadRow(p: {
    download: DownloadState; act: CallDownloadsApi; onMakeModelConfig(modelFile: string): void;
}) {
    const d = p.download, url = `/api/downloads/${encodeURIComponent(d.id)}`;
    const fraction = d.totalBytes ? d.doneBytes / d.totalBytes : 0;
    const modelFile = d.status === 'done' ? d.modelFile : undefined;
    return (
        <FlexColumn gap={2}>
            <FlexRow align="center" wrap>
                <b>{d.title}</b>
                <span className={d.status === 'failed' ? 'issue-error' : 'muted'}>{STATUS_WORDS[d.status]}</span>
                <ProgressBar fraction={fraction}>
                    {Math.floor(fraction * 100)}% · {formatBytes(d.doneBytes)} of {formatBytes(d.totalBytes)}
                    {d.status === 'downloading' && d.speed != null && ` · ${formatBytesPrecisely(d.speed)}/s`}
                </ProgressBar>
                {RUNNING_STATUSES.includes(d.status) &&
                    <Button onClick={() => p.act('POST', `${url}/pause`)}>Pause</Button>}
                {(d.status === 'paused' || d.status === 'failed') &&
                    <Button onClick={() => p.act('POST', `${url}/resume`)}>Resume</Button>}
                {modelFile &&
                    <Button variant="primary" onClick={() => p.onMakeModelConfig(modelFile)}>
                        Make a model configuration</Button>}
                <Button variant="danger" onClick={remove}>Remove</Button>
            </FlexRow>
            <FlexRow align="center" gap={6} wrap className="muted small">
                {d.status === 'done' ? 'Saved in' : 'Going to'} <code>{d.folder}</code>
                <Button className="icon-button" title="Copy the folder's path"
                    onClick={() => navigator.clipboard?.writeText(d.folder)}>⧉</Button>
                <Button onClick={() => p.act('POST', `${url}/open-folder`)}>Open folder</Button>
            </FlexRow>
            {d.message && <span className={d.status === 'failed' ? 'error-box' : 'muted small'}>{d.message}</span>}
        </FlexColumn>);

    async function remove() {
        if (await askToConfirm({ title: 'Remove download', confirmLabel: 'Remove', danger: true,
            message: <>Remove <b>{d.title}</b> from the list? The files it has finished are kept; the parts of
                unfinished files are deleted.</> }))
            await p.act('DELETE', url);
    }
}

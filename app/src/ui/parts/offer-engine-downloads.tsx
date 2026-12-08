import { type EngineSetupCheck } from '../../base/engines.ts';
import { formatBytes } from '../../base/format.ts';
import { askToConfirm } from '../common/Dialog.tsx';
import { callApi } from '../data/server.ts';

/** Asks the reader, when the page opens, to download the engines for the computer's graphics card if it cannot run
 *  any yet (the engine package or the GPU libraries it needs are missing), unless they declined before; the Models
 *  tab still offers them then. On yes, queues the downloads and calls `showDownloads`. Does nothing on a page of
 *  another computer, whose server refuses. */
export async function offerEngineDownloads(showDownloads: () => void) {
    const check = await callApi<EngineSetupCheck>('GET', '/api/engines/setup').catch(() => undefined);
    if (!check || check.ready || check.declined || !check.downloads.length)
        return;
    const ok = await askToConfirm({ title: 'Engines for your card', confirmLabel: 'Download', cancelLabel: 'Not now',
        message: <>
            <p>You need to download the engines for your card (GPU) before you can use any AI model. Download now?</p>
            <p className="muted">{check.downloads.map(d => `${d.title} (${d.isUpperBound ? 'up to ' : ''}`
                + `${formatBytes(d.size)}, from ${d.source})`).join(' and ')}</p>
        </> });
    if (!ok) {
        await callApi('POST', '/api/engines/setup/decline').catch(() => undefined);
        return;
    }
    try {
        await callApi('POST', '/api/engines/download');
        showDownloads();
    } catch (e) {
        alert(`The engines could not be downloaded: ${(e as Error).message}`);
    }
}

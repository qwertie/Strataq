import { observable } from '@legendapp/state';
import { observer } from '@legendapp/state/react';
import { useState } from 'react';

import { type EngineSetupCheck } from '../../base/engines.ts';
import { formatBytes } from '../../base/format.ts';
import { askToConfirm } from '../common/Dialog.tsx';
import { Button } from '../common/fields.tsx';
import { FlexColumn, Section } from '../common/layout.tsx';
import { callApi, server$ } from '../data/server.ts';

/** The server's last answer to the check of the engines (offerEngineDownloads); undefined until it answers, and on a
 *  page of another computer. */
const engineSetup$ = observable<EngineSetupCheck | undefined>();

/** Asks the reader, when the page opens, to download the engines for the computer's graphics card if it cannot run
 *  any yet (the engine package or the GPU libraries it needs are missing), unless they declined before; the Models
 *  tab still offers them then. On yes, queues the downloads and calls `showDownloads`. If none can be downloaded,
 *  EngineSetupNotice says why. Does nothing on a page of another computer, whose server refuses. */
export async function offerEngineDownloads(showDownloads: () => void) {
    const check = await callApi<EngineSetupCheck>('GET', '/api/engines/setup').catch(() => undefined);
    engineSetup$.set(check);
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

/** Says, for the Download tab, that the computer has no engine for its card and none can be downloaded, and why
 *  (EngineSetupCheck.problem); nothing otherwise. "Look again" checks again, and offers the downloads if there are
 *  some now. */
export const EngineSetupNotice = observer(function EngineSetupNotice() {
    const check = engineSetup$.get();
    const [busy, setBusy] = useState(false);
    if (server$.status.model.get() || !check || check.ready || !check.problem)
        return null;
    return (
        <Section title="Engines for your card"
            actions={<Button disabled={busy} onClick={lookAgain}>Look again</Button>}>
            <FlexColumn gap={6}>
                <b>An engine is required to run AI models, but no engines were found to download online.</b>
                <span>{check.problem}</span>
                {check.canBuild && <span>This Strataq runs from its source code, so you can build the engines
                    instead: run <code>Build-engine.cmd</code> (Windows) or <code>Build-engine.sh</code> (Linux) in
                    its folder, or click <b>Build it</b> beside the engine in a model configuration on the Models
                    tab.</span>}
            </FlexColumn>
        </Section>);

    async function lookAgain() {
        setBusy(true);
        try {
            await offerEngineDownloads(() => {});
        } finally {
            setBusy(false);
        }
    }
});

/** Refreshes the Download tab's notice when opened or downloads finish, without asking to download again. */
export async function refreshEngineSetup() {
    const check = await callApi<EngineSetupCheck>('GET', '/api/engines/setup').catch(() => undefined);
    if (check)
        engineSetup$.set(check);
}

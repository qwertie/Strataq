import { observable } from '@legendapp/state';
import { observer } from '@legendapp/state/react';
import { useState } from 'react';

import { describeEngineDownload, type EngineSetupCheck } from '../../base/engines.ts';
import { askToConfirm } from '../common/Dialog.tsx';
import { Button } from '../common/fields.tsx';
import { FlexColumn, Section } from '../common/layout.tsx';
import { callApi, server$ } from '../data/server.ts';
import { t } from '../i18n.ts';

/** The server's last answer to the check of the engines (offerEngineDownloads); undefined until it answers, and on a
 *  page of another computer. */
const engineSetup$ = observable<EngineSetupCheck | undefined>();

/** Asks the reader, when the page opens, to download the engines for the computer's graphics card if it cannot run
 *  any yet (the engine package or the GPU libraries it needs are missing), unless they declined since the server
 *  started; the Models page still offers them then. On yes, queues the downloads and calls `showDownloads`. If none
 *  can be downloaded, EngineSetupNotice says why. Does nothing on a page of another computer, whose server refuses. */
export async function offerEngineDownloads(showDownloads: () => void) {
    const check = await callApi<EngineSetupCheck>('GET', '/api/engines/setup').catch(() => undefined);
    engineSetup$.set(check);
    if (!check || check.ready || check.declined || !check.downloads.length)
        return;
    const ok = await askToConfirm({ title: t('Engines for your card'), confirmLabel: t('Download'),
        cancelLabel: t('Not now'),
        message: <>
            <p>{t('You need to download the engines for your card (GPU) before you can use any AI model. Download '
                + 'now?', 'engine-setup.offer')}</p>
            <p className="muted">{check.downloads.map(describeEngineDownload).join(t(' and '))}</p>
        </> });
    if (!ok) {
        await callApi('POST', '/api/engines/setup/decline').catch(() => undefined);
        return;
    }
    try {
        await callApi('POST', '/api/engines/download');
        showDownloads();
    } catch (e) {
        alert(t('The engines could not be downloaded: {error}', { error: (e as Error).message }));
    }
}

/** Says, for the Get models page, that the computer has no engine for its card and none can be downloaded, and why
 *  (EngineSetupCheck.problem); nothing otherwise. "Look again" checks again, and offers the downloads if there are
 *  some now. */
export const EngineSetupNotice = observer(function EngineSetupNotice() {
    const check = engineSetup$.get();
    const [busy, setBusy] = useState(false);
    if (server$.status.model.get() || !check || check.ready || !check.problem)
        return null;
    return (
        <Section title={t('Engines for your card')}
            actions={<Button disabled={busy} onClick={lookAgain}>{t('Look again')}</Button>}>
            <FlexColumn gap={6}>
                {check.pathTooLong ? <>
                    <b>{t('The path of Strataq\'s data folder is too long for AMD\'s libraries.',
                        'engine-setup.path-too-long')}</b>
                    <span>{t('Their files would have paths of up to {length} characters in {folder}, and Windows '
                        + 'allows {limit}. Start Strataq with a shorter data folder (--app-data) to download them.',
                    { ...check.pathTooLong }, 'engine-setup.path-too-long-detail')}</span>
                </> : check.cause === 'unknown-chip' ? <>
                    <b>{t('Strataq could not find the chip of your AMD card, which decides which of AMD\'s libraries '
                        + 'to download.', 'engine-setup.unknown-chip')}</b>
                    <span>{check.problem}</span>
                </> : <>
                    <b>{t('An engine is required to run AI models, but no engines were found to download online.',
                        'engine-setup.none')}</b>
                    <span>{check.cause === 'no-fitting-release'
                        ? t('No release of Strataq has engines that fit this version of Strataq yet.',
                            'engine-setup.no-fitting-release')
                        : check.problem}</span>
                </>}
                {check.canBuild && <span>{t('This Strataq runs from its source code, so you can build the engines '
                    + 'instead: run Build-engine.cmd (Windows) or Build-engine.sh (Linux) in its folder, or click '
                    + 'Build it beside the engine in a model configuration on the Models page.', 'engine-setup.build')}
                </span>}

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

/** Refreshes the Get models page's notice when opened or downloads finish, without asking to download again. */
export async function refreshEngineSetup() {
    const check = await callApi<EngineSetupCheck>('GET', '/api/engines/setup').catch(() => undefined);
    if (check)
        engineSetup$.set(check);
}

import { useState } from 'react';

import { type DownloadRequest, type ModelAddon } from '../../../base/downloads.ts';
import { formatBytes } from '../../../base/format.ts';
import { Button } from '../../common/fields.tsx';
import { InfoTip } from '../../common/InfoTip.tsx';
import { FlexColumn, FlexRow } from '../../common/layout.tsx';
import { callApi } from '../../data/server.ts';
import { t } from '../../i18n.ts';

/** The model configuration editor's list of the add-ons (picture reader, drafter) that Strataq can download for the
 *  model in `modelFile`, with a button that downloads each one the computer lacks. */
export function ModelAddons(p: { addons: ModelAddon[]; modelFile: string }) {
    const [requested, setRequested] = useState<ModelAddon['kind'][]>([]);
    const [error, setError] = useState('');
    return (
        <FlexColumn gap={4}>
            <span className="field-label">{t('Add-ons')}</span>
            <FlexRow align="center" wrap gap={16}>
                {p.addons.map(a => <FlexRow key={a.kind} align="center" gap={6}>
                    {a.foundAt ? <span title={a.foundAt}>{t('✓ {name} found', { name: a.title })}</span>
                        : requested.includes(a.kind)
                            ? <span className="muted">
                                {t('{name}: downloading (listed on the Get models page)', { name: a.title })}</span>
                            : <>
                                <span className="muted">{t('{name} is not on this computer', { name: a.title })}</span>
                                <InfoTip>{a.about}</InfoTip>
                                <Button onClick={() => download(a)}>
                                    {t('Download ({size})', { size: formatBytes(a.size) })}</Button>
                            </>}
                </FlexRow>)}
            </FlexRow>
            {error && <span className="error-box">{error}</span>}
        </FlexColumn>);

    async function download(addon: ModelAddon) {
        try {
            const request: DownloadRequest = { family: addon.family, addons: [addon.kind], modelFile: p.modelFile };
            await callApi('POST', '/api/downloads', request);
            setRequested(current => [...current, addon.kind]);
            setError('');
        } catch (e) {
            setError((e as Error).message);
        }
    }
}

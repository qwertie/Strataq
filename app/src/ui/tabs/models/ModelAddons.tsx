import { useState } from 'react';

import { type DownloadRequest, type ModelAddon } from '../../../base/downloads.ts';
import { formatBytes } from '../../../base/format.ts';
import { Button } from '../../common/fields.tsx';
import { InfoTip } from '../../common/InfoTip.tsx';
import { FlexColumn, FlexRow } from '../../common/layout.tsx';
import { callApi } from '../../data/server.ts';

/** The model configuration editor's list of the add-ons (picture reader, drafter) that Strataq can download for the
 *  model in `modelFile`, with a button that downloads each one the computer lacks. */
export function ModelAddons(p: { addons: ModelAddon[]; modelFile: string }) {
    const [requested, setRequested] = useState<ModelAddon['kind'][]>([]);
    const [error, setError] = useState('');
    return (
        <FlexColumn gap={4}>
            <span className="field-label">Add-ons</span>
            <FlexRow align="center" wrap gap={16}>
                {p.addons.map(a => <FlexRow key={a.kind} align="center" gap={6}>
                    {a.present ? <span>✓ {a.title}</span>
                        : requested.includes(a.kind)
                            ? <span className="muted">{a.title}: downloading (listed on the Download tab)</span>
                            : <>
                                <span className="muted">{a.title} is not on this computer</span>
                                <InfoTip>{a.about}</InfoTip>
                                <Button onClick={() => download(a)}>Download ({formatBytes(a.size)})</Button>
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

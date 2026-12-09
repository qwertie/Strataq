import { type ReactNode } from 'react';

import { type SettingInfo } from '../../base/settings.ts';
import { InfoTip } from '../common/InfoTip.tsx';

/** Lays out settings in a form grid under `title`, if given, with the `risky` ones last under "Performance hacks".
 *  Used by the model configuration editor and the Settings tab's live settings; `field` draws one setting. Shows
 *  nothing when there are no settings. */
export function SettingGroups(p: { settings: readonly SettingInfo[]; field(s: SettingInfo): ReactNode;
    title?: ReactNode }) {
    const hacks = p.settings.filter(s => s.risky);
    if (!p.settings.length)
        return null;
    return <>
        {p.title && <h3>{p.title}</h3>}
        <div className="form-grid">{p.settings.filter(s => !s.risky).map(p.field)}</div>
        {hacks.length > 0 && <>
            <h3>Performance hacks <InfoTip>These can reduce output quality. They weren't called hacks in the
                original Strata, but they are.</InfoTip></h3>
            <div className="form-grid">{hacks.map(p.field)}</div>
        </>}
    </>;
}

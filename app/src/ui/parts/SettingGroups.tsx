import { type ReactNode } from 'react';

import { type SettingInfo } from '../../base/settings.ts';
import { InfoTip } from '../common/InfoTip.tsx';

/** Lays out settings in a form grid, with the `risky` ones last under "Performance hacks". Used by the model
 *  configuration editor and the Monitor tab's live settings; `field` draws one setting. */
export function SettingGroups(p: { settings: readonly SettingInfo[]; field(s: SettingInfo): ReactNode }) {
    const hacks = p.settings.filter(s => s.risky);
    return <>
        <div className="form-grid">{p.settings.filter(s => !s.risky).map(p.field)}</div>
        {hacks.length > 0 && <>
            <h3>Performance hacks <InfoTip>These can reduce output quality. They weren't called hacks in the
                original Strata, but they are.</InfoTip></h3>
            <div className="form-grid">{hacks.map(p.field)}</div>
        </>}
    </>;
}

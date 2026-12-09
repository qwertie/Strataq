import { type ReactNode } from 'react';

import { type SettingInfo } from '../../base/settings.ts';
import { InfoTip } from '../common/InfoTip.tsx';
import { t } from '../i18n.ts';

/** Lays out settings in a form grid, with the `risky` ones last under "Performance hacks". Used by the model
 *  configuration editor and the Monitor tab's live settings; `field` draws one setting; `narrow` fits more fields in
 *  a row. */
export function SettingGroups(p: { settings: readonly SettingInfo[]; field(s: SettingInfo): ReactNode;
    narrow?: boolean }) {
    const hacks = p.settings.filter(s => s.risky), grid = p.narrow ? 'form-grid form-grid-narrow' : 'form-grid';
    return <>
        <div className={grid}>{p.settings.filter(s => !s.risky).map(p.field)}</div>
        {hacks.length > 0 && <>
            <h3>{t('Performance hacks')} <InfoTip>{t('These can reduce output quality. They weren\'t called hacks '
                + 'in the original Strata, but they are.', 'settings.hacks-help')}</InfoTip></h3>
            <div className={grid}>{hacks.map(p.field)}</div>
        </>}
    </>;
}

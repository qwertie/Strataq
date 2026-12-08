import { observer, useObservable } from '@legendapp/state/react';
import { useState } from 'react';

import { type MemoryReport } from '../../../base/engine-types.ts';
import { getSettingName, SETTINGS } from '../../../base/settings.ts';
import { askToConfirm } from '../../common/Dialog.tsx';
import { Button } from '../../common/fields.tsx';
import { FlexColumn, FlexRow, Section } from '../../common/layout.tsx';
import { SettingField } from '../../parts/SettingField.tsx';
import { SettingGroups } from '../../parts/SettingGroups.tsx';

/** The engine's settings that can change while the model runs. Edits are staged until "Apply"; "Apply and save
 *  as default" also writes them into the model configuration, as engine flags, for the next start. */
export const LiveSettings = observer(function LiveSettings(p: {
    report: MemoryReport;
    onApply(set: Record<string, string>, save: boolean): Promise<unknown>;
}) {
    const staged$ = useObservable<Record<string, string | undefined>>({});
    const [error, setError] = useState('');
    const staged = staged$.get();
    const live = p.report.settings;
    const shown = SETTINGS.filter(s => s.live && live[getSettingName(s)] !== undefined
        && (s.flag !== '--conversation-tokens' || live.context_capacity !== undefined));
    const changes: Record<string, string> = Object.fromEntries(shown.map(getSettingName)
        .filter(name => staged[name] !== undefined && staged[name] !== String(live[name]))
        .map(name => [name, staged[name]!]));
    const unlisted = Object.entries(live).filter(([k]) => !shown.some(s => getSettingName(s) === k));

    return (
        <Section title="Live settings" info={<>These change the running engine. Values shown are the engine's
            current ones; changed fields are applied together.</>}>
            <FlexColumn gap={12}>
                <SettingGroups narrow settings={shown} field={s => <SettingField key={s.flag} setting={s} live={live}
                    value={{
                        get: () => staged[getSettingName(s)] ?? String(live[getSettingName(s)]),
                        set: v => staged$[getSettingName(s)].set(v === true ? 'on' : v),
                        name: getSettingName(s),
                    }}/>}/>
                {unlisted.length > 0 && <div className="muted small">Also reported: {unlisted.map(([k, v]) =>
                    `${k}=${v}`).join(', ')}</div>}
                <FlexRow align="center" wrap>
                    <Button variant="primary" disabled={!Object.keys(changes).length} onClick={() => apply(false)}>
                        Apply</Button>
                    <Button disabled={!Object.keys(changes).length} onClick={() => apply(true)}
                        title="Also write these settings into the model configuration, for the next time it loads">
                        Apply and save as default</Button>
                    <Button disabled={!Object.keys(staged).length} onClick={() => staged$.set({})}>Undo edits</Button>
                    {error && <span className="error-box">{error}</span>}
                </FlexRow>
            </FlexColumn>
        </Section>);

    async function apply(save: boolean) {
        const risky = shown.filter(s => s.risky && getSettingName(s) in changes);
        if (risky.length && !await askToConfirm({ title: 'Change a risky setting?', confirmLabel: 'Change it',
            message: <>{risky.map(s => s.label).join(' and ')} can make answers worse. Change it anyway?</> }))
            return;
        try {
            await p.onApply(changes, save);
            staged$.set({});
            setError('');
        } catch (e) {
            setError((e as Error).message);
        }
    }
});

import { observer, useObservable } from '@legendapp/state/react';
import { useState } from 'react';

import { type MemoryReport } from '../../../base/engine-types.ts';
import { SETTINGS, type LiveValues, type SettingInfo } from '../../../base/settings.ts';
import { askToConfirm } from '../../common/Dialog.tsx';
import { Button } from '../../common/fields.tsx';
import { FlexColumn, FlexRow, Section } from '../../common/layout.tsx';
import { SettingField } from '../../parts/SettingField.tsx';
import { SettingGroups } from '../../parts/SettingGroups.tsx';

/** The engine's settings that can change while the model runs. Edits are staged until "Apply"; "Apply and save
 *  as default" also writes them into the preset, as engine flags, for the next start. */
export const LiveSettings = observer(function LiveSettings(p: {
    report: MemoryReport;
    onApply(set: Record<string, string>, save: boolean): Promise<unknown>;
}) {
    const staged$ = useObservable<Record<string, string | undefined>>({});
    const [error, setError] = useState('');
    const staged = staged$.get();
    const live = getLiveValues(p.report);
    const shown = SETTINGS.filter(s => s.live && !s.live.startsWith('memory_mib.') && live[s.live] !== undefined
        && (s.live !== 'context' || live.context_capacity !== undefined));
    const changes: Record<string, string> = Object.fromEntries(shown
        .filter(s => staged[s.live!] !== undefined && staged[s.live!] !== formatLive(s, live[s.live!]))
        .map(s => [s.live!, staged[s.live!]!]));
    const unlisted = Object.entries(p.report.settings).filter(([k]) => !SETTINGS.some(s => s.live === k)
        && !k.startsWith('memory_mib.'));

    return (
        <Section title="Live settings" info={<>These change the running engine. Values shown are the engine's
            current ones; changed fields are applied together.</>}>
            <FlexColumn gap={12}>
                <SettingGroups settings={shown} field={s => <SettingField key={s.flag} setting={s} live={live}
                    value={{
                        get: () => staged[s.live!] ?? formatLive(s, live[s.live!]),
                        set: v => staged$[s.live!].set(v === true ? 'on' : v),
                        name: s.live,
                    }}/>}/>
                {unlisted.length > 0 && <div className="muted small">Also reported: {unlisted.map(([k, v]) =>
                    `${k}=${v}`).join(', ')}</div>}
                <FlexRow align="center" wrap>
                    <Button variant="primary" disabled={!Object.keys(changes).length} onClick={() => apply(false)}>
                        Apply</Button>
                    <Button disabled={!Object.keys(changes).length} onClick={() => apply(true)}
                        title="Also write these settings into the preset, for the next time it loads">
                        Apply and save as default</Button>
                    <Button disabled={!Object.keys(staged).length} onClick={() => staged$.set({})}>Undo edits</Button>
                    {error && <span className="error-box">{error}</span>}
                </FlexRow>
            </FlexColumn>
        </Section>);

    async function apply(save: boolean) {
        const risky = SETTINGS.filter(s => s.risky && s.live && s.live in changes);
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

/** Gets the live values the engine reported, with the text facts it reports separately (the draft rule). */
function getLiveValues(report: MemoryReport): LiveValues {
    return { ...report.settings, ...(report.details.draft_rule ? { draft_rule: report.details.draft_rule } : {}) };
}

/** Formats a reported value the way the engine takes it: switches as on/off, word settings as their word. */
function formatLive(s: SettingInfo, value: number | string | undefined): string | undefined {
    if (value === undefined)
        return undefined;
    if (s.kind === 'switch')
        return Number(value) ? 'on' : 'off';
    if (s.kind === 'words' && typeof value === 'number')
        return s.words?.[value]?.[0] ?? String(value);
    return String(value);
}

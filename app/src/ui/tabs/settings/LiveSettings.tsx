import { observer, useObservable } from '@legendapp/state/react';
import { useState } from 'react';

import { type LiveValues, type MemoryInfo, type MemoryReport } from '../../../base/engine-types.ts';
import { getSettingName, SETTINGS } from '../../../base/settings.ts';
import { askToConfirm } from '../../common/Dialog.tsx';
import { Button } from '../../common/fields.tsx';
import { FlexColumn, FlexRow, Section } from '../../common/layout.tsx';
import { t } from '../../i18n.ts';
import { SettingField } from '../../parts/SettingField.tsx';
import { SettingGroups } from '../../parts/SettingGroups.tsx';

/** The engine's settings that can change while the model runs. Edits are staged until "Apply"; "Apply and save
 *  as default" also writes them, and those applied earlier without it, into the model configuration, as engine
 *  flags, for the next start. `onApply` changes the settings of `set`; with `save`, it also saves them and the current
 *  values of `saveAlso`. */
export const LiveSettings = observer(function LiveSettings(p: {
    report: MemoryReport;
    onApply(set: Record<string, string>, save: boolean, saveAlso: string[]): Promise<unknown>;
}) {
    const staged$ = useObservable<Record<string, string | undefined>>({});
    const [error, setError] = useState('');
    // Settings applied since they were last saved as the model configuration's defaults. Like the Monitor tab's
    // unsaved pool sizes, this lasts only while the tab is mounted; switching tabs discards it.
    const [unsaved, setUnsaved] = useState<string[]>([]);
    const staged = staged$.get();
    const live = { ...p.report.settings, ...getMemorySizes(p.report) };
    const shown = SETTINGS.filter(s => s.live && live[getSettingName(s)] !== undefined
        && (s.flag !== '--max-context-live' || live.context_capacity !== undefined));
    const changes: Record<string, string> = Object.fromEntries(shown.map(getSettingName)
        .filter(name => staged[name] !== undefined && staged[name] !== String(live[name]))
        .map(name => [name, staged[name]!]));
    const unlisted = Object.entries(p.report.settings).filter(([k]) => !shown.some(s => getSettingName(s) === k));

    return (
        <Section title={t('Live settings')} info={t('These change the running engine. Values shown are the engine\'s '
            + 'current ones; changed fields are applied together.', 'live-settings.help')}>
            <FlexColumn gap={12}>
                <SettingGroups narrow settings={shown} field={s => <SettingField key={s.flag} setting={s} live={live}
                    value={{
                        get: () => staged[getSettingName(s)] ?? String(live[getSettingName(s)]),
                        set: v => staged$[getSettingName(s)].set(v === true ? 'on' : v),
                        name: getSettingName(s),
                    }}/>}/>
                {unlisted.length > 0 && <div className="muted small">{t('Also reported:')} {unlisted.map(([k, v]) =>
                    `${k}=${v}`).join(', ')}</div>}
                <FlexRow align="center" wrap>
                    <Button variant="primary" disabled={!Object.keys(changes).length} onClick={() => apply(false)}>
                        {t('Apply')}</Button>
                    <Button disabled={!Object.keys(changes).length && !unsaved.length} onClick={() => apply(true)}
                        title={t('Also write these settings into the model configuration, for the next time it loads')}>
                        {t('Apply and save as default')}</Button>
                    <Button disabled={!Object.keys(staged).length} onClick={() => staged$.set({})}>
                        {t('Undo edits')}</Button>
                    {error && <span className="error-box">{error}</span>}
                </FlexRow>
            </FlexColumn>
        </Section>);

    async function apply(save: boolean) {
        const risky = shown.filter(s => s.risky && getSettingName(s) in changes);
        if (risky.length && !await askToConfirm({ title: t('Change a risky setting?'), confirmLabel: t('Change it'),
            message: t('{settings} can make answers worse. Change it anyway?',
                { settings: risky.map(s => s.label).join(', ') }) }))
            return;
        try {
            await p.onApply(changes, save, save ? unsaved : []);
            setUnsaved(names => save ? [] : [...new Set([...names, ...Object.keys(changes)])]);
            staged$.set({});
            setError('');
        } catch (e) {
            setError((e as Error).message);
        }
    }
});

/** Gets the figures in MiB that bound the pools' sizes: the memories' sizes, `gpu_size_mib` (each GPU's in the
 *  report's order, separated by commas; an APU's with the RAM it may borrow) and `ram_size_mib`, and the smallest
 *  pools the engine takes now, `gpu_smallest_mib` and `ram_smallest_mib`. */
function getMemorySizes(report: MemoryReport): LiveValues {
    const gpus = report.memories.filter(m => m.id.startsWith('gpu'));
    const ram = report.memories.find(m => m.id === 'ram');
    return { ram_size_mib: getSize(ram), gpu_size_mib: joinAll(gpus.map(getSize)),
        ram_smallest_mib: getSmallest(ram), gpu_smallest_mib: joinAll(gpus.map(getSmallest)) };

    function getSize(m: MemoryInfo | undefined) {
        return m?.total == null ? undefined : Math.floor((m.total + (m.shared ?? 0)) / 2 ** 20);
    }
    function getSmallest(m: MemoryInfo | undefined) {
        return m?.smallest == null ? undefined : Math.ceil(m.smallest / 2 ** 20);
    }
    /** Gets every GPU's figure, separated by commas, or undefined if one is unknown. */
    function joinAll(figures: (number | undefined)[]) {
        return figures.length && figures.every(n => n != null) ? figures.join(',') : undefined;
    }
}

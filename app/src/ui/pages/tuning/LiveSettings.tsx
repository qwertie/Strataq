import { observer, useObservable } from '@legendapp/state/react';
import { useState } from 'react';

import { type LiveValues, type MemoryInfo, type MemoryReport } from '../../../base/engine-types.ts';
import { getSettingName, SETTINGS } from '../../../base/settings.ts';
import { askToConfirm } from '../../common/Dialog.tsx';
import { Button } from '../../common/fields.tsx';
import { FlexColumn, FlexRow, Section } from '../../common/layout.tsx';
import { t } from '../../i18n.ts';
import { ErrorBox } from '../../parts/ErrorBox.tsx';
import { SettingField } from '../../parts/SettingField.tsx';
import { SettingGroups } from '../../parts/SettingGroups.tsx';

/** The engine's settings that can change while the model runs. Edits are staged until the reader applies them, in a
 *  bar that appears with the first one; saving also writes them, and those applied earlier without it (`unsaved`,
 *  the memory bars' too), into the model configuration, as engine flags, for the next start (`onApply` with `save`). */
export const LiveSettings = observer(function LiveSettings(p: {
    report: MemoryReport;
    unsaved: readonly string[];
    onApply(set: Record<string, string>, save: boolean): Promise<unknown>;
}) {
    const staged$ = useObservable<Record<string, string | undefined>>({});
    const [error, setError] = useState('');
    const [isApplying, setApplying] = useState(false);
    const staged = staged$.get();
    const live = { ...p.report.settings, ...getMemorySizes(p.report) };
    const shown = SETTINGS.filter(s => s.live && live[getSettingName(s)] !== undefined
        && (s.flag !== '--max-context-live' || live.context_capacity !== undefined));
    const changes: Record<string, string> = Object.fromEntries(shown.map(getSettingName)
        .filter(name => staged[name] !== undefined && staged[name] !== String(live[name]))
        .map(name => [name, staged[name]!]));
    const changed = Object.keys(changes).length;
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
                {(changed > 0 || p.unsaved.length > 0 || error) && <FlexRow align="center" wrap className="apply-bar">
                    <b>{isApplying ? t('Waiting for the model\'s current step…')
                        : changed ? t('Changed settings: {n}', { n: changed })
                        : t('These changes last until the model is unloaded.')}</b>
                    <ErrorBox error={error} inline/>
                    <div style={{ flex: 1 }}/>
                    {changed > 0 && <>
                        <Button disabled={isApplying} onClick={() => staged$.set({})}>{t('Undo edits')}</Button>
                        <Button disabled={isApplying} onClick={() => apply(false)}>{t('Apply until unloaded')}</Button>
                    </>}
                    <Button variant="primary" disabled={isApplying} onClick={() => apply(true)}
                        title={t('Also write these settings into the model configuration, for the next time it loads')}>
                        {changed ? t('Apply and save') : t('Save them')}</Button>
                </FlexRow>}
            </FlexColumn>
        </Section>);

    async function apply(save: boolean) {
        const risky = shown.filter(s => s.risky && getSettingName(s) in changes);
        if (risky.length && !await askToConfirm({ title: t('Change a risky setting?'), confirmLabel: t('Change it'),
            message: t('{settings} can make answers worse. Change it anyway?',
                { settings: risky.map(s => s.label).join(', ') }) }))
            return;
        setApplying(true);
        try {
            await p.onApply(changes, save);
            staged$.set({});
            setError('');
        } catch (e) {
            setError((e as Error).message);
        } finally {
            setApplying(false);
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

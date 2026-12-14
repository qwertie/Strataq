import { useEffect, useState, type ReactNode } from 'react';

import { type EngineSetting } from '../../../base/engine-types.ts';
import { getFamily, type ModelConfig } from '../../../base/model-configs.ts';
import { getEngineSettingInfo, isForFamily, SETTINGS, type SettingInfo } from '../../../base/settings.ts';
import { Dialog } from '../../common/Dialog.tsx';
import { Button, TextField } from '../../common/fields.tsx';
import { Expander, FlexColumn } from '../../common/layout.tsx';
import { callApi } from '../../data/server.ts';
import { t } from '../../i18n.ts';

/** The headings of the engine's settings, by their status, in the order shown. */
const GROUPS: [EngineSetting['status'], string][] = [
    ['default', t('Normal path: the engine or its per-card defaults set these')],
    ['opt-in', t('Opt-in: off unless set')],
    ['rollback', t('Rollback: take a newer default back')],
    ['experimental', t('Experimental: other code paths and tuning knobs, for measuring')],
    ['debug', t('Debugging: prints, traces, dumps and checks')],
];
/** Shows, over the model configuration editor, every setting the model configuration's engine reads
 *  (`--list-settings`) that the editor's catalog does not, with the engine's own descriptions: a filter over names
 *  and descriptions, and a collapsed group per status (expanded while filtering). `field` draws one setting as the
 *  editor does; `engine` is the engine's list (useEngineSettings). Used by ModelConfigEditor. */
export function AdvancedSettings(p: { config: ModelConfig; engine: EngineSettings; field(s: SettingInfo): ReactNode;
    onClose(): void }) {
    const { settings, error } = p.engine;
    const [filter, setFilter] = useState('');
    const family = getFamily(p.config);
    const catalogFlags = new Set(SETTINGS.filter(s => isForFamily(s, family)).map(s => s.flag));
    const words = filter.toLowerCase().split(/\s+/).filter(Boolean);
    const shown = (settings ?? []).filter(e => !catalogFlags.has(`--${e.name}`)
        && words.every(w => `${e.name} ${e.doc}`.toLowerCase().includes(w)));

    return (
        <Dialog title={t('Advanced settings')} width={900} onClose={p.onClose}
            buttons={<Button variant="primary" onClick={p.onClose}>{t('Done')}</Button>}>
            <FlexColumn gap={12}>
                <TextField label={t('Find')} value={{ get: () => filter, set: v => setFilter(v ?? '') }}
                    placeholder={t('words in a setting\'s name or description')}
                    info={t('Every other setting the engine reads. A setting left empty keeps the engine\'s '
                        + 'default.')}/>
                {error ? <div className="error-box">{error}</div>
                    : !settings ? <div className="muted">{t('Asking the engine for its settings…')}</div>
                    : !settings.length ? <div className="muted">
                        {t('This engine does not list its settings; build a newer one.')}</div>
                    : !shown.length ? <div className="muted">{t('No setting matches.')}</div>
                    : GROUPS.map(([status, heading]) => {
                        const group = shown.filter(e => e.status === status);
                        if (!group.length)
                            return null;
                        const title = `${heading} (${group.length})`;
                        const grid =
                            <div className="form-grid">{group.map(e => p.field(getEngineSettingInfo(e)))}</div>;
                        return words.length ? <FlexColumn key={status} gap={8}><h3>{title}</h3>{grid}</FlexColumn>
                            : <Expander key={status} title={title}>{grid}</Expander>;
                    })}
            </FlexColumn>
        </Dialog>);
}

/** The settings the engine of a model configuration reads, with their defaults (`--list-settings`), or why they
 *  could not be read; `settings` is undefined while the engine is asked. */
export interface EngineSettings {
    settings?: EngineSetting[];
    error: string;
}

/** Asks the engine of model configuration `config` for its settings, again when the engine program or its
 *  environment changes. */
export function useEngineSettings(config: ModelConfig): EngineSettings {
    const [engine, setEngine] = useState<EngineSettings>({ error: '' });
    useEffect(() => {
        let current = true;
        setEngine({ error: '' });
        if (getFamily(config) === 'onnx')
            return;
        callApi<EngineSetting[]>('POST', '/api/engine-settings', { config })
            .then(settings => current && setEngine({ settings, error: '' }),
                e => current && setEngine({ error: (e as Error).message }));
        return () => { current = false; };
    }, [config.exe, config.arch, config.backend, config.cwd, config.lib_dirs, config.env]);
    return engine;
}

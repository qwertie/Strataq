import { c, e } from '@loyc/hydral/react';
import React, { useId } from 'react';

import type { HarnessModel, ModelCatalog } from '../core/ModelCatalog.js';
import { reactive } from '../reactivity.js';
import { t } from '../translation.js';
import { InfoTip } from '../widgets/InfoTip.js';
import { Toggle } from '../widgets/Toggle.js';
import { getEffortLabel } from './ModelPicker.js';
import { SettingRow, SettingSelect } from './SettingControls.js';

/** Props for `ModelSettings`. */
export interface ModelSettingsProps {
    catalog: ModelCatalog;
    harnessId: string;
}

/** Settings of the models of a harness: the one it starts with (`ModelCatalog.setDefaultModel`),
 *  which ones `ModelPicker` shows, and the default effort level of each
 *  (`ModelCatalog.setDefaultEffort`). */
export const ModelSettings = reactive(function ModelSettings(p: ModelSettingsProps) {
    const catalog = p.catalog;
    const models = catalog.models.filter(model => model.harnessId === p.harnessId);
    const defaultModel = catalog.getDefaultModel(p.harnessId) ?? '';
    const defaultChoices = models.filter(model => model.id === defaultModel
        || catalog.isModelShown(p.harnessId, model.id));
    return models.length === 0 ? null : (
        <>
            {models.length > 1 && (
                <SettingSelect label={t('Default model')} value={defaultModel}
                    info={t('The model that this harness starts with, e.g. when you choose it in the model picker.')}
                    options={defaultChoices.map(model => ({ value: model.id, label: model.name ?? model.id }))}
                    onChange={model => catalog.setDefaultModel(p.harnessId, model)} />
            )}
            <c.Div className="arc-settings-subtitle" role="heading" aria-level={3}>
                {t('Models to show')}
                <InfoTip>
                    {t('The model picker offers the models turned on here. A conversation starts with its '
                        + "model's default effort level, and so does switching models.")}
                </InfoTip>
            </c.Div>
            {models.map(model => <ModelSettingRow key={model.id} catalog={catalog} model={model} />)}
        </>
    );
});

const ModelSettingRow = reactive(function ModelSettingRow(p: { catalog: ModelCatalog; model: HarnessModel }) {
    const catalog = p.catalog;
    const id = useId();
    const { harnessId, id: model, defaultEffort } = p.model;
    const name = p.model.name ?? model;
    const shown = catalog.isModelShown(harnessId, model);
    const efforts = catalog.getEfforts(harnessId, model);
    const choices = defaultEffort ? efforts : [...efforts, undefined];
    return (
        <SettingRow label={name} controlId={id}>
            {shown && efforts.length > 0 && (
                <e.Select className="arc-select" label={t('Default effort of {model}', { model: name })}
                    labelPlacement="none" list={choices} getLabel={getEffortLabel}
                    value={{
                        get: () => catalog.getDefaultEffort(harnessId, model),
                        set: effort => catalog.setDefaultEffort(harnessId, model, effort),
                    }} />
            )}
            <Toggle id={id} ariaLabel={name} checked={shown}
                onChange={checked => catalog.setModelShown(harnessId, model, checked)} />
        </SettingRow>
    );
});

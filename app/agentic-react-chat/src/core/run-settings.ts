import type { RunSettings, ThreadMeta } from '../types.js';
import type { ModelCatalog } from './ModelCatalog.js';

/** Gets the settings that the next prompt of a conversation runs with: those the user chose in it
 *  (`meta`), or else the defaults, unless `overrides` has others. Another harness or model comes
 *  with its own defaults. */
export function getRunSettings(
    meta: Partial<Pick<ThreadMeta, 'harness' | 'model' | 'effort' | 'workingFolder'>> | undefined,
    models: ModelCatalog,
    overrides: Partial<RunSettings> = {},
): RunSettings & { harness: string } {
    const isAvailable = models.harnesses.some(item => item.id === meta?.harness);
    const chosen = isAvailable && meta ? meta : { harness: models.harnesses[0].id };
    const harness = overrides.harness ?? chosen.harness ?? models.harnesses[0].id;
    const isChosenHarness = harness === chosen.harness;
    const chosenModel = (isChosenHarness ? chosen.model : undefined) ?? models.getDefaultModel(harness);
    const model = overrides.model ?? chosenModel;
    const chosenEffort = isChosenHarness && model === chosenModel ? chosen.effort : undefined;
    return {
        harness,
        model,
        effort: overrides.effort ?? chosenEffort ?? models.getDefaultEffort(harness, model),
        workingFolder: overrides.workingFolder ?? meta?.workingFolder,
        temperature: overrides.temperature,
        maxTokens: overrides.maxTokens,
    };
}

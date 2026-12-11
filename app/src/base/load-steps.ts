import { t } from './translation.ts';

/** The steps of a model's load that people read, in English: the server's (ServerStatus.loadingStep) and the
 *  engine's `STATUS` lines (docs/contracts/requests.md#status), which the server passes on as the step while the
 *  engine starts and as ServerStatus.model.engineStatus after it. The Models tab and the Monitor show them in the
 *  page's language (translateLoadStep). The pack maker's other lines are technical and are shown as they are. */

/** While a model's pack is made: packs.ts reports it when it starts, and the Qwen pack maker adds how far it is
 *  (describePreparing). */
export const PREPARING_MODEL = 'Preparing the model for the engine (first load only)';
/** Once the pack is ready, until the engine is. */
export const STARTING_ENGINE = 'Starting the engine, which reads the model into memory.';

/** Gets the step of making a model's pack, with how far it has got when `done` and `total` (bytes) are given:
 *  "Preparing the model for the engine (first load only): 0.3 of 0.5 GB". */
export function describePreparing(done?: number, total?: number): string {
    return done === undefined || total === undefined ? `${PREPARING_MODEL}.`
        : `${PREPARING_MODEL}: ${(done / 1e9).toFixed(1)} of ${(total / 1e9).toFixed(1)} GB`;
}

/** Gets a load step (of the server's or the engine's) in the page's language; a step that is not one of the above
 *  or of the engine's `STATUS` texts is kept. */
export function translateLoadStep(step: string): string {
    if (step === STARTING_ENGINE)
        return t('Starting the engine, which reads the model into memory.');
    if (step === describePreparing())
        return t('Preparing the model for the engine (first load only).');
    // The engine's texts (engine/src/models/*/paged_model.cpp, paged_start.cpp, paged_engine.cpp)
    if (step === "Reading the model's weights")
        return t("Reading the model's weights");
    if (step === 'Setting up the memory pools')
        return t('Setting up the memory pools');
    const experts = step.match(/^Loading the experts in the background: (\d+)%$/);
    if (experts)
        return t('Loading the experts in the background: {percent}%', { percent: experts[1] });
    const progress = step.startsWith(PREPARING_MODEL) ? step.match(/: ([\d.]+) of ([\d.]+) GB$/) : null;
    return progress ? t('Preparing the model for the engine (first load only): {done} of {total} GB',
        { done: progress[1], total: progress[2] }) : step;
}

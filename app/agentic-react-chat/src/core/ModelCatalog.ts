import { makeReactiveState } from '../reactivity.js';
import type { SettingsStore } from '../store/settings-store.js';
import type { AgentHarness, EffortLevel, HarnessBilling, ModelInfo, ProviderCapabilities } from '../types.js';

/** A model offered by one of the harnesses. */
export interface HarnessModel extends ModelInfo {
    harnessId: string;
}

/** Effort levels offered for models that don't list theirs. */
const DEFAULT_EFFORTS: readonly EffortLevel[] = ['none', 'low', 'medium', 'high'];

/** The harnesses the user can choose from, the models they offer, how they're billed, and the
 *  user's per-model defaults (kept in `settings`). */
export class ModelCatalog {
    protected readonly state = makeReactiveState({
        harnesses: [] as readonly AgentHarness[],
        models: [] as readonly HarnessModel[],
        billing: {} as Readonly<Record<string, HarnessBilling>>,
    });
    /** The latest lookup for each harness; older replies must not replace its result. */
    private readonly billingLoads = new Map<string, symbol>();
    private loading: Promise<void> | undefined;

    /** `harnesses` must have distinct ids, and the first is the default. */
    constructor(harnesses: readonly AgentHarness[], protected readonly settings: SettingsStore) {
        this.state.harnesses = checkHarnesses(harnesses);
    }

    get harnesses(): readonly AgentHarness[] {
        return this.state.harnesses;
    }

    /** Replaces the harnesses and loads what they offer. */
    async setHarnesses(harnesses: readonly AgentHarness[]): Promise<void> {
        this.state.harnesses = checkHarnesses(harnesses);
        this.loading = undefined;
        await this.load();
    }

    /** Models the harnesses offer (empty until `load` lists them, or if they list none). */
    get models(): readonly HarnessModel[] {
        return this.state.models;
    }

    /** Lists the harnesses' models and starts looking up how they're billed (once). */
    load(): Promise<void> {
        this.loading ??= this.loadCore();
        return this.loading;
    }

    private async loadCore(): Promise<void> {
        const { harnesses } = this;
        void this.loadBilling(harnesses, false);
        const listed = await Promise.all(harnesses.map(async harness => {
            const models = await harness.listModels?.().catch(() => []) ?? [];
            return models.map(model => ({ ...model, harnessId: harness.id }));
        }));
        if (this.harnesses === harnesses) {
            this.state.models = listed.flat();
        }
    }

    /** Gets the harness `id`, throwing if there is none. */
    findHarness(id: string): AgentHarness {
        const harness = this.harnesses.find(item => item.id === id);
        if (!harness) {
            throw new Error(`No harness has the id '${id}'.`);
        }
        return harness;
    }

    /** How a harness is billed (`AgentHarness.getBilling`), once `load` or `refreshBilling` has
     *  learned it. */
    getBilling(harnessId: string): HarnessBilling | undefined {
        return this.state.billing[harnessId];
    }

    /** Asks the harnesses (or one) again how they're billed, e.g. after the user signs in. */
    async refreshBilling(harnessId?: string): Promise<void> {
        await this.loadBilling(harnessId === undefined ? this.harnesses : [this.findHarness(harnessId)], true);
    }

    /** The `ModelInfo` of the model `model` of the harness `harnessId`. */
    findModelInfo(harnessId: string, model: string | undefined): HarnessModel | undefined {
        return this.state.models.find(info => info.harnessId === harnessId && info.id === model);
    }

    /** Gets the capabilities of `harnessId`, overridden by those of its model `model`. */
    getCapabilities(harnessId: string, model: string | undefined): ProviderCapabilities {
        const harness = this.findHarness(harnessId);
        return { ...harness.getCapabilities?.(), ...this.findModelInfo(harnessId, model)?.capabilities };
    }

    /** The effort levels that a model accepts (the common ones if it doesn't say). */
    getEfforts(harnessId: string, model: string | undefined): readonly EffortLevel[] {
        return this.findModelInfo(harnessId, model)?.efforts ?? DEFAULT_EFFORTS;
    }

    /** The effort level that new conversations and model switches start with: the one chosen
     *  with `setDefaultEffort`, or else the model's own default (`undefined` if unknown). */
    getDefaultEffort(harnessId: string, model: string | undefined): EffortLevel | undefined {
        const chosen = this.settings.get(makeModelSettingKey('defaultEffort', harnessId, model), '');
        return this.getEfforts(harnessId, model).find(effort => effort === chosen)
            ?? this.findModelInfo(harnessId, model)?.defaultEffort;
    }

    /** Sets the effort level that new conversations and model switches start with (`undefined`:
     *  the model's own default). */
    setDefaultEffort(harnessId: string, model: string | undefined, effort: EffortLevel | undefined): void {
        this.settings.set(makeModelSettingKey('defaultEffort', harnessId, model), effort ?? '');
    }

    /** Gets the model that a harness starts with when the user switches to it: the one chosen with
     *  `setDefaultModel` if the harness lists it, or else the harness's own default. */
    getDefaultModel(harnessId: string): string | undefined {
        const listed = this.state.models.filter(model => model.harnessId === harnessId);
        const chosen = this.settings.get(makeModelSettingKey('defaultModel', harnessId, undefined), '');
        return (listed.find(model => model.id === chosen) ?? listed.find(model => model.isDefault) ?? listed[0])?.id;
    }

    /** Sets the model that a harness starts with (`undefined`: the harness's own default). */
    setDefaultModel(harnessId: string, model: string | undefined): void {
        this.settings.set(makeModelSettingKey('defaultModel', harnessId, undefined), model ?? '');
    }

    /** Whether the model picker offers a model; the user can hide models in Settings. */
    isModelShown(harnessId: string, model: string | undefined): boolean {
        return !this.settings.get(makeModelSettingKey('hideModel', harnessId, model), false);
    }

    /** Shows or hides a model in the model picker. */
    setModelShown(harnessId: string, model: string | undefined, shown: boolean): void {
        this.settings.set(makeModelSettingKey('hideModel', harnessId, model), !shown);
    }

    private async loadBilling(harnesses: readonly AgentHarness[], fresh: boolean): Promise<void> {
        await Promise.all(harnesses.map(async harness => {
            const load = Symbol();
            this.billingLoads.set(harness.id, load);
            const billing = await harness.getBilling?.(fresh).catch(() => undefined);
            if (billing && this.billingLoads.get(harness.id) === load) {
                this.state.billing = { ...this.state.billing, [harness.id]: billing };
            }
        }));
    }
}

function checkHarnesses(harnesses: readonly AgentHarness[]): readonly AgentHarness[] {
    if (harnesses.length === 0) {
        throw new Error('ModelCatalog requires at least one harness.');
    }
    if (new Set(harnesses.map(harness => harness.id)).size < harnesses.length) {
        throw new Error('Harnesses need distinct ids.');
    }
    return harnesses;
}

function makeModelSettingKey(name: string, harnessId: string, model: string | undefined): string {
    return `${name}:${harnessId}:${model ?? ''}`;
}

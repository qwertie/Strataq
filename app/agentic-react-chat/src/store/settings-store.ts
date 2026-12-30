import { makeReactiveState } from '../reactivity.js';

/** A value of a setting. */
export type SettingValue = string | number | boolean;
/** The type of a setting whose fallback has type `T`. */
export type WidenedSetting<T extends SettingValue> = T extends boolean ? boolean : T extends number ? number : string;

/** Where a `SettingsStore` keeps its values, e.g. `makeLocalSettingsStorage()`. */
export interface SettingsStorage {
    load(): Record<string, unknown> | Promise<Record<string, unknown>>;
    /** Saves all settings, of which `changedKey` changed. */
    save(values: Readonly<Record<string, SettingValue>>, changedKey: string): void | Promise<void>;
}

/** Reactive key/value settings, saved in a `SettingsStorage`. Values load synchronously if the
 *  storage loads synchronously (as `localStorage` does), and otherwise once `load()` finishes;
 *  until then `get` returns the fallbacks. */
export class SettingsStore {
    protected readonly state = makeReactiveState({
        values: {} as Readonly<Record<string, SettingValue>>,
    });
    /** Called with each setting that is set here. */
    onChange: ((key: string, value: SettingValue) => void) | undefined;
    private loading: Promise<void> | undefined;
    /** The latest asynchronous save, after which the next one starts, so that the last one wins. */
    private saving: Promise<void> | undefined;

    constructor(protected readonly storage: SettingsStorage = makeMemorySettingsStorage()) {
        const loaded = storage.load();
        if (loaded instanceof Promise) {
            this.loading = loaded.then(values => this.merge(values), () => undefined);
        } else {
            this.merge(loaded);
        }
    }

    /** Waits until the storage has loaded. */
    async load(): Promise<void> {
        await this.loading;
    }

    /** All settings that are set. */
    get values(): Readonly<Record<string, SettingValue>> {
        return this.state.values;
    }

    /** Takes over a setting that was changed and saved elsewhere. */
    receive(key: string, value: SettingValue): void {
        this.state.values = { ...this.state.values, [key]: value };
    }

    /** Gets the setting `key`, or `fallback` if it is unset or has a different type. */
    get<T extends SettingValue>(key: string, fallback: T): WidenedSetting<T> {
        const value = this.state.values[key];
        return (typeof value === typeof fallback ? value : fallback) as WidenedSetting<T>;
    }

    /** Sets the setting `key` and saves all settings. */
    set(key: string, value: SettingValue): void {
        const values = { ...this.state.values, [key]: value };
        this.state.values = values;
        this.onChange?.(key, value);
        const save = this.saving ? this.saving.then(() => this.save(values, key)) : this.save(values, key);
        if (save) {
            this.saving = save;
            void save.then(() => {
                if (this.saving === save) {
                    this.saving = undefined;
                }
            });
        }
    }

    /** Saves `values` at once, returning a promise only if the storage saves asynchronously.
     *  Failures are ignored: settings still apply until the page is reloaded. */
    private save(values: Readonly<Record<string, SettingValue>>, key: string): Promise<void> | undefined {
        try {
            const saved = this.storage.save(values, key);
            return saved instanceof Promise ? saved.catch(() => undefined) : undefined;
        } catch {
            return undefined;
        }
    }

    private merge(values: Record<string, unknown>): void {
        const valid: Record<string, SettingValue> = {};
        for (const [key, value] of Object.entries(values)) {
            if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
                valid[key] = value;
            }
        }
        // Settings changed while loading win
        this.state.values = { ...valid, ...this.state.values };
    }
}

/** Keeps settings under `key` in `localStorage`, or in `sessionStorage` for a browser tab's own
 *  settings (in memory only where there is no such storage). */
export function makeLocalSettingsStorage(key = 'arc.settings', scope: 'local' | 'session' = 'local'): SettingsStorage {
    const storage = scope === 'local'
        ? typeof localStorage === 'undefined' ? undefined : localStorage
        : typeof sessionStorage === 'undefined' ? undefined : sessionStorage;
    if (!storage) {
        return makeMemorySettingsStorage();
    }
    return {
        load: () => {
            try {
                const parsed: unknown = JSON.parse(storage.getItem(key) ?? '{}');
                return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? { ...parsed } : {};
            } catch {
                return {};
            }
        },
        save: values => storage.setItem(key, JSON.stringify(values)),
    };
}

/** Keeps settings in memory only, so they reset when the page reloads. */
export function makeMemorySettingsStorage(): SettingsStorage {
    let saved: Record<string, SettingValue> = {};
    return {
        load: () => ({ ...saved }),
        save: values => {
            saved = { ...values };
        },
    };
}

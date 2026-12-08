/**
 *  The battery of tests that the benchmark script (../benchmark.ts) measures: the standard one, or one the caller
 *  lists with --tests (parseTestList) or --tests-file, which checkTests checks against the engine's settings.
 */
import { formatTest, getInputsKey, type TestSettings } from '../../src/base/benchmarks.ts';
import { type EngineSetting, type MemoryReport } from '../../src/base/engine-types.ts';
import { findSetting } from '../../src/base/settings.ts';
import { ENGINE_SAMPLING_KEYS } from '../../src/server/model.ts';

/** How a setting of a test's `set` reaches the engine: in its requests, by CHANGE_SETTINGS before the test, or as
 *  an argument of an engine start for the test alone. */
export type SettingRoute = 'request' | 'live' | 'restart';

/** A test's `set` divided by how each setting reaches the engine. */
export type RoutedSettings = Record<SettingRoute, Record<string, string | number>>;

/** The standard battery: conversations at once and rows. `toggleTemperature` runs a test at the other temperature
 *  (getStandardTests). */
const STANDARD_TESTS: readonly (TestSettings & { toggleTemperature?: boolean })[] = [
    { concurrency: 1, rows: 1 }, { concurrency: 1, rows: 3 }, { concurrency: 1, rows: 8 },
    { concurrency: 2, rows: 2 }, { concurrency: 2, rows: 8 }, { concurrency: 2, rows: 8, toggleTemperature: true },
    { concurrency: 3, rows: 3 }, { concurrency: 3, rows: 8 },
    { concurrency: 4, rows: 4 }, { concurrency: 4, rows: 8 },
];
/** The engine's live settings that a test's conversations and rows set, which its `set` may not name. */
const COUNT_SETTINGS = ['concurrent', 'rows'];

/** Gets the standard battery's tests for an engine that started with the report `start` and whose requests'
 *  temperature is `temperature`: STANDARD_TESTS, the toggled temperature being 0.7 if `temperature` is 0 and else
 *  0, and the profile's own test if it is not among them: the engine's starting conversations, with its starting
 *  rows if the drafter is not off, else without draft rows. Tests without draft rows come first. */
export function getStandardTests(start: MemoryReport, temperature: number): TestSettings[] {
    const tests: TestSettings[] = STANDARD_TESTS.map(({ toggleTemperature, ...test }) =>
        toggleTemperature ? { ...test, set: { temperature: temperature ? 0 : 0.7 } } : test);
    const concurrency = start.settings.concurrent ?? 1;
    const own = { concurrency, rows: start.settings.drafter ? start.settings.rows ?? concurrency : concurrency };
    if (!tests.some(t => getInputsKey(t) === getInputsKey(own)))
        tests.push(own);
    return tests.sort((a, b) => Number(a.rows > a.concurrency) - Number(b.rows > b.concurrency));
}

/** Converts the short form of a battery, e.g. `1+0,2+6@temperature=0@lookahead=3` (C conversations + D draft rows,
 *  then any settings), into the form of a battery file, e.g. `[{ concurrency: 1, rows: 1 }, { concurrency: 2,
 *  rows: 8, set: { temperature: '0', lookahead: '3' } }]`, for checkTests to check. Throws if a test has another
 *  form. */
export function parseTestList(text: string): unknown[] {
    return text.split(',').map(item => {
        const [counts, ...settings] = item.split('@').map(s => s.trim());
        const m = /^(\d+)\s*\+\s*(\d+)$/.exec(counts);
        if (!m)
            throw new Error(`"${item.trim()}" is not a test: write C+D (conversations + draft rows, e.g. 2+6), then `
                + 'any settings as @name=value.');
        const set = settings.map(s => {
            const at = s.indexOf('=');
            if (at <= 0)
                throw new Error(`"${item.trim()}" has a setting without a name and value: "@${s}".`);
            return [s.slice(0, at).trim(), s.slice(at + 1).trim()];
        });
        return { concurrency: Number(m[1]), rows: Number(m[1]) + Number(m[2]),
            ...set.length ? { set: Object.fromEntries(set) } : {} };
    });
}

/**
 *  Checks a battery in the form of a battery file (a list of `{ concurrency, rows, set }`) against `engine`, the
 *  engine's list of its settings, and gets its tests with each setting's value of its kind's type (a number, or
 *  text for a setting of the `text` kind). Throws a message naming the first faulty test. A setting name must be a
 *  request key (ENGINE_SAMPLING_KEYS) or one of the engine's settings; one that cannot change while the engine runs
 *  needs `restart` (--restart-between-tests).
 */
export function checkTests(battery: unknown, engine: readonly EngineSetting[], restart: boolean): TestSettings[] {
    if (!Array.isArray(battery) || !battery.length)
        throw new Error('A battery is a list of one or more tests.');
    const seen = new Set<string>();
    return battery.map((item: unknown, i) => {
        try {
            const test = checkTest(item, engine, restart);
            if (seen.has(getInputsKey(test)))
                throw new Error(`the battery has ${formatTest(test)} twice.`);
            seen.add(getInputsKey(test));
            return test;
        } catch (e) {
            throw new Error(`Test ${i + 1} (${JSON.stringify(item)}): ${e instanceof Error ? e.message : e}`);
        }
    });
}

/** Divides a checked test's `set` by how each setting reaches the engine. `engine` is the engine's list of its
 *  settings, which a test that sets only request keys does not need. */
export function routeSettings(set: TestSettings['set'], engine: readonly EngineSetting[]): RoutedSettings {
    const routed: RoutedSettings = { request: {}, live: {}, restart: {} };
    for (const [name, value] of Object.entries(set ?? {}))
        routed[findTestSetting(name, engine).route][name] = value;
    return routed;
}

/** Gets values for the benchmark to restore live settings after a test, using CHANGE_SETTINGS' names and word
 *  choices. Throws if the starting report lacks a requested setting. */
export function getStartValues(start: MemoryReport, names: readonly string[]): Record<string, string | number> {
    return Object.fromEntries(names.map(name => {
        const key = getChangeName(name), setting = findSetting(`--${name}`);
        const value = start.details[key] ?? start.settings[key];
        if (value === undefined)
            throw new Error(`The engine does not report the starting value of ${key}, which a test changes `
                + 'before other tests run; run with --restart-between-tests.');
        return [key, typeof value === 'number' ? setting?.words?.[value]?.[0] ?? value : value];
    }));
}

/** Converts the benchmark's live setting names into CHANGE_SETTINGS' names. */
export function getChangeValues(values: Record<string, string | number>): Record<string, string | number> {
    return Object.fromEntries(Object.entries(values).map(([name, value]) => [getChangeName(name), value]));
}

/** Checks one test of a battery (see checkTests). */
function checkTest(item: unknown, engine: readonly EngineSetting[], restart: boolean): TestSettings {
    if (!isRecord(item))
        throw new Error('a test is an object such as { "concurrency": 2, "rows": 8 }.');
    const { concurrency, rows, set = {}, ...others } = item;
    if (Object.keys(others).length)
        throw new Error(`unknown fields: ${Object.keys(others).join(', ')}.`);
    if (!Number.isInteger(concurrency) || Number(concurrency) < 1)
        throw new Error('"concurrency" (the conversations at once) must be a whole number of 1 or more.');
    if (!Number.isInteger(rows) || Number(rows) < Number(concurrency))
        throw new Error('"rows" (the conversations and draft rows) must be a whole number, at least "concurrency".');
    if (!isRecord(set))
        throw new Error('"set" must be an object of setting names and values.');
    const test: TestSettings = { concurrency: Number(concurrency), rows: Number(rows) };
    if (Object.keys(set).length)
        test.set = Object.fromEntries(Object.entries(set).map(([name, value]) =>
            [name, checkValue(name, value, engine, restart)]));
    return test;
}

/** Gets a setting's value as its kind takes it (see checkTests), throwing if it cannot take `value`. */
function checkValue(name: string, value: unknown, engine: readonly EngineSetting[], restart: boolean)
    : string | number {
    const { route, kind } = findTestSetting(name, engine);
    if (route === 'restart' && !restart)
        throw new Error(`${name} cannot change while the engine runs; run with --restart-between-tests to start `
            + 'the engine anew for each test.');
    if (typeof value !== 'string' && typeof value !== 'number')
        throw new Error(`${name} must be a number or text.`);
    if (kind === 'text')
        return String(value);
    const number = typeof value === 'number' ? value : value.trim() ? Number(value) : NaN;
    if (!Number.isFinite(number) || (kind !== 'number' && !Number.isInteger(number))
        || (kind === 'switch' && number !== 0 && number !== 1))
        throw new Error(`${name} takes ${kind === 'switch' ? '1 (on) or 0 (off)' : kind === 'int' ? 'a whole number'
            : 'a number'}, not ${JSON.stringify(value)}.`);
    return number;
}

/** Finds how a setting of a test's `set` reaches the engine and the kind of value it takes; throws if `name` is
 *  neither a request key nor a setting of `engine` that a test may change. */
function findTestSetting(name: string, engine: readonly EngineSetting[])
    : { route: SettingRoute; kind: EngineSetting['kind'] } {
    if (ENGINE_SAMPLING_KEYS.includes(name))
        return { route: 'request', kind: 'number' };
    if (COUNT_SETTINGS.includes(name))
        throw new Error(`a test sets ${name} by its conversations and rows, not in "set".`);
    const setting = engine.find(s => s.name === name);
    if (!setting)
        throw new Error(`unknown setting "${name}": it is neither a request key (${ENGINE_SAMPLING_KEYS.join(', ')}) `
            + 'nor one of the engine\'s settings (its --list-settings).');
    return { route: setting.live ? 'live' : 'restart', kind: setting.kind };
}

/** Gets the protocol name for a canonical engine setting; the app's catalog covers exceptions such as context. */
function getChangeName(name: string): string {
    return findSetting(`--${name}`)?.live ?? name.replaceAll('-', '_');
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return !!value && typeof value === 'object' && !Array.isArray(value);
}

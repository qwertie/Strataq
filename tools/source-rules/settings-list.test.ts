/** Checks the list of settings (engine/src/common/settings_list.cpp) against the code that reads them
 *  (docs/ARCHITECTURE.md, "One settings reader").
 *
 *  Fails when engine code reads a setting the list does not have, when the list has one that no code reads (unless it
 *  is Retired), when a setting is read as a kind other than the listed one, when its owner is not the code that reads
 *  it, when engine code names a setting by its environment variable, when a setting has the name of an engine's own
 *  command-line option, when an alias is unsound, or when code outside the engine names a variable that the engines
 *  would call unknown. */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import test from 'node:test';

import { expectNone, findStrings, listFiles, readCppFiles, ROOT, stripComments, TEST_PROGRAM } from './cpp-sources.ts';

const LIST = 'engine/src/common/settings_list.cpp';
const LIST_FILES = [LIST, 'engine/src/common/settings_list_minor.inc'];
/** Matches an engine's own option: compared with an argument, or the first item of an option table's entry. */
const OPTION = /(?:==\s*|\{\s*)"--([a-z0-9-]+)"/g;
/** Matches a read through strata::settings(): group 1 or 2 is the reader, group 3 the setting. */
const READ = new RegExp(String.raw`(?:(?:\.|->)\s*(is_on|tri|int_or|i64_or|double_or|text)|` +
    String.raw`\b(sm75_switch|is_kernel_setting_on|get_kernel_setting_int))\(\s*"([^"]+)"`, 'g');
const KIND_OF_READER = new Map([['is_on', 'Switch'], ['tri', 'Switch'], ['int_or', 'Int'], ['i64_or', 'Int'],
    ['double_or', 'Number'], ['text', 'Text'], ['sm75_switch', 'Switch'], ['is_kernel_setting_on', 'Switch'],
    ['get_kernel_setting_int', 'Int']]);
/** Matches an entry of kSettings: name, kind, owner and status. */
const ENTRY = /^\s*\{"([^"]+)",\s*(\w+),\s*(\w+),\s*(\w+),/gm;
/** Matches an entry of kAliases: alias, primary, hidden and the optional conversion of the value. */
const ALIAS = /^\s*\{"([^"]+)",\s*"([^"]+)",\s*(true|false)(?:,\s*(\w+))?\},/gm;
/** Gets the owner of the code in each model family's folder; other code is Shared. */
const OWNER_OF_FAMILY = new Map([['qwen38', 'Qwen38'], ['deepseekv41', 'DSV41'],
    ['nemochonk', 'NemoChonk']]);
const FAMILY_FOLDER = /^engine\/(?:src|include\/strata)\/models\/([^/]+)\//;
/** Text that has the form of a variable name but is not a setting: the first word of a tuning file. */
const NOT_SETTINGS = new Set(['STRATA_HIPBLASLT_TUNING_V1', 'STRATA_ROCBLAS_TUNING_V1']);
/** Matches the name of a variable that report_unknown_settings looks at. */
const VARIABLE = /(?:STRATA|DS4)_[A-Z0-9_]+(?![A-Z0-9_])/g;
/** CMake cache entries used by the build launchers (the engines' and the picture reader's) and discovery code;
 *  these are not exported to engines. */
const CMAKE_OPTIONS = new Set(['STRATA_BUILD_DSV41', 'STRATA_BUILD_TESTS', 'STRATA_ENABLE_CUDA', 'STRATA_ENABLE_HIP',
    'STRATA_MMQ_KQUANTS', 'STRATA_PORTABLE', 'STRATA_VISION_CUDA', 'STRATA_VISION_HIP', 'STRATA_VISION_HIP_ARCHS']);
/** The suffixes of the code of the programs around the engines: the app, its launchers and the tools. */
const OTHER_CODE_SUFFIXES = ['.mjs', '.js', '.cjs', '.ts', '.tsx', '.rs', '.sh', '.ps1', '.bat', '.cmd', '.py'];
/** Matches tests and installed packages among that code, which start no engine of the user's. */
const OTHER_TEST = /(^|\/)(tests?|node_modules)\/|\.(test|spec)\.[cm]?[jt]sx?$/;

/** An entry of kAliases: an older name of a setting or of an engine's own option. */
interface Alias {
    name: string;
    primary: string;
    /** Whether the alias converts its value, which only the setting reader can do. */
    converts: boolean;
}

/** A read of a setting in the engines' code. */
interface Read {
    kind: string;
    rel: string;
}

const listText = LIST_FILES.map(f => readFileSync(path.join(ROOT, f), 'utf8')).join('\n');
const listed = new Map(Array.from(listText.matchAll(ENTRY), m => [m[1], { kind: m[2], owner: m[3], status: m[4] }]));
const aliases: Alias[] = Array.from(listText.matchAll(ALIAS),
    m => ({ name: m[1], primary: m[2], converts: m[4] !== undefined && m[4] !== 'nullptr' }));
// The engines and their tests, comments removed; engine/tools/ and engine/third_party/ start no engine
const code = readCppFiles('engine/src', 'engine/include', 'engine/tests').filter(f => !LIST_FILES.includes(f.rel))
    .map(f => ({ rel: f.rel, text: stripComments(f.text) }));
const reads = findReads();
const options = new Set(code.filter(f => !isTest(f.rel)).flatMap(f => Array.from(f.text.matchAll(OPTION), m => m[1])));
const liveNames = new Set([...listed].filter(([, s]) => s.status !== 'Retired').map(([name]) => name));

test('code reads only listed settings', () => {
    expectNone([...reads.keys()].filter(name => !listed.has(name)), `add these to ${LIST}`);
});

test('listed settings are read', () => {
    expectNone([...liveNames].filter(name => !reads.has(name)),
        'no code reads these settings (remove them or mark them Retired)');
});

test('kinds match the list', () => {
    // a text read beside a typed one is allowed: a keyword checked first, or the value in a message
    const bad = [...reads].flatMap(([name, sites]) => {
        const kind = listed.get(name)?.kind;
        const kinds = [...new Set(sites.map(s => s.kind))].sort();
        const typed = kinds.filter(k => k !== 'Text');
        const fits = typed.length > 0 ? typed.every(k => k === kind) : kind === 'Text';
        return kind === undefined || fits ? [] : [`${name} is listed as ${kind}, read as ${kinds.join(', ')}`];
    });
    expectNone(bad, 'read these settings as their listed kind, or list the kind they are read as');
});

test('owners match the code', () => {
    const bad = [...reads].flatMap(([name, sites]) => {
        const [listedOwner, owner] = [listed.get(name)?.owner, getOwner(sites)];
        return listedOwner === undefined || listedOwner === owner ? []
            : [`${name}: listed ${listedOwner}, read by ${owner}`];
    });
    expectNone(bad, 'list these settings with the owner of the code that reads them');
});

test('engine code names settings by name', () => {
    const bad = code.filter(f => !isTest(f.rel)).flatMap(f => findStrings(f.text)
        .filter(s => /^(STRATA|DS4)_[A-Z0-9_]+$/.test(s) && !NOT_SETTINGS.has(s)).map(s => `${f.rel}: ${s}`));
    expectNone(bad, 'name these settings as the reader does ("gpu-experts-only", not its variable)');
});

test('no setting is an engine option', () => {
    // (take_setting_args leaves a Retired setting's name to the engine's own option of that name)
    expectNone([...liveNames].filter(name => options.has(name)),
        "these settings have the name of an engine's own option; read the setting instead");
});

test('aliases are sound', () => {
    const names = aliases.map(a => a.name);
    expectNone(names.filter((n, i) => names.indexOf(n) !== i || listed.has(n)),
        "an alias may not repeat or be a setting's name");
    expectNone(aliases.filter(a => !listed.has(a.primary) && (!options.has(a.primary) || a.converts))
        .map(a => `${a.name} -> ${a.primary}`), 'aliases of nothing (neither a listed setting nor an engine option; ' +
        'one that converts its value must stand for a setting)');
});

test('code outside the engine names only live settings', () => {
    // report_unknown_settings calls every other STRATA_* or DS4_* variable unknown when an engine starts
    const known = new Set([...liveNames, ...aliases.filter(a => liveNames.has(a.primary)).map(a => a.name)]);
    expectNone(findOtherProgramsVariables().filter(v => !known.has(getSettingName(v))),
        'the engines call these variables unknown at start: use a live setting, or teach report_unknown_settings ' +
        `(${LIST}) the names other programs use`);
});

test('the name rule', () => {
    assert.equal(getSettingName('STRATA_GPU_EXPERTS_ONLY'), 'gpu-experts-only');
    assert.equal(getSettingName('STRATA_API_KEY_'), 'api-key-');
    assert.equal(getSettingName('DS4_CHUNK'), 'DS4_CHUNK');
});

/** Gets the setting that environment variable `variable` holds, as engine/include/strata/base/settings.hpp names it,
 *  or `variable` for a name that does not follow the rule; a trailing `_` (a prefix of names) stays as `-`. */
function getSettingName(variable: string): string {
    return variable.startsWith('STRATA_') ? variable.slice(7).toLowerCase().replaceAll('_', '-') : variable;
}

/** Gets, by setting name, each read through strata::settings() in the engines' code. */
function findReads(): Map<string, Read[]> {
    const found = new Map<string, Read[]>();
    for (const f of code) {
        for (const m of f.text.matchAll(READ)) {
            const name = getSettingName(m[3]);
            if (!/^[a-z0-9-]+$/.test(name))
                continue;
            const sites = found.get(name) ?? [];
            sites.push({ kind: KIND_OF_READER.get(m[1] ?? m[2]) ?? '', rel: f.rel });
            found.set(name, sites);
        }
    }
    return found;
}

/** Gets the owner that a setting read at `sites` should have: the one model family whose code reads it, Shared when
 *  more than one or shared code reads it, Tests when only tests do. */
function getOwner(sites: Read[]): string {
    const owners = new Set(sites.filter(s => !isTest(s.rel))
        .map(s => OWNER_OF_FAMILY.get(FAMILY_FOLDER.exec(s.rel)?.[1] ?? '') ?? 'Shared'));
    return owners.size === 0 ? 'Tests' : owners.size === 1 ? [...owners][0] : 'Shared';
}

/** Tells whether engine file `rel` belongs to a test rather than an engine. */
function isTest(rel: string): boolean {
    return rel.startsWith('engine/tests/') || TEST_PROGRAM.test(rel);
}

/** Gets the STRATA_* and DS4_* names in the code of the programs around the engines, leaving out their tests, the
 *  engine's own folder and the records in docs/ and benchmarks/. */
function findOtherProgramsVariables(): string[] {
    return listFiles('.').filter(rel => OTHER_CODE_SUFFIXES.includes(path.extname(rel)) && !OTHER_TEST.test(rel) &&
        !rel.startsWith('engine/') && !rel.startsWith('docs/') && !rel.startsWith('benchmarks/'))
        .flatMap(rel => readFileSync(path.join(ROOT, rel), 'utf8').match(VARIABLE) ?? [])
        .filter(name => !CMAKE_OPTIONS.has(name));
}

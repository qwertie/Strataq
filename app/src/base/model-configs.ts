/**
 *  A model configuration is a run-config file (`<name>.json`): which engine program to start, with which model and
 *  settings. The format is the one Strata's setup wrote, so existing files work unchanged; keys Strataq does not
 *  read are kept when a model configuration is saved.
 */
export interface ModelConfig {
    /** Engine program: a path, relative to `cwd`; if absent, the newest build of the model's engine (see
     *  `getEngine`) in the checkout's build folders. */
    exe?: string;
    /** The model: its GGUF file (the first one of a split model) or a folder holding one model, relative to `cwd`.
     *  Strataq makes the engine's pack for it (src/packs). Strata-era model configurations name a pack in `args`
     *  instead. */
    model?: string;
    /** Engine arguments (without `--serve`), e.g. `["--max-context", "65536"]`. */
    args?: string[];
    /** Folder the engine runs in and that relative paths start from; relative to this file's folder. */
    cwd?: string;
    /** Folder with the model's tokenizer and chat template; default: the pack's `tokenizer` folder. */
    tokenizer?: string;
    /** Model name the APIs answer to; default: the model configuration's name. */
    model_name?: string;
    /** The model's architecture: an `arch` of ENGINES (`qwen4exp` for Qwen3.8 and Qwen4, `deepseek41` for DeepSeek
     *  V4.1, `qwen35moe` for Qwen3.6); if absent, guessed from the engine program's name. */
    arch?: string;
    /** File the engine's log is appended to. */
    log?: string;
    /** Folders added to PATH (Windows) or LD_LIBRARY_PATH (Linux) for the engine's libraries. */
    lib_dirs?: string[];
    /** Environment variables of other programs (such as `HSA_USERPTR_FOR_PAGED_MEM`) for the engine. An engine
     *  setting (`STRATA_<NAME>`) found here becomes its flag in `args` when the model configuration is read
     *  (`getModelConfigWithEnv`). */
    env?: Record<string, string>;
    /** GPU indices the engine may use (sets CUDA_VISIBLE_DEVICES or HIP_VISIBLE_DEVICES): one card (`2`), or
     *  several (`[0, 2]` or `"0,2"`), which split the model's layers between them unless `args` has
     *  `--peer-device`. */
    gpu?: number | number[] | string;
    /** Where a split over several `gpu` cards starts each later card's layers, given to the engine as
     *  `--layer-split` unless `args` has one: `"auto"` (the default) places them by each card's free memory;
     *  otherwise the first layer of each card after the first (`"24,36,42"` or `[24, 36, 42]` for four cards). */
    layer_split?: string | number | number[];
    /** How many requests may decode together, given to the engine as `--batch` unless `args` has `--batch` or
     *  `--slots`; 1 or absent: one at a time. */
    parallel?: number;
    /** `false` starts the model without its drafter (the draft layer that guesses the next tokens), whatever
     *  `args` say, as `"drafting": "off"` does; that one also turns off guesses from the conversation's text. */
    mtp?: boolean;
    /** `"off"`: see `mtp`. */
    drafting?: string;
    /** `hip` for AMD; otherwise CUDA. */
    backend?: string;
    /** Seconds to wait for the engine to load the model (default 900). */
    engine_ready_s?: number;
    /** Default sampling for requests that do not choose their own. */
    sampling?: { temperature?: number; top_p?: number; top_k?: number; min_p?: number };
    [other: string]: unknown;
}

/** The settings a new model configuration starts with, which the benchmark's standard settings also use (with every
 *  "hack" off): a 240,000-token conversation limit (the paged engines set less than 300 bytes aside per token of it at
 *  start, CONVERSATION_SIZES; Qwen3.6 sets aside about 50 KiB, so lower it there), temperature 0.7 with typical draft
 *  acceptance, the drafter automatic, and the engine's defaults for the rest (strata-qwen4 skips a few experts where
 *  that measured faster). */
export const NEW_MODEL_CONFIG
    : { readonly args: readonly string[]; readonly sampling: Readonly<ModelConfig['sampling']> } = {
    args: ['--max-context', '240000', '--draft-rule', 'typical', '--drafter', 'auto'],
    sampling: { temperature: 0.7 },
};

/** Gets a new copy of NEW_MODEL_CONFIG, to change or save. */
export function getNewModelConfig(): ModelConfig {
    return { args: [...NEW_MODEL_CONFIG.args], sampling: { ...NEW_MODEL_CONFIG.sampling } };
}

/**
 *  The fields of a model configuration that a page on another computer may change, by path (`vision.mmproj` is the
 *  `mmproj` key of the `vision` section). The others name programs, library folders, the environment or engine
 *  arguments, through which a model configuration could run any program on this computer, so only this computer
 *  changes them: the server refuses another computer's change to them (the server's remote-edits.ts) and the model
 *  configuration editor locks them (its RemoteLock). The paths among them are REMOTE_PATHS.
 */
export const REMOTELY_EDITABLE: readonly string[] = ['model', 'tokenizer', 'model_name', 'arch', 'backend', 'gpu',
    'layer_split', 'parallel', 'mtp', 'drafting', 'engine_ready_s', 'sampling', 'vision.mmproj', 'vision.model',
    'vision.gpu', 'vision.max_tokens'];

/** The fields of REMOTELY_EDITABLE that name a file or folder, and which it must be: another computer may set them
 *  only to one on this computer's own drives. */
export const REMOTE_PATHS: Readonly<Record<string, 'file' | 'folder' | 'file or folder'>> = {
    model: 'file or folder', tokenizer: 'folder', 'vision.mmproj': 'file', 'vision.model': 'file',
};

/** Tells whether a page on another computer may change the field at `fieldPath` (REMOTELY_EDITABLE). */
export function isRemotelyEditable(fieldPath: string): boolean {
    return REMOTELY_EDITABLE.includes(fieldPath);
}

/** The model families Strataq serves; each has its own chat template, tool-call syntax and effort words. */
export type ModelFamily = 'qwen' | 'deepseek41';

/** A model configuration file as the server lists it. */
export interface ModelConfigEntry {
    /** Name shown in the table and used in URLs: the file name without `.json`. */
    name: string;
    /** Full path of the file. */
    file: string;
    config: ModelConfig;
    /** Error that made the file unreadable, if any (then `config` is empty). */
    error?: string;
}

/** The server's answer to `GET /api/model-configs`. */
export interface ModelConfigList {
    /** The folder of the model configuration files. */
    folder: string;
    configs: ModelConfigEntry[];
    /** The name of the loaded model configuration, if any. */
    loaded?: string;
    /** True if the page that asks is on another computer, which may change only the REMOTELY_EDITABLE fields. */
    fromOtherComputer: boolean;
    /** The downloaded models that no model configuration names: each one's single or first GGUF file. */
    unconfigured: string[];
}

/** Engine flags that take no value. Every other flag takes one (`--max-context 65536`); a few take two. */
const SWITCH_FLAGS = new Set(['--resident-experts', '--greedy', '--no-ple', '--batch-mtp', '--prompt-cache-spread',
    '--no-capture', '--keep-canonical', '--stream-token', '--prefill-head-alias']);
/** Engine flags that take two values. */
const PAIR_FLAGS = new Set(['--control-vector-layer-range']);

/** Splits engine arguments into flags with their values, in order. A value that is not preceded by a flag is
 *  kept under an empty flag name. Inline values (`--name=value`) are split from their flag. */
export function splitArgs(args: readonly string[]): [flag: string, values: string[]][] {
    const out: [string, string[]][] = [];
    for (let i = 0; i < args.length; i++) {
        const flag = args[i];
        if (!flag.startsWith('--')) {
            out.push(['', [flag]]);
            continue;
        }
        const equals = flag.indexOf('=');
        if (equals >= 0) {
            out.push([flag.slice(0, equals), [flag.slice(equals + 1)]]);
            continue;
        }
        const count = SWITCH_FLAGS.has(flag) ? 0 : PAIR_FLAGS.has(flag) ? 2 : 1;
        // A flag followed by another flag (or nothing) is a switch, whatever its name
        let n = 0;
        while (n < count && i + 1 + n < args.length && !args[i + 1 + n].startsWith('--'))
            n++;
        out.push([flag, args.slice(i + 1, i + 1 + n)]);
        i += n;
    }
    return out;
}

/** Formats engine arguments one flag per line, with its values, for editing as text. */
export function formatArgLines(parts: readonly [string, string[]][]): string {
    return parts.map(([flag, values]) => [flag, ...values].filter(Boolean).join(' ')).join('\n');
}

/** Parses arguments written one flag per line: the flag, then its value (the rest of the line, which may hold
 *  spaces) or, for a flag that takes two values, two words. */
export function parseArgLines(text: string): string[] {
    return text.split('\n').map(line => line.trim()).filter(Boolean).flatMap(line => {
        const space = line.search(/\s/);
        if (space < 0)
            return [line];
        const flag = line.slice(0, space), rest = line.slice(space).trim();
        return [flag, ...(PAIR_FLAGS.has(flag) ? rest.split(/\s+/) : [rest])];
    });
}

/** Gets the value of `flag` in `args` (the last one if it is repeated, counting its older spellings in
 *  FLAG_ALIASES): its value, `true` for a switch, or `undefined` if absent. */
export function getArg(args: readonly string[] | undefined, flag: string): string | true | undefined {
    const found = splitArgs(args ?? []).filter(([f]) => isSpellingOf(f, flag)).at(-1);
    if (!found)
        return undefined;
    const value = found[1].length ? found[1].join(' ') : true;
    return found[0] !== flag && value !== true ? FLAG_ALIASES[found[0]].convert(value) : value;
}

/** Gets `args` with `flag` set to `value` (`true`: a switch; `undefined`/`false`: removed), and its older
 *  spellings removed. An existing flag keeps its position; a new one goes at the end. */
export function setArg(args: readonly string[] | undefined, flag: string, value: string | boolean | undefined)
    : string[] {
    const parts = splitArgs(args ?? []);
    const index = parts.findIndex(([f]) => isSpellingOf(f, flag));
    const replacement: [string, string[]][] = value === undefined || value === false ? []
        : [[flag, value === true ? [] : [value]]];
    const kept = parts.filter(([f], i) => !isSpellingOf(f, flag) || i === index);
    const at = kept.findIndex(([f]) => isSpellingOf(f, flag));
    if (at >= 0)
        kept.splice(at, 1, ...replacement);
    else
        kept.push(...replacement);
    return kept.flatMap(([f, values]) => (f ? [f, ...values] : values));
}

/**
 *  Gets `config` with the environment variables `env` added. A variable holding an engine setting (`STRATA_<NAME>`)
 *  goes into `args` as that setting's flag (`--<name>`), since the engines read the two alike; with `overriding` false,
 *  a flag already in `args` keeps its value, as the engines prefer the flag. An empty value removes the flag when
 *  `overriding`, as the engines ignore an empty variable. Other programs' variables go into `env`, which is left out
 *  when none remain. Precedence across older spellings is limited to FLAG_ALIASES; the full alias catalog
 *  belongs to the engine.
 */
export function getModelConfigWithEnv(config: ModelConfig, env: Readonly<Record<string, string>> | undefined,
    overriding: boolean): ModelConfig {
    let args = config.args;
    const others: Record<string, string> = { ...config.env };
    for (const [variable, value] of Object.entries(env ?? {})) {
        const flag = getSettingFlag(variable);
        if (!flag)
            others[variable] = value;
        else if (overriding || getArg(args, flag) === undefined)
            args = setArg(args, flag, value || undefined);
    }
    return { ...config, args, env: Object.keys(others).length ? others : undefined };
}

/** Gets `config` with the engine settings of its `env` moved into `args` (`getModelConfigWithEnv`), as it is read
 *  and saved, so that each setting has one place in a model configuration. A retired setting's variable, which the
 *  engines ignored, becomes a flag they refuse as unknown: the app cannot identify retired settings before running
 *  an engine. */
export function getModelConfigWithSettingsAsArgs(config: ModelConfig): ModelConfig {
    return getModelConfigWithEnv({ ...config, env: undefined }, config.env, false);
}

/** Gets the engine flag of the setting that environment variable `variable` holds (`STRATA_PF_FUSED`:
 *  `--pf-fused`), or undefined for another program's variable; the engines' `get_setting_name` in C++. */
function getSettingFlag(variable: string): string | undefined {
    const name = variable.startsWith('STRATA_') ? variable.slice('STRATA_'.length).toLowerCase().replaceAll('_', '-')
        : '';
    return /^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(name) ? `--${name}` : undefined;
}

/** Older spellings of engine flags that the engines still take: the current flag, and how a value of the old
 *  one is written for it. */
const FLAG_ALIASES: Record<string, { flag: string; convert(value: string): string }> = {
    // --route-tail-skip R keeps each token's top R experts, which --expert-skip-hack spells -R
    '--route-tail-skip': { flag: '--expert-skip-hack', convert: v => /^\d+$/.test(v) ? String(-Number(v)) : v },
    '--prefill': { flag: '--prefill-chunk', convert: v => v },
};

/** Tells whether `f` is `flag` or one of its older spellings. */
function isSpellingOf(f: string, flag: string): boolean {
    return f === flag || FLAG_ALIASES[f]?.flag === flag;
}

/** Gets the model family a model configuration runs: from `arch` (which the model configuration editor sets from the
 *  model, and ModelConfigStore fills in from a Strata-era model configuration's pack folder), else guessed from its
 *  engine program's name. */
export function getFamily(config: ModelConfig): ModelFamily {
    if (config.arch === 'deepseek41' || /ds41|dsv41|deepseek/i.test(config.exe ?? ''))
        return 'deepseek41';
    return 'qwen';
}

/** Gets a name for a new model configuration of the model in `model` (a file or folder): its name without the shard
 *  number and extension, with invalid characters replaced and a number added for taken or reserved names. */
export function getNewModelConfigName(model: string, takenNames: readonly string[]): string {
    const base = (model.split(/[\\/]/).filter(Boolean).at(-1) ?? '').replace(/(-\d{5}-of-\d{5})?\.gguf$/i, '')
        .replace(/[^\w.-]+/g, '-').replace(/^\.+/, '') || 'model';
    let name = base;
    for (let n = 2; takenNames.includes(name) || isReservedFileName(`${name}.json`); n++)
        name = `${base}-${n}`;
    return name;
}

/** File name of the list of tool servers (src/mcp), kept in the user data folder beside model configurations. */
export const MCP_FILE_NAME = 'mcp.json';

/** File name of the server's own settings (src/server/network.ts), kept in the user data folder beside model
 *  configurations. */
export const SERVER_SETTINGS_FILE_NAME = 'server-settings.json';

/** The user data folder's files that are not model configurations, with what each holds. */
const RESERVED_FILES: Record<string, string> = {
    [MCP_FILE_NAME]: 'lists the tool servers',
    [SERVER_SETTINGS_FILE_NAME]: "holds the server's own settings",
};

/** Tells whether `file` is one of the user data folder's files that are not model configurations, ignoring case as
 *  Windows does. */
export function isReservedFileName(file: string): boolean {
    return Object.hasOwn(RESERVED_FILES, file.toLowerCase());
}

/** Gets the file name of the model configuration called `name`, refusing names that could leave the model
 *  configuration folder or replace a file of RESERVED_FILES. */
export function getModelConfigFileName(name: string): string {
    if (!/^[\w.-]+$/.test(name) || name.startsWith('.'))
        throw new RangeError('A model configuration name may contain only letters, digits, "-", "_" and ".".');
    const file = `${name}.json`;
    if (isReservedFileName(file))
        throw new RangeError(`A model configuration cannot be called "${name}": ${file.toLowerCase()} `
            + `${RESERVED_FILES[file.toLowerCase()]}.`);
    return file;
}

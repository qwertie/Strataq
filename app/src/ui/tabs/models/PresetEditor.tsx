import { type Observable } from '@legendapp/state';
import { observer, useObservable } from '@legendapp/state/react';
import { useEffect, useRef, useState } from 'react';

import { ENGINES, type EngineCheck } from '../../../base/engines.ts';
import { findSizedModel } from '../../../base/model-sizes.ts';
import {
    formatArgLines, getArg, getFamily, getNewPresetName, NEW_PRESET, parseArgLines, setArg, splitArgs, type Preset,
    type PresetEntry
} from '../../../base/presets.ts';
import { isForFamily, SETTINGS, type SettingInfo } from '../../../base/settings.ts';
import { Dialog } from '../../common/Dialog.tsx';
import { Button, NumberField, Select, TextArea, TextField } from '../../common/fields.tsx';
import { type Holder } from '../../common/holders.ts';
import { InfoTip } from '../../common/InfoTip.tsx';
import { Expander, FlexColumn, FlexRow } from '../../common/layout.tsx';
import { ValidatedContext, ValidationIssues } from '../../common/validation.ts';
import { callApi, refreshPresets, server$, usePolling } from '../../data/server.ts';
import { PathField } from '../../parts/PathField.tsx';
import { SettingField } from '../../parts/SettingField.tsx';
import { SettingGroups } from '../../parts/SettingGroups.tsx';
import { AdvancedSettings } from './AdvancedSettings.tsx';
import { EngineField } from './EngineField.tsx';

/** The model pack folder's setting, the first field of the editor. */
const PACK_SETTING = SETTINGS.find(s => s.flag === '--pack')!;

/** What the preset editor edits: the preset's name and its file's contents. */
interface Editing {
    name: string;
    preset: Preset;
}

/** A dialog that creates or edits a preset. `original` is the preset being edited (undefined for a new one);
 *  `template` supplies a new preset's engine settings. The model pack decides the model family and the engine
 *  program, and names a new preset. */
export const PresetEditor = observer(function PresetEditor(p: {
    original?: PresetEntry;
    template?: Preset;
    onClose(): void;
}) {
    const editing$ = useObservable<Editing>(() => ({
        name: p.original?.name ?? '',
        preset: structuredClone(p.original?.preset ?? newPresetFrom(p.template)),
    }));
    const preset$ = editing$.preset;
    const editing = editing$.get();
    const family = getFamily(editing.preset), model = findSizedModel(editing.preset);
    const [saveError, setSaveError] = useState('');
    const [check, setCheck] = useState<EngineCheck>();
    const [showAdvanced, setShowAdvanced] = useState(false);
    const issues = validate(editing, check, p.original?.name);
    const startFolder = server$.presetsFolder.get();
    const fits = (s: SettingInfo) => isForFamily(s, family);
    const field = (s: SettingInfo) =>
        <SettingField key={s.flag} setting={s} value={holdArg(preset$.args, s.flag)} startFolder={startFolder}
            model={model}/>;
    const pack = getArg(editing.preset.args, '--pack');
    // Polled so that an engine built in the build window is found
    usePolling(async () => {
        const preset = structuredClone(preset$.peek());
        const result = await callApi<EngineCheck>('POST', '/api/engines/check', { preset });
        const current = preset$.peek();
        if (getArg(current.args, '--pack') === getArg(preset.args, '--pack') && current.cwd === preset.cwd)
            setCheck(result);
    }, 5000, [pack, editing.preset.cwd]);
    // The model follows the pack; a pack that holds no known model forgets the one an earlier pack set (not one the
    // reader chose for an unrecognized pack)
    const packArch = useRef<string | null>(undefined);
    useEffect(() => {
        if (check?.packArch)
            preset$.arch.set(check.packArch);
        else if (check?.packArch === null && packArch.current)
            preset$.arch.set(undefined);
        if (check)
            packArch.current = check.packArch;
    }, [check?.packArch]);
    // Qwen3.8's GGUF file follows the pack, like the name, until the reader chooses another file
    const packGguf = useRef<string>(undefined);
    useEffect(() => {
        const native = getArg(preset$.args.peek(), '--native');
        if (check && (native === undefined || native === packGguf.current))
            preset$.args.set(setArg(preset$.args.peek(), '--native', check.packGguf));
        packGguf.current = check?.packGguf;
    }, [check?.packGguf]);
    // A new preset is named after its pack until the reader types another name
    const packName = useRef('');
    useEffect(() => {
        if (p.original || typeof pack !== 'string')
            return;
        const name = editing$.name.peek();
        if (!name || name === packName.current)
            editing$.name.set(packName.current = getNewPresetName(pack, server$.presets.peek().map(e => e.name)));
    }, [pack]);
    const familyField = <Select label="Model family" value={preset$.arch} emptyLabel="(found from the model pack)"
        choices={ENGINES.map(e => [e.arch, e.model] as const)}
        info={'Decides the engine program, the chat template, tool-call format and sampling defaults. Strataq sets '
            + 'it from the model pack when it can tell.'}/>;

    return (
        <Dialog title={p.original ? `Edit preset "${p.original.name}"` : 'New preset'} onClose={p.onClose} width={900}
            buttons={<>
                {saveError && <span className="error-box">{saveError}</span>}
                <Button onClick={p.onClose}>Cancel</Button>
                <Button variant="primary" disabled={issues.hasErrors()} onClick={save}>Save</Button>
            </>}>
            <ValidatedContext.Provider value={issues}>
                <FlexColumn gap={12}>
                    <div className="form-grid">
                        {field(PACK_SETTING)}
                        <TextField label="Preset name" value={editing$.name} placeholder="the model pack's name"
                            info="Shown in the table and used in the file name: strata-<name>.json."/>
                        {/* (until the model is known, from the pack or the family chosen, no engine can be named) */}
                        {(editing.preset.arch || editing.preset.exe) &&
                            <EngineField preset$={preset$} check={check} startFolder={startFolder}/>}
                        {check?.packArch === null && familyField}
                        {SETTINGS.filter(s => s.basic && fits(s) && s !== PACK_SETTING).map(field)}
                    </div>
                    <Expander title="More settings">
                        <FlexColumn gap={14}>
                            <SettingGroups settings={SETTINGS.filter(s => !s.basic && fits(s))} field={field}/>
                            <FlexRow align="center">
                                <Button onClick={() => setShowAdvanced(true)}>Advanced settings…</Button>
                                <span className="muted small">Every other setting the engine reads, with the engine's
                                    own descriptions.</span>
                            </FlexRow>
                            <h3>Files and environment</h3>
                            <div className="form-grid">
                                <TextField label="Model name for the APIs" value={preset$.model_name}
                                    placeholder={editing.name || 'the preset name'}
                                    info="The name clients send as `model`; any name is accepted while it is loaded."/>
                                <PathField label="Tokenizer folder" kind="folder" value={preset$.tokenizer}
                                    startFolder={startFolder} placeholder="<model pack>/tokenizer"
                                    info="Folder with vocab.json, merges.txt and chat_template.jinja."/>
                                <PathField label="Working folder" kind="folder" value={preset$.cwd} placeholder="."
                                    startFolder={startFolder}
                                    info="Folder the engine runs in; relative paths start from it."/>
                                <PathField label="Log file" kind="file" value={preset$.log} startFolder={startFolder}
                                    placeholder="logs/<preset name>.log"/>
                                {check?.packArch !== null && familyField}
                                <Select label="GPU type" value={preset$.backend} emptyLabel="NVIDIA (CUDA)"
                                    choices={[['hip', 'AMD (HIP)']]}/>
                                <TextField label="GPUs" value={holdText(preset$.gpu)} placeholder="all"
                                    info="GPU numbers the engine may use, e.g. 0 or 0,1."/>
                                <NumberField label="Loading time limit" unit="s" value={preset$.engine_ready_s}
                                    placeholder="900" min={10}/>
                            </div>
                            <div className="form-grid">
                                <TextArea label="Library folders (one per line)" rows={3} commitOnBlur
                                    value={holdLines(preset$.lib_dirs)}
                                    info="Added to PATH (Windows) or LD_LIBRARY_PATH (Linux), e.g. the ROCm folder."/>
                                <TextArea label="Environment variables (NAME=value per line)" rows={3} commitOnBlur
                                    value={holdEnv(preset$.env)}/>
                            </div>
                            <h3>Default sampling</h3>
                            <div className="form-grid">
                                <NumberField label="Temperature" value={preset$.sampling.temperature} min={0}
                                    placeholder="model card"/>
                                <NumberField label="Top-p" value={preset$.sampling.top_p} min={0} max={1}
                                    placeholder="model card"/>
                                <NumberField label="Top-k" value={preset$.sampling.top_k} min={1} max={64}
                                    placeholder="model card"/>
                            </div>
                            <OtherArguments args$={preset$.args} preset={editing.preset}
                                fields={SETTINGS.filter(fits)}/>
                        </FlexColumn>
                    </Expander>
                </FlexColumn>
                {showAdvanced && <AdvancedSettings preset={editing.preset} field={field}
                    onClose={() => setShowAdvanced(false)}/>}
            </ValidatedContext.Provider>
        </Dialog>);

    async function save() {
        try {
            const preset = editing$.preset.peek();
            if (preset.sampling && !Object.values(preset.sampling).some(v => v != null))
                delete preset.sampling;
            await callApi('PUT', `/api/presets/${encodeURIComponent(editing.name)}`,
                { preset, oldName: p.original?.name });
            await refreshPresets();
            p.onClose();
        } catch (e) {
            setSaveError((e as Error).message);
        }
    }
});

/** Edits the engine arguments that `fields` (the settings the editor shows fields for) do not cover, one flag per
 *  line, and explains each with the engine's own `--help` text. A setting of another model family is listed here,
 *  so that a preset that has one can still be fixed. */
const OtherArguments = observer(function OtherArguments(p: { args$: Observable<string[] | undefined>;
    preset: Preset; fields: readonly SettingInfo[] }) {
    const known = new Set(p.fields.map(s => s.flag));
    const others = splitArgs(p.args$.get() ?? []).filter(([flag]) => !known.has(flag));
    const [help, setHelp] = useState<Record<string, string>>({});
    useEffect(() => {
        callApi<Record<string, string>>('POST', '/api/engine-help', { preset: p.preset }).then(setHelp, () => {});
    }, [p.preset.exe, p.preset.arch]);
    const value: Holder<string | undefined> = {
        get: () => formatArgLines(others),
        set: text => {
            const kept = splitArgs(p.args$.peek() ?? []).filter(([flag]) => known.has(flag));
            p.args$.set([...kept.flatMap(([f, v]) => (f ? [f, ...v] : v)), ...parseArgLines(text ?? '')]);
        },
    };
    return (
        <FlexColumn gap={6}>
            <TextArea label="Other engine arguments (one per line)" rows={6} commitOnBlur value={value}
                info="Engine flags that the fields above do not cover, passed to the engine as they are."/>
            {others.length > 0 &&
                <FlexRow wrap gap={10} className="small">
                    {others.filter(([f]) => f).map(([flag]) =>
                        <span key={flag}><code>{flag}</code> <InfoTip>{help[flag] ?? 'The engine does not describe '
                            + 'this flag (or its --help could not be read).'}</InfoTip></span>)}
                </FlexRow>}
        </FlexColumn>);
});

/** Gets a holder of one engine flag's value in an argument list; see `SettingField`. Its field path is the
 *  flag, so validation messages can be keyed by flag. */
function holdArg(args$: Observable<string[] | undefined>, flag: string): Holder<string | true | undefined> {
    return {
        get: () => getArg(args$.get(), flag),
        set: value => args$.set(setArg(args$.peek(), flag, value)),
        name: flag,
    };
}

/** Gets a holder that edits a list of strings as lines of text. */
function holdLines(list$: Observable<string[] | undefined>): Holder<string | undefined> {
    return {
        get: () => list$.get()?.join('\n'),
        set: text => list$.set(text ? text.split('\n').map(l => l.trim()).filter(Boolean) : undefined),
    };
}

/** Gets a holder that edits environment variables as `NAME=value` lines. */
function holdEnv(env$: Observable<Record<string, string> | undefined>): Holder<string | undefined> {
    return {
        get: () => Object.entries(env$.get() ?? {}).map(([k, v]) => `${k}=${v}`).join('\n'),
        set: text => {
            const pairs = (text ?? '').split('\n').map(l => l.trim()).filter(l => l.includes('='))
                .map(l => [l.slice(0, l.indexOf('=')).trim(), l.slice(l.indexOf('=') + 1)]);
            env$.set(pairs.length ? Object.fromEntries(pairs) : undefined);
        },
    };
}

/** Gets a holder that edits a value as text (the `gpu` key may be a number, a list or text in old files). */
function holdText(value$: Observable<Preset['gpu']>): Holder<string | undefined> {
    return {
        get: () => {
            const v = value$.get();
            return v == null ? undefined : Array.isArray(v) ? v.join(',') : String(v);
        },
        set: text => value$.set(text?.trim() || undefined),
        name: 'gpu',
    };
}

/** Gets a new preset with the machine settings of `template` (another preset of the same machine) but no model
 *  and no engine program, which come from the model pack the reader chooses; its other settings are NEW_PRESET's. */
function newPresetFrom(template?: Preset): Preset {
    const keep = ['cwd', 'lib_dirs', 'env', 'backend', 'gpu'] as const;
    const preset: Preset = Object.fromEntries(keep.filter(k => template?.[k] != null).map(k => [k, template![k]]));
    return { ...preset, args: [...NEW_PRESET.args], sampling: { ...NEW_PRESET.sampling } };
}

/** Checks a preset being edited; `check` is what the server found for it, and `originalName` the name it had
 *  (undefined if new). */
function validate(editing: Editing, check: EngineCheck | undefined, originalName?: string): ValidationIssues {
    const issues = new ValidationIssues();
    const { name, preset } = editing;
    if (!name)
        issues.add('name', 'Give the preset a name.');
    else if (!/^[\w.-]+$/.test(name) || name.startsWith('.'))
        issues.add('name', 'Use only letters, digits, "-", "_" and ".".');
    else if (name !== originalName && server$.presets.peek().some(e => e.name === name))
        issues.add('name', 'Another preset has this name.');
    if (typeof getArg(preset.args, '--pack') !== 'string')
        issues.add('--pack', 'Choose the model\'s pack folder.');
    else if (check?.packArch === null)
        issues.add('--pack', 'Strataq cannot tell which model this folder holds: choose the model family below.',
            'warning');
    if (getFamily(preset) === 'qwen' && preset.arch !== 'qwen35moe' && getArg(preset.args, '--native') === undefined)
        issues.add('--native', 'Qwen3.8 needs its GGUF file (the first one). Strataq did not find the one this pack '
            + 'was made from.', 'warning');
    const context = Number(getArg(preset.args, '--max-context'));
    if (!(context >= 256))
        issues.add('--max-context', 'Set the context size (256 tokens or more).');
    return issues;
}

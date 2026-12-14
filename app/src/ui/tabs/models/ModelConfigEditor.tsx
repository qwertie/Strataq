import { type Observable } from '@legendapp/state';
import { observer, useObservable } from '@legendapp/state/react';
import { useEffect, useRef, useState, type ReactNode } from 'react';

import { describeUnsupportedTypes } from '../../../base/engine-tensor-types.ts';
import { ENGINES, type EngineCheck } from '../../../base/engines.ts';
import { findSizedModel, getConversationSizes } from '../../../base/model-sizes.ts';
import {
    formatArgLines, getArg, getFamily, getNewModelConfig, getNewModelConfigName, isRemotelyEditable, parseArgLines,
    setArg, splitArgs, type ModelConfig, type ModelConfigEntry,
} from '../../../base/model-configs.ts';
import { findSetting, isForFamily, isIntList, SETTINGS, type SettingInfo } from '../../../base/settings.ts';
import { Dialog } from '../../common/Dialog.tsx';
import { Button, NumberField, Select, TextArea, TextField } from '../../common/fields.tsx';
import { type Holder } from '../../common/holders.ts';
import { InfoTip } from '../../common/InfoTip.tsx';
import { Expander, FlexColumn, FlexRow } from '../../common/layout.tsx';
import { ValidatedContext, ValidationIssues } from '../../common/validation.ts';
import { callApi, refreshModelConfigs, server$, useFinishedDownloads, usePolling } from '../../data/server.ts';
import { t } from '../../i18n.ts';
import { PathField } from '../../parts/PathField.tsx';
import { SettingField } from '../../parts/SettingField.tsx';
import { SettingGroups } from '../../parts/SettingGroups.tsx';
import { AdvancedSettings, useEngineSettings } from './AdvancedSettings.tsx';
import { EngineField } from './EngineField.tsx';
import { ModelAddons } from './ModelAddons.tsx';

/** Engine flags replaced by the editor's model selection. */
const MODEL_FLAGS = ['--pack', '--model', '--native', '--ple-gguf'];

/** The file name and contents being edited by ModelConfigEditor. */
interface Editing {
    name: string;
    config: ModelConfig;
}

/** A dialog that creates or edits a model configuration. `original` is the model configuration being edited (undefined
 *  for a new one); `template` supplies a new model configuration's engine settings, and `model` its model file, if
 *  already chosen. The model decides the model family and the engine program, and names a new model configuration. */
export const ModelConfigEditor = observer(function ModelConfigEditor(p: {
    original?: ModelConfigEntry;
    template?: ModelConfig;
    model?: string;
    onClose(): void;
}) {
    const editing$ = useObservable<Editing>(() => ({
        name: p.original?.name ?? '',
        config: structuredClone(p.original?.config ?? newModelConfigFrom(p.template, p.model)),
    }));
    const config$ = editing$.config;
    const editing = editing$.get();
    const family = getFamily(editing.config), model = findSizedModel(editing.config);
    const [saveError, setSaveError] = useState('');
    const [check, setCheck] = useState<EngineCheck>();
    const [showAdvanced, setShowAdvanced] = useState(false);
    const issues = validate(editing, check, p.original?.name);
    const startFolder = server$.userDataFolder.get();
    const fits = (s: SettingInfo) => isForFamily(s, family);
    const shows = (s: SettingInfo) => fits(s) && !MODEL_FLAGS.includes(s.flag);
    const engineSettings = useEngineSettings(editing.config);
    const kv = getArg(editing.config.args, '--kv') ?? findSetting('--kv')?.default;
    const sizes = model ? getConversationSizes(model).find(x => !x.kv || x.kv === kv) : undefined;
    const field = (s: SettingInfo) =>
        <SettingField key={s.flag} setting={s} value={holdArg(config$.args, s.flag)} startFolder={startFolder}
            model={model} sizes={sizes} defaultText={findDefaultText(s)}/>;
    const shownSettings = SETTINGS.filter(s => !s.basic && shows(s));
    const modelPath = editing.config.model, pack = getArg(editing.config.args, '--pack');
    // Polled so that an engine built in the build window is found, and checked again when a download finishes
    const finishedDownloads = useFinishedDownloads();
    usePolling(async () => {
        const config = structuredClone(config$.peek());
        const result = await callApi<EngineCheck>('POST', '/api/engines/check', { config });
        const current = config$.peek();
        if (current.model === config.model && getArg(current.args, '--pack') === pack && current.cwd === config.cwd)
            setCheck(result);
    }, 5000, [modelPath, pack, editing.config.cwd, finishedDownloads]);
    // A Strata-era model configuration names its pack; use the original model file instead when it can be found
    useEffect(() => {
        if (!check?.packGguf || config$.model.peek())
            return;
        let args = config$.args.peek();
        for (const flag of MODEL_FLAGS)
            args = setArg(args, flag, undefined);
        config$.assign({ model: check.packGguf, args });
    }, [check?.packGguf]);
    // The model family follows the model (or a Strata-era model configuration's pack); a model of no known family
    // forgets the one an earlier model set, but not one the reader chose
    const foundArch = (check?.model && 'arch' in check.model ? check.model.arch : check?.packArch) ?? undefined;
    const isKnownArch = ENGINES.some(e => e.arch === foundArch);
    const lastArch = useRef<string>(undefined);
    useEffect(() => {
        if (isKnownArch)
            config$.arch.set(foundArch);
        else if (foundArch === undefined && lastArch.current)
            config$.arch.set(undefined);
        lastArch.current = isKnownArch ? foundArch : undefined;
    }, [foundArch]);
    // Match the defaults the server allows for new configurations. Preserve edits made before choosing the file.
    const isOnnx = family === 'onnx';
    useEffect(() => {
        if (p.original)
            return;
        const from = getNewModelConfig(isOnnx ? undefined : 'onnx'), to = getNewModelConfig(family);
        let args = config$.args.peek();
        const defaults = [...from.args ?? [], ...to.args ?? []];
        for (const flag of new Set(splitArgs(defaults).map(([flag]) => flag))) {
            if (getArg(args, flag) === getArg(from.args, flag))
                args = setArg(args, flag, getArg(to.args, flag));
        }
        config$.args.set(args);
        if (config$.sampling.temperature.peek() === from.sampling?.temperature)
            config$.sampling.temperature.set(to.sampling?.temperature);
    }, [isOnnx]);
    // A new model configuration is named after its model until the reader types another name
    const modelName = useRef('');
    useEffect(() => {
        if (p.original || !modelPath)
            return;
        const name = editing$.name.peek();
        if (!name || name === modelName.current) {
            modelName.current = getNewModelConfigName(modelPath, server$.configs.peek().map(e => e.name));
            editing$.name.set(modelName.current);
        }
    }, [modelPath]);
    const familyField = <Select label={t('Model family')} value={config$.arch}
        emptyLabel={t('(found from the model)')} choices={ENGINES.map(e => [e.arch, e.model] as const)}
        info={t('Decides the engine program, the chat template, tool-call format and sampling defaults. Strataq sets '
            + 'it from the model when it can tell.', 'config.family-help')}/>;

    return (
        <Dialog title={p.original ? t('Edit model configuration "{name}"', { name: p.original.name })
            : t('New model configuration')}
            onClose={p.onClose} width={900}
            buttons={<>
                {saveError && <span className="error-box">{saveError}</span>}
                <Button onClick={p.onClose}>{t('Cancel')}</Button>
                <Button variant="primary" disabled={issues.hasErrors()} onClick={save}>{t('Save')}</Button>
            </>}>
            <ValidatedContext.Provider value={issues}>
                <FlexColumn gap={12}>
                    <div className="form-grid">
                        <PathField label={t('Model')} kind="file" value={config$.model} startFolder={startFolder}
                            placeholder={t('a .gguf file, its folder or Falcon-H1 Tiny’s .onnx file')}
                            info={isOnnx ? t('Choose Falcon-H1 Tiny’s model_q4.onnx. See docs/ONNX.md for the files.')
                                : t('The model\'s GGUF file (for a model in several files, the first one: '
                                + '…-00001-of-0000N.gguf), or the folder that holds it. The first time the model '
                                + 'loads, Strataq prepares the files its engine needs beside the model.',
                            'config.model-help')}/>
                        <TextField label={t('Model configuration name')} value={editing$.name}
                            placeholder={t('the model\'s name')}
                            info={t('Shown in the table and used in the file name: <name>.json.')}/>
                        {foundArch !== undefined && !isKnownArch && familyField}
                    </div>
                    <RemoteLock fields={['args']}>
                        <div className="form-grid">
                            {SETTINGS.filter(s => s.basic && shows(s)).map(field)}
                        </div>
                    </RemoteLock>
                    <Expander title={t('More settings')}>
                        <FlexColumn gap={14}>
                            {!isOnnx && <RemoteLock fields={['args']}>
                                <SettingGroups settings={shownSettings.filter(s => !s.live)} field={field}
                                    title={<>{t('Start-up settings')} <InfoTip>{t('These stay as they are while the '
                                        + 'model runs. To change one, unload the model, change it here and load the '
                                        + 'model again.', 'config.start-up-help')}</InfoTip></>}/>
                                <SettingGroups settings={shownSettings.filter(s => s.live)} field={field}
                                    title={<>{t('Live settings')} <InfoTip>{t('What these are when the model loads. '
                                        + 'While it runs, they can also change on the Settings tab.',
                                    'config.live-help')}</InfoTip></>}/>
                                <FlexRow align="center">
                                    <Button onClick={() => setShowAdvanced(true)}>{t('Advanced settings…')}</Button>
                                    <span className="muted small">
                                        {t('Every other setting the engine reads, with the engine\'s own descriptions.')}
                                    </span>
                                </FlexRow>
                            </RemoteLock>}
                            <h3>{t('Default sampling')}</h3>
                            <div className="form-grid">
                                <NumberField label={t('Temperature')} value={config$.sampling.temperature} min={0}
                                    placeholder={t('model card')}/>
                                <NumberField label="Top-p" value={config$.sampling.top_p} min={0} max={1}
                                    placeholder={t('model card')}/>
                                <NumberField label="Top-k" value={config$.sampling.top_k} min={1} max={64}
                                    placeholder={t('model card')}/>
                            </div>
                            <h3>{t('Files and environment')}</h3>
                            <div className="form-grid">
                                <TextField label={t('Model name for the APIs')} value={config$.model_name}
                                    placeholder={editing.name || t('the model configuration name')}
                                    info={t('The name clients send as `model`; any name is accepted while it is '
                                        + 'loaded.')}/>
                                <PathField label={t('Tokenizer folder')} kind="folder" value={config$.tokenizer}
                                    startFolder={startFolder}
                                    placeholder={isOnnx ? t('Falcon model folder') : t('made from the model')}
                                    info={isOnnx ? t('Folder with tokenizer.json and chat_template.jinja.')
                                        : t('Folder with vocab.json, merges.txt and chat_template.jinja.')}/>
                                {(foundArch === undefined || isKnownArch) && familyField}
                                {isOnnx ? <span>ONNX Runtime (CPU)</span> : <>
                                    <Select label={t('GPU type')} value={config$.backend} emptyLabel="NVIDIA (CUDA)"
                                        choices={[['hip', 'AMD (HIP)']]}/>
                                    <TextField label="GPUs" value={holdText(config$.gpu)} placeholder={t('all')}
                                        info={t('GPU numbers the engine may use, e.g. 0 or 0,1.')}/>
                                </>}
                                <NumberField label={t('Loading time limit')} unit="s" value={config$.engine_ready_s}
                                    placeholder="900" min={10}/>
                            </div>
                            <RemoteLock fields={['cwd', 'log', 'lib_dirs', 'env', 'args']}>
                                <div className="form-grid">
                                    <PathField label={t('Working folder')} kind="folder" value={config$.cwd}
                                        placeholder="." startFolder={startFolder}
                                        info={t('Folder the engine runs in; relative paths start from it.')}/>
                                    <PathField label={t('Log file')} kind="file" value={config$.log}
                                        startFolder={startFolder} placeholder="logs/<name>.log"/>
                                    <TextArea label={t('Library folders (one per line)')} rows={3} commitOnBlur
                                        value={holdLines(config$.lib_dirs)}
                                        info={t('Added to PATH (Windows) or LD_LIBRARY_PATH (Linux), e.g. the ROCm '
                                            + 'folder.')}/>
                                    <TextArea label={t('Environment variables (NAME=value per line)')} rows={3}
                                        commitOnBlur value={holdEnv(config$.env)}/>
                                </div>
                                <OtherArguments args$={config$.args} config={editing.config}
                                    fields={SETTINGS.filter(fits)}/>
                            </RemoteLock>
                        </FlexColumn>
                    </Expander>
                    {check?.addons && check.model && 'file' in check.model &&
                        <ModelAddons key={check.model.file} addons={check.addons} modelFile={check.model.file}/>}
                    {(editing.config.arch || editing.config.exe) &&
                        <RemoteLock fields={['exe']}>
                            <EngineField config$={config$} check={check} startFolder={startFolder}/>
                        </RemoteLock>}
                </FlexColumn>
                {showAdvanced && <AdvancedSettings config={editing.config} engine={engineSettings} field={field}
                    onClose={() => setShowAdvanced(false)}/>}
            </ValidatedContext.Provider>
        </Dialog>);

    async function save() {
        try {
            const config = editing$.config.peek();
            if (config.sampling && !Object.values(config.sampling).some(v => v != null))
                delete config.sampling;
            await callApi('PUT', `/api/model-configs/${encodeURIComponent(editing.name)}`,
                { config, oldName: p.original?.name });
            await refreshModelConfigs();
            p.onClose();
        } catch (e) {
            setSaveError((e as Error).message);
        }
    }

    /** Gets the default that setting `s` shows while empty: another setting's value it follows, or what the engine
     *  says. */
    function findDefaultText(s: SettingInfo): string | undefined {
        const from = s.defaultFrom && getArg(editing.config.args, s.defaultFrom);
        if (typeof from === 'string')
            return from;
        return engineSettings.settings?.find(e => `--${e.name}` === s.flag)?.default;
    }
});

/** Holds the fields of the editor that edit the model configuration's `fields`. On a page opened from another
 *  computer, whose changes to fields that are not REMOTELY_EDITABLE the server refuses, it disables every control
 *  inside (a disabled fieldset) and says why, once. The server's refusal is what protects; this only explains. */
const RemoteLock = observer(function RemoteLock(p: { fields: string[]; children: ReactNode }) {
    if (!server$.fromOtherComputer.get() || p.fields.every(isRemotelyEditable))
        return p.children;
    return (
        <fieldset disabled className="remote-lock">
            <span className="muted small">{t('Only the computer that runs Strataq can change these.')}</span>
            {p.children}
        </fieldset>);
});

/** Edits the engine arguments that `fields` (the settings the editor shows fields for) do not cover, one flag per
 *  line, and explains each with the engine's own `--help` text. A setting of another model family is listed here,
 *  so that a model configuration that has one can still be fixed. */
const OtherArguments = observer(function OtherArguments(p: { args$: Observable<string[] | undefined>;
    config: ModelConfig; fields: readonly SettingInfo[] }) {
    const known = new Set(p.fields.map(s => s.flag));
    const others = splitArgs(p.args$.get() ?? []).filter(([flag]) => !known.has(flag));
    const [help, setHelp] = useState<Record<string, string>>({});
    useEffect(() => {
        callApi<Record<string, string>>('POST', '/api/engine-help', { config: p.config }).then(setHelp, () => {});
    }, [p.config.exe, p.config.arch]);
    const value: Holder<string | undefined> = {
        get: () => formatArgLines(others),
        set: text => {
            const kept = splitArgs(p.args$.peek() ?? []).filter(([flag]) => known.has(flag));
            p.args$.set([...kept.flatMap(([f, v]) => (f ? [f, ...v] : v)), ...parseArgLines(text ?? '')]);
        },
    };
    return (
        <FlexColumn gap={6}>
            <TextArea label={t('Other engine arguments (one per line)')} rows={6} commitOnBlur value={value}
                info={t('Engine flags that the fields above do not cover, passed to the engine as they are.')}/>
            {others.length > 0 &&
                <FlexRow wrap gap={10} className="small">
                    {others.filter(([f]) => f).map(([flag]) =>
                        <span key={flag}><code>{flag}</code> <InfoTip>{help[flag] ?? t('The engine does not describe '
                            + 'this flag (or its --help could not be read).')}</InfoTip></span>)}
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
function holdText(value$: Observable<ModelConfig['gpu']>): Holder<string | undefined> {
    return {
        get: () => {
            const v = value$.get();
            return v == null ? undefined : Array.isArray(v) ? v.join(',') : String(v);
        },
        set: text => value$.set(text?.trim() || undefined),
        name: 'gpu',
    };
}

/** Gets a new model configuration of `model` (none if undefined) with the machine settings of `template` (another
 *  model configuration of the same machine) but no engine program, which comes from the model; its other settings
 *  are NEW_MODEL_CONFIG's (getNewModelConfig). On a page opened from another computer, it takes only the settings
 *  that such a page may set. */
function newModelConfigFrom(template?: ModelConfig, model?: string): ModelConfig {
    const keep = ['cwd', 'lib_dirs', 'env', 'backend', 'gpu'] as const;
    const config: ModelConfig = Object.fromEntries(keep
        .filter(k => template?.[k] != null && (!server$.fromOtherComputer.peek() || isRemotelyEditable(k)))
        .map(k => [k, template![k]]));
    return { ...config, ...(model && { model }), ...getNewModelConfig() };
}

/** Checks a model configuration being edited; `check` is what the server found for it, and `originalName` the name it
 *  had (undefined if new). */
function validate(editing: Editing, check: EngineCheck | undefined, originalName?: string): ValidationIssues {
    const issues = new ValidationIssues();
    const { name, config } = editing, found = check?.model;
    if (!name)
        issues.add('name', t('Give the model configuration a name.'));
    else if (!/^[\w.-]+$/.test(name) || name.startsWith('.'))
        issues.add('name', t('Use only letters, digits, "-", "_" and ".".'));
    else if (name !== originalName && server$.configs.peek().some(e => e.name === name))
        issues.add('name', t('Another model configuration has this name.'));
    if (!config.model && typeof getArg(config.args, '--pack') !== 'string')
        issues.add('config.model', t('Choose the model\'s file or folder.'));
    else if (found && 'error' in found)
        issues.add('config.model', found.error);
    else if (found && !ENGINES.some(e => e.arch === found.arch))
        issues.add('config.model', t('This is a "{arch}" model, which Strataq does not run.', { arch: found.arch }));
    else if (found?.unsupportedTypes)
        issues.add('config.model', describeUnsupportedTypes(found.unsupportedTypes));
    else if (!config.model && check?.packArch === null)
        issues.add('config.model', t('Choose the model file or folder so Strataq can find its model family.'),
            'warning');
    const context = Number(getArg(config.args, '--max-context'));
    if (!(context >= 256))
        issues.add('--max-context', t('Set the context size (256 tokens or more).'));
    for (const s of SETTINGS.filter(s => s.kind === 'int-list')) {
        const value = getArg(config.args, s.flag);
        if (value !== undefined && !isIntList(value))
            issues.add(s.flag, t('Give whole numbers, separated by commas.'));

    }
    return issues;
}

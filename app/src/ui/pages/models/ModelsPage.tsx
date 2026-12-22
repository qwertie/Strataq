import { observable } from '@legendapp/state';
import { observer } from '@legendapp/state/react';
import { useEffect } from 'react';

import { getEngine } from '../../../base/engines.ts';
import { formatInt } from '../../../base/format.ts';
import { getArg, type ModelConfig, type ModelConfigEntry } from '../../../base/model-configs.ts';
import { findSizedModel, MODEL_NAMES } from '../../../base/model-sizes.ts';
import { askToConfirm } from '../../common/Dialog.tsx';
import { Button } from '../../common/fields.tsx';
import { Icon } from '../../common/Icon.tsx';
import { EmptyState, FlexColumn, FlexRow, PageColumn } from '../../common/layout.tsx';
import { ProgressBar } from '../../common/ProgressBar.tsx';
import { Tabs } from '../../common/Tabs.tsx';
import { describeActivity } from '../../data/engine-activity.ts';
import { cancelLoad, switchModel } from '../../data/model-actions.ts';
import { getShownPage, page$ } from '../../data/navigation.ts';
import { callApi, refreshModelConfigs, server$, useFinishedDownloads } from '../../data/server.ts';
import { sumSpeeds } from '../../data/speed-figures.ts';
import { t } from '../../i18n.ts';
import { ErrorBox } from '../../parts/ErrorBox.tsx';
import { GetModels } from './GetModels.tsx';
import { ModelConfigEditor } from './ModelConfigEditor.tsx';

/** The editor dialog's state while it is open: which model configuration it edits, or a template for a new one and the
 *  model file it names. */
const editor$ = observable<{ original?: ModelConfigEntry; template?: ModelConfig; model?: string } | undefined>();
/** The last failure of an action on this page. */
const error$ = observable<Error | undefined>();

/** The Models page: the models that are set up, each with the buttons to load, edit and delete it, and on its second
 *  tab the models to download. */
export const ModelsPage = observer(function ModelsPage() {
    const configs = server$.configs.get(), unconfigured = server$.unconfiguredModels.get();
    const hasReadList = !!server$.userDataFolder.get();   // (which comes with the list)
    const isGetting = getShownPage() === 'get-models';
    const finishedDownloads = useFinishedDownloads();
    useEffect(() => () => editor$.set(undefined), []);
    useEffect(() => void run(refreshModelConfigs), [finishedDownloads]);
    const editor = editor$.get();
    return (
        <PageColumn title={t('Models')} actions={!isGetting && <Button onClick={() => startModelConfig()}>
            <Icon name="add" size={16}/>{t('Add a model file…')}</Button>}>
            <Tabs selected={{ get: () => (isGetting ? 'get-models' : 'models'), set: key => page$.set(key) }}
                tabs={[['models', t('My models')], ['get-models', t('Get models')]] as const}/>
            <ErrorBox error={error$.get() ?? server$.status.modelError.get()}/>
            {isGetting ? <GetModels onSetUp={startModelConfig}/>
                : <FlexColumn gap={10}>
                    {configs.map(entry => <ModelCard key={entry.name} entry={entry}/>)}
                    {unconfigured.map(file => <UnconfiguredModelCard key={file} file={file}/>)}
                    {hasReadList && !configs.length && !unconfigured.length &&
                        <EmptyState action={<Button variant="primary" onClick={() => page$.set('get-models')}>
                            {t('Get a model')}</Button>}>
                            {t('No models yet. Download one, or add a model file you have.')}</EmptyState>}
                </FlexColumn>}
            {editor && <ModelConfigEditor original={editor.original} template={editor.template} model={editor.model}
                onClose={() => editor$.set(undefined)}/>}
        </PageColumn>);
});

/** A model that is set up: what it is, whether it is loaded and how far its load is, and its buttons. */
const ModelCard = observer(function ModelCard({ entry }: { entry: ModelConfigEntry }) {
    const status = server$.status.get();
    const isLoading = status?.loading === entry.name, isLoaded = !isLoading && status?.model?.config === entry.name;
    const model = findSizedModel(entry.config), context = Number(getArg(entry.config.args, '--max-context'));
    const file = entry.config.model ?? getArg(entry.config.args, '--native') ?? getArg(entry.config.args, '--pack');
    const activity = isLoading ? describeActivity(status, true, sumSpeeds([])) : undefined;
    return (
        <article className={`model-card${isLoaded || isLoading ? ' is-current' : ''}`}>
            <div className="model-card-text">
                <FlexRow align="center" wrap>
                    <h2>{entry.name}</h2>
                    {isLoaded && <span className="pill pill-ok">{t('Loaded')}</span>}
                </FlexRow>
                {entry.error ? <span className="issue-error">{entry.error}</span>
                    : <span className="muted">
                        {model ? MODEL_NAMES[model] : getEngine(entry.config).model}
                        {context > 0 && ` · ${t('{n} tokens of context', { n: formatInt(context) })}`}
                    </span>}
                <span className="muted small file-name" title={typeof file === 'string' ? file : undefined}>
                    {getFileName(file)}</span>
                {activity && <FlexColumn gap={4}><span>{activity.text}</span>
                    <ProgressBar fraction={activity.fraction} label={activity.text}/></FlexColumn>}
            </div>
            <FlexRow align="center">
                <Button className="icon-button" title={t('Edit')} onClick={() => editor$.set({ original: entry })}>
                    <Icon name="edit"/></Button>
                <Button className="icon-button" title={t('Copy to a new configuration')}
                    onClick={() => editor$.set({ template: entry.config, model: entry.config.model })}>
                    <Icon name="copy"/></Button>
                <Button className="icon-button" title={t('Delete')} disabled={isLoaded || isLoading}
                    onClick={() => void remove(entry)}><Icon name="delete"/></Button>
                {isLoading ? <Button disabled={status.isCancelling} onClick={() => void cancelLoad()}>
                    {t('Cancel')}</Button>
                    : isLoaded ? <Button onClick={() => void switchModel(undefined)}>{t('Unload')}</Button>
                    : <Button variant="primary" disabled={!!status?.loading || !!entry.error}
                        onClick={() => void switchModel(entry.name)}>{t('Load')}</Button>}
            </FlexRow>
        </article>);
});

/** A downloaded model that no model configuration names yet. */
function UnconfiguredModelCard({ file }: { file: string }) {
    return (
        <article className="model-card">
            <div className="model-card-text">
                <h2>{getFileName(file)}</h2>
                <span className="muted">{t('Downloaded. Choose its settings once, and it is ready to load.')}</span>
            </div>
            <Button variant="primary" onClick={() => startModelConfig(file)}>{t('Set up')}</Button>
        </article>);
}

/** Opens the editor of a new model configuration of the model file `model`, if given, with the machine settings of the
 *  first model configuration. */
function startModelConfig(model?: string) {
    editor$.set({ template: server$.configs.peek()[0]?.config, model });
    page$.set('models');
}

async function remove(entry: ModelConfigEntry) {
    if (await askToConfirm({ title: t('Delete model configuration'), confirmLabel: t('Delete'), danger: true,
        message: t('Permanently delete the model configuration {name}? Its file {file} is removed; the '
            + 'model\'s own files are not touched.', { name: entry.name, file: entry.file },
            'models.delete-question') }))
        await run(async () => {
            await callApi('DELETE', `/api/model-configs/${encodeURIComponent(entry.name)}`);
            await refreshModelConfigs();
        });
}

/** Runs an action of the page and shows its failure, if it fails. */
async function run(action: () => Promise<unknown>) {
    error$.set(undefined);
    await action().catch(e => error$.set(e as Error));
}

function getFileName(path: string | true | undefined) {
    return typeof path === 'string' ? path.split(/[\\/]/).filter(Boolean).at(-1) ?? path : '–';
}

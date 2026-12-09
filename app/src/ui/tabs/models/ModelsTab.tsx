import { observable } from '@legendapp/state';
import { observer } from '@legendapp/state/react';
import { useWatched, WatchableSet, type DataTableColumn } from 'datatable-tree';
import { useEffect, useState } from 'react';

import { getEngine } from '../../../base/engines.ts';
import { formatInt } from '../../../base/format.ts';
import { translateLoadStep } from '../../../base/load-steps.ts';
import { findSizedModel, MODEL_NAMES } from '../../../base/model-sizes.ts';
import { getArg, type ModelConfig, type ModelConfigEntry } from '../../../base/model-configs.ts';
import { askToConfirm } from '../../common/Dialog.tsx';
import { Button } from '../../common/fields.tsx';
import { FlexColumn, FlexRow, Section } from '../../common/layout.tsx';
import { Table } from '../../common/Table.tsx';
import { callApi, refreshModelConfigs, server$, useFinishedDownloads } from '../../data/server.ts';
import { t } from '../../i18n.ts';
import { ConnectSection } from './ConnectSection.tsx';
import { ModelConfigEditor } from './ModelConfigEditor.tsx';

/** The editor dialog's state: which model configuration it edits, or a template for a new one and the model file it
 *  names. */
type EditorState = { original?: ModelConfigEntry; template?: ModelConfig; model?: string };

/** A row of the models table: a model configuration, or a downloaded model that none names (`unconfigured`), whose
 *  row has only its model file. */
type ModelRow = ModelConfigEntry & { unconfigured?: boolean };

/** The editor dialog's state while it is open, which the Download tab sets too (startModelConfig). */
const editor$ = observable<EditorState | undefined>(undefined);

/** Opens the Models tab with the editor of a new model configuration of the model file `model`, if given, whose
 *  settings start as those of `template` (default: the first model configuration's). */
export function startModelConfig(model?: string,
    template: ModelConfig | undefined = server$.configs.peek()[0]?.config) {
    editor$.set({ template, model });
    window.location.hash = 'models';
}

/** The Models tab: the model configurations (model and settings files) and the downloaded models that none names,
 *  buttons to add, edit, delete and load them, and how to connect apps to the loaded model. */
export const ModelsTab = observer(function ModelsTab() {
    const configs = server$.configs.get();
    const rows: ModelRow[] = [...configs, ...server$.unconfiguredModels.get().map(file =>
        ({ name: '', file, config: { model: file }, unconfigured: true }))];
    const status = server$.status.get();
    const [selection] = useState(() => new WatchableSet<string>());
    useWatched(selection);
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    useEffect(() => () => editor$.set(undefined), []);
    const finishedDownloads = useFinishedDownloads();
    useEffect(() => {
        setError('');
        refreshModelConfigs().catch(e => setError((e as Error).message));
    }, [finishedDownloads]);
    // Select the loaded model configuration when the tab opens
    useEffect(() => {
        if (!selection.size && status?.model)
            selection.add(status.model.config);
    }, [status?.model?.config]);

    const selectedRow = rows.find(e => selection.has(getRowKey(e)));
    const selected = selectedRow?.unconfigured ? undefined : selectedRow;
    const unconfiguredFile = selectedRow?.unconfigured ? selectedRow.file : undefined;
    const loaded = status?.model?.config, loading = status?.loading;
    const isSelectedLoaded = !!selected && selected.name === loaded;
    const editor = editor$.get();

    return (
        <FlexColumn gap={14} style={{ maxWidth: 1100, margin: '0 auto' }}>
            <Section title={t('Models')} info={t('Each row is a model configuration: a file (<name>.json in {folder}) '
                + 'that names a model and the settings to run it with. Select one and click Load model. A row with '
                + 'only a model is a downloaded model that no model configuration names yet: select it and click New '
                + 'model configuration.', { folder: server$.userDataFolder.get() }, 'models.help')}>
                <FlexColumn>
                    <Table<ModelRow, string> list={rows} columns={COLUMNS} selection={selection}
                        selMode="single" getSelKey={getRowKey} getKey={getRowKey} maxHeight="45vh"
                        empty={<>{t('No models set up. Click New model configuration to choose a model.')}</>}
                        itemProps={node => ({ onDoubleClick: () => node.item.unconfigured
                            ? startModelConfig(node.item.file) : edit(node.item) })}/>
                    <FlexRow align="center" wrap>
                        <Button onClick={() => startModelConfig(unconfiguredFile, (selected ?? configs[0])?.config)}>
                            {t('New model configuration')}
                        </Button>
                        <Button disabled={!selected} onClick={() => selected && edit(selected)}>{t('Edit')}</Button>
                        <Button variant="danger" disabled={!selected || isSelectedLoaded}
                            onClick={() => selected && remove(selected)}>{t('Delete')}</Button>
                        <div style={{ flex: 1 }}/>
                        {loading ? <span className="muted">{t('Loading {name}…', { name: loading })}
                            {' '}{status?.loadingStep ? translateLoadStep(status.loadingStep)
                                : t('(this can take minutes)')}</span>
                            : status?.model?.engineStatus
                                && <span className="muted">{translateLoadStep(status.model.engineStatus)}</span>}
                        <Button variant="primary" disabled={!selected || busy || !!loading}
                            onClick={() => run(isSelectedLoaded ? () => callApi('POST', '/api/unload')
                                : () => callApi('POST',
                                    `/api/model-configs/${encodeURIComponent(selected!.name)}/load`))}>
                            {isSelectedLoaded ? t('Unload model') : t('Load model')}
                        </Button>
                    </FlexRow>
                    {(error || status?.modelError) &&
                        <div className="error-box">{error || status?.modelError}</div>}
                </FlexColumn>
            </Section>
            <ConnectSection/>
            {editor && <ModelConfigEditor original={editor.original} template={editor.template} model={editor.model}
                onClose={() => editor$.set(undefined)}/>}
        </FlexColumn>);

    function edit(entry: ModelConfigEntry) {
        editor$.set({ original: entry });
    }

    async function remove(entry: ModelConfigEntry) {
        if (await askToConfirm({ title: t('Delete model configuration'), confirmLabel: t('Delete'), danger: true,
            message: t('Permanently delete the model configuration {name}? Its file {file} is removed; the '
                + 'model\'s own files are not touched.', { name: entry.name, file: entry.file },
                'models.delete-question') }))
            await run(() => callApi('DELETE', `/api/model-configs/${encodeURIComponent(entry.name)}`));
    }

    async function run(action: () => Promise<unknown>) {
        setBusy(true);
        setError('');
        try {
            await action();
        } catch (e) {
            setError((e as Error).message);
        } finally {
            setBusy(false);
            await refreshModelConfigs().catch(() => {});
        }
    }
});

/** Columns of the models table; a downloaded model's row that no model configuration names shows only its model. */
const COLUMNS: DataTableColumn<ModelRow>[] = [
    { name: 'name', heading: t('Name'), width: 180 },
    {
        name: 'model', heading: t('Model'), width: 330,
        getValue: e => e.error
            ? `⚠ ${e.error}`
            : getFileName(e.config.model ?? getArg(e.config.args, '--native') ?? getArg(e.config.args, '--pack')),
    },
    {
        name: 'family', heading: t('Family'), width: 110,
        getValue: e => {
            if (e.unconfigured)
                return '';
            const model = findSizedModel(e.config);
            return model ? MODEL_NAMES[model] : getEngine(e.config).model;
        },
    },
    {
        name: 'context', heading: t('Max context'), width: 110,
        getValue: e => Number(getArg(e.config.args, '--max-context')) || undefined,
        renderCell: (node, props) => (node.item.unconfigured ? '' : formatInt(props.value as number | undefined)),
    },
    {
        name: 'state', heading: t('State'), width: 110, noSort: true,
        getValue: e => {
            const status = server$.status.get();
            return status?.model?.config === e.name ? `● ${t('Loaded')}`
                : status?.loading === e.name ? `… ${t('Loading')}` : '';
        },
    },
];

/** Gets what identifies a row of the models table: a model configuration's name, or a downloaded model's file. */
function getRowKey(row: ModelRow) {
    return row.unconfigured ? row.file : row.name;
}

function getFileName(path: string | true | undefined) {
    return typeof path === 'string' ? path.split(/[\\/]/).filter(Boolean).at(-1) ?? path : '–';
}

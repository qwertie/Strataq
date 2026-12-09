import { observer, useObservable } from '@legendapp/state/react';
import { useWatched, WatchableSet, type DataTableColumn } from 'datatable-tree';
import { useEffect, useState } from 'react';

import { getEngine } from '../../../base/engines.ts';
import { formatInt } from '../../../base/format.ts';
import { findSizedModel, MODEL_NAMES } from '../../../base/model-sizes.ts';
import { getArg, type ModelConfigEntry } from '../../../base/model-configs.ts';
import { askToConfirm } from '../../common/Dialog.tsx';
import { Button } from '../../common/fields.tsx';
import { FlexColumn, FlexRow, Section } from '../../common/layout.tsx';
import { Table } from '../../common/Table.tsx';
import { callApi, refreshModelConfigs, server$ } from '../../data/server.ts';
import { t } from '../../i18n.ts';
import { ConnectSection } from './ConnectSection.tsx';
import { DownloadsSection } from './DownloadsSection.tsx';
import { ModelConfigEditor } from './ModelConfigEditor.tsx';

/** The editor dialog's state: which model configuration it edits, or a template for a new one and the model file it
 *  names. */
type EditorState = { original?: ModelConfigEntry; template?: ModelConfigEntry['config']; model?: string };

/** The Models tab: the model configurations (model and settings files), buttons to add, edit, delete and load them,
 *  the models Strataq can download, and how to connect apps to the loaded model. */
export const ModelsTab = observer(function ModelsTab() {
    const configs = server$.configs.get();
    const status = server$.status.get();
    const [selection] = useState(() => new WatchableSet<string>());
    useWatched(selection);
    const editor$ = useObservable<EditorState | undefined>(undefined);
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    useEffect(() => {
        refreshModelConfigs().catch(e => setError((e as Error).message));
    }, []);
    // Select the loaded model configuration when the tab opens
    useEffect(() => {
        if (!selection.size && status?.model)
            selection.add(status.model.config);
    }, [status?.model?.config]);

    const selected = configs.find(e => selection.has(e.name));
    const loaded = status?.model?.config, loading = status?.loading;
    const isSelectedLoaded = !!selected && selected.name === loaded;
    const editor = editor$.get();

    return (
        <FlexColumn gap={14} style={{ maxWidth: 1100, margin: '0 auto' }}>
            <Section title={t('Models')} info={t('Each row is a model configuration: a file (<name>.json in {folder}) '
                + 'that names a model and the settings to run it with. Select one and click Load model.',
            { folder: server$.userDataFolder.get() }, 'models.help')}>
                <FlexColumn>
                    <Table<ModelConfigEntry, string> list={configs} columns={COLUMNS} selection={selection}
                        selMode="single" getSelKey={e => e.name} getKey={e => e.name} maxHeight="45vh"
                        empty={<>{t('No models set up. Click New model configuration to choose a model.')}</>}
                        itemProps={node => ({ onDoubleClick: () => edit(node.item) })}/>
                    <FlexRow align="center" wrap>
                        <Button onClick={() => startModelConfig()}>
                            {t('New model configuration')}
                        </Button>
                        <Button disabled={!selected} onClick={() => selected && edit(selected)}>{t('Edit')}</Button>
                        <Button variant="danger" disabled={!selected || isSelectedLoaded}
                            onClick={() => selected && remove(selected)}>{t('Delete')}</Button>
                        <div style={{ flex: 1 }}/>
                        {loading && <span className="muted">{t('Loading {name}…', { name: loading })}
                            {' '}{status?.loadingStep ?? t('(this can take minutes)')}</span>}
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
            <DownloadsSection onMakeModelConfig={startModelConfig}/>
            <ConnectSection/>
            {editor && <ModelConfigEditor original={editor.original} template={editor.template} model={editor.model}
                onClose={() => editor$.set(undefined)}/>}
        </FlexColumn>);

    function startModelConfig(model?: string) {
        editor$.set({ template: (selected ?? configs[0])?.config, model });
    }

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

/** Columns of the model configurations table. */
const COLUMNS: DataTableColumn<ModelConfigEntry>[] = [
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
            const model = findSizedModel(e.config);
            return model ? MODEL_NAMES[model] : getEngine(e.config).model;
        },
    },
    {
        name: 'context', heading: t('Max context'), width: 110,
        getValue: e => Number(getArg(e.config.args, '--max-context')) || undefined,
        renderCell: (_, props) => formatInt(props.value as number | undefined),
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

function getFileName(path: string | true | undefined) {
    return typeof path === 'string' ? path.split(/[\\/]/).filter(Boolean).at(-1) ?? path : '–';
}

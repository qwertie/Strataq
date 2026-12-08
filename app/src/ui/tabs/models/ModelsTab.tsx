import { observer, useObservable } from '@legendapp/state/react';
import { useWatched, WatchableSet, type DataTableColumn } from 'datatable-tree';
import { useEffect, useState } from 'react';

import { getEngine } from '../../../base/engines.ts';
import { formatInt } from '../../../base/format.ts';
import { findSizedModel, MODEL_NAMES } from '../../../base/model-sizes.ts';
import { getArg, type PresetEntry } from '../../../base/presets.ts';
import { askToConfirm } from '../../common/Dialog.tsx';
import { Button } from '../../common/fields.tsx';
import { FlexColumn, FlexRow, Section } from '../../common/layout.tsx';
import { Table } from '../../common/Table.tsx';
import { callApi, refreshPresets, server$ } from '../../data/server.ts';
import { ConnectSection } from './ConnectSection.tsx';
import { DownloadsSection } from './DownloadsSection.tsx';
import { PresetEditor } from './PresetEditor.tsx';

/** The editor dialog's state: which preset it edits, or a template for a new one and the model file it names. */
type EditorState = { original?: PresetEntry; template?: PresetEntry['preset']; model?: string };

/** The Models tab: the presets (model and settings files), buttons to add, edit, delete and load them, the models
 *  Strataq can download, and how to connect apps to the loaded model. */
export const ModelsTab = observer(function ModelsTab() {
    const presets = server$.presets.get();
    const status = server$.status.get();
    const [selection] = useState(() => new WatchableSet<string>());
    useWatched(selection);
    const editor$ = useObservable<EditorState | undefined>(undefined);
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    useEffect(() => {
        refreshPresets().catch(e => setError((e as Error).message));
    }, []);
    // Select the loaded preset when the tab opens
    useEffect(() => {
        if (!selection.size && status?.model)
            selection.add(status.model.preset);
    }, [status?.model?.preset]);

    const selected = presets.find(e => selection.has(e.name));
    const loaded = status?.model?.preset, loading = status?.loading;
    const isSelectedLoaded = !!selected && selected.name === loaded;
    const editor = editor$.get();

    return (
        <FlexColumn gap={14} style={{ maxWidth: 1100, margin: '0 auto' }}>
            <Section title="Models" info={<>Each row is a preset: a file (<code>strata-&lt;name&gt;.json</code> in{' '}
                <code>{server$.presetsFolder.get()}</code>) that names a model and the settings to run it with.
                Select one and click <b>Load model</b>.</>}>
                <FlexColumn>
                    <Table<PresetEntry, string> list={presets} columns={COLUMNS} selection={selection} selMode="single"
                        getSelKey={e => e.name} getKey={e => e.name} maxHeight="45vh"
                        empty={<>No models set up. Click
                            <b> New model preset</b> to choose a model.</>}
                        itemProps={node => ({ onDoubleClick: () => edit(node.item) })}/>
                    <FlexRow align="center" wrap>
                        <Button onClick={() => startPreset()}>
                            New model preset
                        </Button>
                        <Button disabled={!selected} onClick={() => selected && edit(selected)}>Edit</Button>
                        <Button variant="danger" disabled={!selected || isSelectedLoaded}
                            onClick={() => selected && remove(selected)}>Delete</Button>
                        <div style={{ flex: 1 }}/>
                        {loading && <span className="muted">Loading {loading}…
                            {' '}{status?.loadingStep ?? '(this can take minutes)'}</span>}
                        <Button variant="primary" disabled={!selected || busy || !!loading}
                            onClick={() => run(isSelectedLoaded ? () => callApi('POST', '/api/unload')
                                : () => callApi('POST', `/api/presets/${encodeURIComponent(selected!.name)}/load`))}>
                            {isSelectedLoaded ? 'Unload model' : 'Load model'}
                        </Button>
                    </FlexRow>
                    {(error || status?.modelError) &&
                        <div className="error-box">{error || status?.modelError}</div>}
                </FlexColumn>
            </Section>
            <DownloadsSection onMakePreset={startPreset}/>
            <ConnectSection/>
            {editor && <PresetEditor original={editor.original} template={editor.template} model={editor.model}
                onClose={() => editor$.set(undefined)}/>}
        </FlexColumn>);

    function startPreset(model?: string) {
        editor$.set({ template: (selected ?? presets[0])?.preset, model });
    }

    function edit(entry: PresetEntry) {
        editor$.set({ original: entry });
    }

    async function remove(entry: PresetEntry) {
        if (await askToConfirm({ title: 'Delete preset', confirmLabel: 'Delete', danger: true,
            message: <>Permanently delete the preset <b>{entry.name}</b>? Its file <code>{entry.file}</code> is
                removed; the model's own files are not touched.</> }))
            await run(() => callApi('DELETE', `/api/presets/${encodeURIComponent(entry.name)}`));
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
            await refreshPresets().catch(() => {});
        }
    }
});

/** Columns of the presets table. */
const COLUMNS: DataTableColumn<PresetEntry>[] = [
    { name: 'name', heading: 'Name', width: 180 },
    {
        name: 'model', heading: 'Model', width: 330,
        getValue: e => e.error
            ? `⚠ ${e.error}`
            : getFileName(e.preset.model ?? getArg(e.preset.args, '--native') ?? getArg(e.preset.args, '--pack')),
    },
    {
        name: 'family', heading: 'Family', width: 110,
        getValue: e => {
            const model = findSizedModel(e.preset);
            return model ? MODEL_NAMES[model] : getEngine(e.preset).model;
        },
    },
    {
        name: 'context', heading: 'Max context', width: 110,
        getValue: e => Number(getArg(e.preset.args, '--max-context')) || undefined,
        renderCell: (_, props) => formatInt(props.value as number | undefined),
    },
    {
        name: 'state', heading: 'State', width: 110, noSort: true,
        getValue: e => {
            const status = server$.status.get();
            return status?.model?.preset === e.name ? '● Loaded' : status?.loading === e.name ? '… Loading' : '';
        },
    },
];

function getFileName(path: string | true | undefined) {
    return typeof path === 'string' ? path.split(/[\\/]/).filter(Boolean).at(-1) ?? path : '–';
}

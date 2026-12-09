import { observer, useObservable } from '@legendapp/state/react';
import { useWatched, WatchableSet, type DataTableColumn } from 'datatable-tree';
import { useEffect, useMemo, useState } from 'react';

import {
    getAddonSize, type DownloadAddon, type DownloadFamily, type DownloadPack, type DownloadRequest,
    type DownloadsOverview
} from '../../../base/downloads.ts';
import { formatBytes } from '../../../base/format.ts';
import { Button, Checkbox, Select } from '../../common/fields.tsx';
import { holdWithDefault } from '../../common/holders.ts';
import { FlexColumn, FlexRow, Section } from '../../common/layout.tsx';
import { Table } from '../../common/Table.tsx';
import { callApi, usePolling } from '../../data/server.ts';
import { t } from '../../i18n.ts';
import { PathField } from '../../parts/PathField.tsx';
import { DownloadList, RUNNING_STATUSES, type CallDownloadsApi } from './DownloadList.tsx';

/** The Models tab's section that downloads models: a chooser of a model's pack and add-ons, and the server's
 *  downloads. `onMakeModelConfig` opens the editor to configure a downloaded model file. */
export function DownloadsSection(p: { onMakeModelConfig(modelFile: string): void }) {
    const [overview, setOverview] = useState<DownloadsOverview>();
    const [loadError, setLoadError] = useState('');
    const [actionError, setActionError] = useState('');
    const isRunning = overview?.downloads.some(d => RUNNING_STATUSES.includes(d.status)) ?? false;
    usePolling(() => call(setLoadError, 'GET', '/api/downloads'), isRunning ? 1000 : 10_000, [isRunning]);
    const act: CallDownloadsApi = (method, url, body) => call(setActionError, method, url, body);
    const error = actionError || loadError;

    return (
        <Section title={t('Download a model')} info={t('Strataq downloads a model\'s files from Hugging Face, one '
            + 'download at a time. Downloads go on after Strataq restarts, and when the connection drops they wait and '
            + 'try again by themselves. A downloaded model runs once a model configuration names it: click Make a '
            + 'model configuration when it has finished.', 'downloads.help')}>
            <FlexColumn gap={12}>
                {overview && (overview.catalog.families.length
                    ? <DownloadChooser overview={overview}
                        onDownload={request => act('POST', '/api/downloads', request)}/>
                    : <span className="muted">{t('Strataq lists no models to download.')}</span>)}
                {!!overview?.downloads.length &&
                    <DownloadList downloads={overview.downloads} act={act} onMakeModelConfig={p.onMakeModelConfig}/>}
                {error && <div className="error-box">{error}</div>}
            </FlexColumn>
        </Section>);

    /** Calls a downloads route, which answers with the new overview; a failure goes to `setFailure`. */
    async function call(setFailure: (message: string) => void, method: string, url: string, body?: unknown) {
        try {
            setOverview(await callApi<DownloadsOverview>(method, url, body));
            setFailure('');
        } catch (e) {
            setFailure((e as Error).message);
        }
    }
}

/** Chooses what to download: a model family, one of its packs, its add-ons and the models folder. */
const DownloadChooser = observer(function DownloadChooser(p: {
    overview: DownloadsOverview;
    onDownload(request: DownloadRequest): Promise<void>;
}) {
    const { catalog: { families }, modelsFolder, ramGB } = p.overview;
    const form$ = useObservable({
        family: undefined as string | undefined,
        folder: modelsFolder as string | undefined,
        addons: {} as Partial<Record<DownloadAddon['kind'], boolean>>,
    });
    const [selection] = useState(() => new WatchableSet<string>());
    useWatched(selection);
    const [busy, setBusy] = useState(false);
    const family = families.find(f => f.id === form$.family.get()) ?? families[0];
    const recommended = findRecommendedPack(family, ramGB);
    const columns = useMemo(() => getPackColumns(ramGB, recommended?.id), [ramGB, recommended?.id]);
    useEffect(() => {
        selection.clear();
        if (recommended)
            selection.add(recommended.id);
    }, [family.id]);
    const pack = family.packs.find(x => selection.has(x.id));
    const holdAddon = (addon: DownloadAddon) => holdWithDefault(form$.addons[addon.kind], true);

    return (
        <FlexColumn gap={10}>
            <FlexRow align="flex-end" wrap gap={14}>
                <Select label={t('Model')} value={holdWithDefault(form$.family, families[0].id)}
                    choices={families.map(f => [f.id, f.title] as const)}/>
                <span className="muted" style={{ flex: 1, minWidth: 240 }}>{family.about}</span>
            </FlexRow>
            <span>{t('Choose a pack: a version of the model\'s files. This PC has {n} GB of RAM.',
                { n: Math.round(ramGB) })}</span>
            <Table<DownloadPack, string> list={family.packs} columns={columns} selection={selection}
                selMode="single" getSelKey={x => x.id} getKey={x => x.id} maxHeight="40vh"/>
            {family.addons.length > 0 && <FlexColumn gap={4}>
                <span className="field-label">
                    {t('Add-ons (the model configuration editor can also download them later)')}</span>
                {family.addons.map(a => <Checkbox key={a.kind} value={holdAddon(a)} info={a.about}
                    label={`${a.title} (${formatBytes(getAddonSize(a))})`}/>)}
            </FlexColumn>}
            <PathField label={t('Models folder')} kind="folder" value={form$.folder} placeholder={modelsFolder}
                info={t('The model goes in its own folder inside this one: {folder}.',
                    { folder: `${family.id}/<pack>` })}/>
            <FlexRow align="center">
                <Button variant="primary" disabled={!pack || busy} onClick={download}>{t('Download')}</Button>
                {!pack && <span className="muted">{t('Choose a pack in the table.')}</span>}
            </FlexRow>
        </FlexColumn>);

    async function download() {
        setBusy(true);
        await p.onDownload({ family: family.id, pack: pack!.id, folder: form$.folder.peek(),
            addons: family.addons.filter(a => holdAddon(a).get()).map(a => a.kind) });
        setBusy(false);
    }
});

/** Finds the pack to recommend for a computer with `ramGB` of RAM: the first whose memory is known to fit in it.
 *  The catalog lists packs in the order of recommendation: ISTA-DASLab's, then Unsloth's, then Gyro's, then
 *  others'. */
function findRecommendedPack(family: DownloadFamily, ramGB: number): DownloadPack | undefined {
    return family.packs.find(x => x.memoryGB != null && x.memoryGB <= ramGB);
}

/** Gets the columns of the packs table, which marks the pack `recommendedId` and compares each pack's memory with
 *  the computer's `ramGB`. */
function getPackColumns(ramGB: number, recommendedId?: string): DataTableColumn<DownloadPack>[] {
    return [
        { name: 'maker', heading: t('Maker'), width: 110 },
        { name: 'id', heading: t('Pack'), width: 90 },
        {
            name: 'about', heading: t('About'), width: 190,
            getValue: x => [x.id === recommendedId && `★ ${t('Recommended')}`, x.about].filter(Boolean).join(' · '),
        },
        {
            name: 'memoryGB', heading: t('Memory'), width: 80,
            renderCell: (_, props) => (props.value == null ? t('unknown') : `${props.value} GB`),
        },
        {
            name: 'size', heading: t('Download'), width: 90,
            getValue: x => x.files.reduce((sum, f) => sum + f.size, 0),
            renderCell: (_, props) => formatBytes(props.value as number),
        },
        {
            name: 'fit', heading: t('On this PC'), width: 420, noSort: true,
            getValue: x => (x.memoryGB == null ? '' : x.memoryGB <= ramGB ? t('fits in this PC\'s RAM')
                : t('more than this PC\'s {n} GB of RAM: needs graphics memory too, or runs slower from the SSD',
                    { n: Math.round(ramGB) }, 'downloads.too-big')),
        },
    ];
}

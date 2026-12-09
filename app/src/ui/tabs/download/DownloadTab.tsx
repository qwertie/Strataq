import { observer, useObservable } from '@legendapp/state/react';
import { useWatched, WatchableSet, type DataTableColumn } from 'datatable-tree';
import { useEffect, useMemo, useState } from 'react';

import {
    findRecommendedPack, getAddonSize, getPackFit, type DownloadAddon, type DownloadPack, type DownloadRequest,
    type DownloadsOverview, type PackFit
} from '../../../base/downloads.ts';
import { formatBytes } from '../../../base/format.ts';
import { Button, Checkbox, Select } from '../../common/fields.tsx';
import { holdWithDefault } from '../../common/holders.ts';
import { InfoTip } from '../../common/InfoTip.tsx';
import { FlexColumn, FlexRow, Section } from '../../common/layout.tsx';
import { Table } from '../../common/Table.tsx';
import { callApi, useFinishedDownloads, usePolling } from '../../data/server.ts';
import { t } from '../../i18n.ts';
import { ErrorBox } from '../../parts/ErrorBox.tsx';
import { EngineSetupNotice, refreshEngineSetup } from '../../parts/offer-engine-downloads.tsx';
import { PathField } from '../../parts/PathField.tsx';
import { startModelConfig } from '../models/ModelsTab.tsx';
import { DownloadList, RUNNING_STATUSES, type CallDownloadsApi } from './DownloadList.tsx';

/** The Download tab: a chooser of a model's pack and add-ons, and the server's downloads with their progress and
 *  folders. A finished model's button opens the Models tab's editor to configure it. Above them, a notice says if
 *  the computer lacks an engine and none can be downloaded. */
export function DownloadTab() {
    const [overview, setOverview] = useState<DownloadsOverview>();
    const [loadError, setLoadError] = useState('');
    const [actionError, setActionError] = useState('');
    const isRunning = overview?.downloads.some(d => RUNNING_STATUSES.includes(d.status)) ?? false;
    usePolling(() => call(setLoadError, 'GET', '/api/downloads'), isRunning ? 1000 : 10_000, [isRunning]);
    const act: CallDownloadsApi = (method, url, body) => call(setActionError, method, url, body);
    const error = actionError || loadError;
    const finishedDownloads = useFinishedDownloads();
    useEffect(() => { void refreshEngineSetup(); }, [finishedDownloads]);

    return (
        <FlexColumn gap={14} style={{ maxWidth: 1100, margin: '0 auto' }}>
            <EngineSetupNotice/>
            <Section title={t('Download a model')} info={t('Strataq downloads a model\'s files from Hugging Face, one '
                + 'download at a time. Downloads go on after Strataq restarts, and when the connection drops they wait '
                + 'and try again by themselves. A downloaded model runs once a model configuration names it: click '
                + 'Make a model configuration when it has finished, or select the model on the Models tab.',
            'downloads.help')}>
                <FlexColumn gap={12}>
                    {overview && (overview.catalog.families.length
                        ? <DownloadChooser overview={overview}
                            onDownload={request => act('POST', '/api/downloads', request)}/>
                        : <span className="muted">{t('Strataq lists no models to download.')}</span>)}
                    <ErrorBox error={error}/>
                </FlexColumn>
            </Section>
            {!!overview?.downloads.length && <Section title={t('Downloads')}>
                <DownloadList downloads={overview.downloads} act={act} onMakeModelConfig={startModelConfig}/>
            </Section>}
        </FlexColumn>);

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

/** What the On this PC column says for each fit of a pack. */
const FIT_WORDS: Record<PackFit, string> = {
    'fits': t('fits in this PC\'s memory, with room to spare'),
    'tight': t('fits, but leaves little memory for other programs'),
    'too-big': t('more than this PC\'s memory: it runs, but reads some experts from the SSD, which is slower',
        'downloads.too-big'),
};

/** Chooses what to download: the models folder, a model family, one of its packs and its add-ons. No family is
 *  chosen at first, so that the reader notices the choice; until one is, the rest is hidden. */
const DownloadChooser = observer(function DownloadChooser(p: {
    overview: DownloadsOverview;
    onDownload(request: DownloadRequest): Promise<void>;
}) {
    const { catalog: { families }, modelsFolder, ramGB, graphicsGB } = p.overview;
    const memoryGB = ramGB + graphicsGB;
    const form$ = useObservable({
        family: undefined as string | undefined,
        folder: modelsFolder as string | undefined,
        addons: {} as Partial<Record<DownloadAddon['kind'], boolean>>,
    });
    const [selection] = useState(() => new WatchableSet<string>());
    useWatched(selection);
    const [busy, setBusy] = useState(false);
    const family = families.find(f => f.id === form$.family.get());
    const recommended = family && findRecommendedPack(family, memoryGB);
    const columns = useMemo(() => getPackColumns(memoryGB, recommended?.id), [memoryGB, recommended?.id]);
    useEffect(() => {
        selection.clear();
        if (recommended)
            selection.add(recommended.id);
    }, [family?.id]);
    const folderField = <PathField label={t('Models folder')} kind="folder" value={form$.folder}
        placeholder={modelsFolder}
        info={t('Each model goes in its own folder inside this one: {folder}.', { folder: '<model>/<pack>' })}/>;
    const modelField = <Select label={t('Model')} value={form$.family} emptyLabel={t('(choose a model)')}
        choices={families.map(f => [f.id, f.title] as const)}/>;
    if (!family)
        return <FlexColumn gap={10}>{folderField}{modelField}</FlexColumn>;
    const pack = family.packs.find(x => selection.has(x.id));
    const holdAddon = (addon: DownloadAddon) => holdWithDefault(form$.addons[addon.kind], true);
    const familyFolder = joinPath(form$.folder.get() || modelsFolder, family.id);

    return (
        <FlexColumn gap={10}>
            {folderField}
            <FlexRow align="flex-end" wrap gap={14}>
                {modelField}
                <span className="muted" style={{ flex: 1, minWidth: 240 }}>{family.about}</span>
            </FlexRow>
            <span>{graphicsGB
                ? t('Choose a pack: a version of the model\'s files. This PC has {ram} GB of RAM and {graphics} GB of '
                    + 'graphics memory, {all} GB in all.', { ram: Math.round(ramGB), graphics: Math.round(graphicsGB),
                    all: Math.round(memoryGB) }, 'downloads.choose-pack')
                : t('Choose a pack: a version of the model\'s files. This PC has {ram} GB of RAM (Strataq found no '
                    + 'graphics memory).', { ram: Math.round(ramGB) }, 'downloads.choose-pack-no-graphics')}</span>
            <Table<DownloadPack, string> list={family.packs} columns={columns} selection={selection}
                selMode="single" getSelKey={x => x.id} getKey={x => x.id} maxHeight="40vh"/>
            {family.addons.length > 0 && <FlexColumn gap={4}>
                <span className="field-label">
                    {t('Add-ons (the model configuration editor can also download them later)')}</span>
                {family.addons.map(a => <Checkbox key={a.kind} value={holdAddon(a)}
                    info={<>{a.about}{a.conversion && <p>{a.conversion.about}</p>}</>}
                    label={a.conversion
                        ? t('{name} ({size} download, {installed} installed)', { name: a.title,
                            size: formatBytes(getAddonSize(a)), installed: formatBytes(a.conversion.size) })
                        : `${a.title} (${formatBytes(getAddonSize(a))})`}/>)}
            </FlexColumn>}
            <span className="muted">{t('The pack goes in {pack}, and the add-ons in {addons}, where every pack finds '
                + 'them.', { pack: joinPath(familyFolder, pack?.id ?? '<pack>'),
                addons: joinPath(familyFolder, `${family.id}-shared`) }, 'downloads.folders')}</span>
            <FlexRow align="center">
                <Button variant="primary" disabled={!pack || busy} onClick={download}>{t('Download')}</Button>
                {!pack && <span className="muted">{t('Choose a pack in the table.')}</span>}
            </FlexRow>
        </FlexColumn>);

    async function download() {
        setBusy(true);
        await p.onDownload({ family: family!.id, pack: pack!.id, folder: form$.folder.peek(),
            addons: family!.addons.filter(a => holdAddon(a).get()).map(a => a.kind) });
        setBusy(false);
    }
});

/** Gets the columns of the packs table, which marks the pack `recommendedId` and compares each pack's memory with
 *  the computer's `memoryGB` (RAM and graphics memory together). */
function getPackColumns(memoryGB: number, recommendedId?: string): DataTableColumn<DownloadPack>[] {
    return [
        { name: 'maker', heading: t('Maker'), width: 110 },
        { name: 'id', heading: t('Pack'), width: 110 },
        {
            name: 'about', heading: t('About'), width: 190,
            getValue: x => [x.id === recommendedId && `★ ${t('Recommended')}`, x.about].filter(Boolean).join(' · '),
        },
        {
            name: 'memoryGB', width: 90,
            heading: <>{t('Memory')} <InfoTip>{t('The memory the model\'s weights take when all of them are in RAM '
                + 'and graphics memory, added together. On a PC whose graphics share the RAM (such as a Ryzen AI '
                + 'Max), that is one pool, counted once. Left out is the large table that the engine reads from the '
                + 'SSD (Qwen3.8\'s per-layer table, DeepSeek\'s Engram). Conversations and other programs need some '
                + 'memory too. With less memory the model still runs, but reads some experts from the SSD, which is '
                + 'slower.', 'downloads.memory-help')}</InfoTip></>,
            renderCell: (_, props) => `${(props.value as number).toFixed(1)} GB`,
        },
        {
            name: 'size', heading: t('Download'), width: 90,
            getValue: x => x.files.reduce((sum, f) => sum + f.size, 0),
            renderCell: (_, props) => formatBytes(props.value as number),
        },
        {
            name: 'fit', heading: t('On this PC'), width: 400, noSort: true,

            getValue: x => FIT_WORDS[getPackFit(x, memoryGB)],
        },
    ];
}

/** Joins a folder's path and names with the path's own separator (a Windows path's `\`, else `/`). */
function joinPath(folder: string, ...names: string[]): string {
    const separator = folder.includes('\\') ? '\\' : '/';
    return [folder.replace(/[\\/]+$/, ''), ...names].join(separator);
}

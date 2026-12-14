import { type Observable } from '@legendapp/state';
import { observer } from '@legendapp/state/react';
import { useEffect, useState } from 'react';

import { getEngine, type EngineBuildStart, type EngineCheck } from '../../../base/engines.ts';
import { type ModelConfig } from '../../../base/model-configs.ts';
import { Button } from '../../common/fields.tsx';
import { InfoTip } from '../../common/InfoTip.tsx';
import { FlexColumn, FlexRow } from '../../common/layout.tsx';
import { callApi } from '../../data/server.ts';
import { t } from '../../i18n.ts';
import { PathField } from '../../parts/PathField.tsx';

/** The model configuration editor's engine program: the newest build of the model's engine that the server found
 *  (`check`), or a program the reader chose instead. A checkout can build missing engines in a terminal window. */
export const EngineField = observer(function EngineField(p: {
    config$: Observable<ModelConfig>;
    check?: EngineCheck;
    startFolder?: string;
}) {
    const config = p.config$.get();
    const engine = getEngine(config);
    const build = p.check?.builds[engine.name];
    const [choosing, setChoosing] = useState(false);
    const [buildNote, setBuildNote] = useState<{ text: string; failed?: boolean }>();

    useEffect(() => {
        if (build && !build.missingLibraries)
            setBuildNote(undefined);
    }, [build]);

    if (config.exe || choosing)
        return (
            <FlexRow align="flex-end">
                <PathField label={t('Engine program')} kind="file" value={p.config$.exe}
                    startFolder={p.startFolder} style={{ flex: 1 }} placeholder={build?.exe}
                    info={t('Leave it empty to use the newest {engine} Strataq finds.', { engine: engine.name })}/>
                {build && <Button onClick={chooseFound}>{t('Use the one Strataq found')}</Button>}
            </FlexRow>);
    return (
        <FlexColumn gap={4} className="field">
            <span className="field-label">{t('Engine program')} <InfoTip>{engine.arch === 'onnx'
                ? t('The ONNX engine runs Falcon-H1 Tiny on the CPU. Build it from a Strataq checkout.')
                : t('The program that runs the model on the '
                + 'graphics card. Strataq uses the newest {engine} it finds among downloaded engines and this '
                + 'checkout\'s builds, if started from a checkout.', { engine: engine.name }, 'engine.help')}</InfoTip>
            </span>
            {!p.check ? <span className="muted">{t('Looking for it…')}</span>
                : build ? <>
                    <FlexRow align="center" wrap>
                        <span>{t('{engine} for {model}, built {time}:', { engine: engine.name, model: engine.model,
                            time: new Date(build.builtAt).toLocaleString() })}
                            {' '}<code style={{ overflowWrap: 'anywhere' }}>{build.exe}</code></span>
                        <Button onClick={() => setChoosing(true)}>{t('Change…')}</Button>
                    </FlexRow>
                    {build.isOlderThanSource && <FlexRow align="center" wrap>
                        <span className="issue-warning">{t('Strataq\'s engine source changed after this build (an '
                            + 'update, say), so it may lack those changes.', 'engine.stale')}</span>
                        <Button onClick={startBuild}>{t('Build it again')}</Button>
                    </FlexRow>}
                    {build.missingLibraries && <FlexRow align="center" wrap>
                        <span className="issue-warning">{t('It needs {libraries}, which this computer lacks.',
                            { libraries: build.missingLibraries })}</span>
                        <Button variant="primary" onClick={startDownload}>{t('Download them')}</Button>
                    </FlexRow>}
                </>
                : <FlexRow align="center" wrap>
                    <span className="issue-warning">{t('{engine}, the engine for {model}, is not on this computer '
                        + 'yet.', { engine: engine.name, model: engine.model })}</span>
                    {engine.arch !== 'onnx' &&
                        <Button variant={p.check.canBuild ? undefined : 'primary'} onClick={startDownload}>
                            {t('Download it')}</Button>}
                    {p.check.canBuild && <Button variant="primary" onClick={startBuild}>{t('Build it')}</Button>}
                    <Button onClick={() => setChoosing(true)}>{t('Choose a program…')}</Button>
                </FlexRow>}
            {buildNote && <span className={buildNote.failed ? 'error-box' : 'muted'}>{buildNote.text}</span>}
        </FlexColumn>);

    function chooseFound() {
        p.config$.exe.set(undefined);
        setChoosing(false);
    }

    async function startBuild() {
        try {
            setBuildNote({ text: t('Checking the tools that the build needs…') });
            const start = await callApi<EngineBuildStart>('POST', `/api/engines/${engine.name}/build`);
            setBuildNote('missing' in start
                ? { failed: true, text: t('To build {engine}, this computer needs:', { engine: engine.name })
                    + `\n• ${start.missing.join('\n• ')}`
                    + (start.installer ? '\n' + t('{installer} installs most of them.', { installer: start.installer })
                        : '') }
                : { text: t('A new window is building {engine}. When it has finished, Strataq finds the program by '
                    + 'itself. If the window shows an error, it says what went wrong.', { engine: engine.name },
                'engine.building') });
        } catch (e) {
            setBuildNote({ text: (e as Error).message, failed: true });
        }
    }

    async function startDownload() {
        try {
            setBuildNote({ text: t('Looking for the engines of the newest release…') });
            const { title } = await callApi<{ title: string }>('POST', '/api/engines/download');
            setBuildNote({ text: t('Downloading {name}; the Download tab shows how far it is. When it has finished, '
                + 'Strataq finds the program by itself.', { name: title }, 'engine.downloading') });
        } catch (e) {
            setBuildNote({ text: (e as Error).message, failed: true });
        }
    }
});

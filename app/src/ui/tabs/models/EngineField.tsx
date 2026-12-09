import { type Observable } from '@legendapp/state';
import { observer } from '@legendapp/state/react';
import { useEffect, useState, type CSSProperties } from 'react';

import { getEngine, type EngineBuildStart, type EngineCheck } from '../../../base/engines.ts';
import { type ModelConfig } from '../../../base/model-configs.ts';
import { Button } from '../../common/fields.tsx';
import { InfoTip } from '../../common/InfoTip.tsx';
import { FlexColumn, FlexRow } from '../../common/layout.tsx';
import { callApi } from '../../data/server.ts';
import { PathField } from '../../parts/PathField.tsx';

/** Makes a field of the model configuration editor's grid take a whole row. */
const WHOLE_ROW: CSSProperties = { gridColumn: '1 / -1' };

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
            <FlexRow align="flex-end" style={WHOLE_ROW}>
                <PathField label="Engine program" kind="file" value={p.config$.exe} startFolder={p.startFolder}
                    style={{ flex: 1 }} placeholder={build?.exe}
                    info={`Leave it empty to use the newest ${engine.name} Strataq finds.`}/>
                {build && <Button onClick={chooseFound}>Use the one Strataq found</Button>}
            </FlexRow>);
    return (
        <FlexColumn gap={4} className="field" style={WHOLE_ROW}>
            <span className="field-label">Engine program <InfoTip>The program that runs the model on the graphics
                card. Strataq uses the newest {engine.name} it finds among downloaded engines
                and this checkout's builds, if started from a checkout.</InfoTip></span>
            {!p.check ? <span className="muted">Looking for it…</span>
                : build ? <>
                    <FlexRow align="center" wrap>
                        <span><b>{engine.name}</b> for {engine.model}, built {new Date(build.builtAt).toLocaleString()}:
                            {' '}<code style={{ overflowWrap: 'anywhere' }}>{build.exe}</code></span>
                        <Button onClick={() => setChoosing(true)}>Change…</Button>
                    </FlexRow>
                    {build.isOlderThanSource && <FlexRow align="center" wrap>
                        <span className="issue-warning">Strataq's engine source changed after this build (an update,
                            say), so it may lack those changes.</span>
                        <Button onClick={startBuild}>Build it again</Button>
                    </FlexRow>}
                    {build.missingLibraries && <FlexRow align="center" wrap>
                        <span className="issue-warning">It needs {build.missingLibraries}, which this computer
                            lacks.</span>
                        <Button variant="primary" onClick={startDownload}>Download them</Button>
                    </FlexRow>}
                </>
                : <FlexRow align="center" wrap>
                    <span className="issue-warning">{engine.name}, the engine for {engine.model}, is not on this
                        computer yet.</span>
                    <Button variant={p.check.canBuild ? undefined : 'primary'} onClick={startDownload}>
                        Download it</Button>
                    {p.check.canBuild && <Button variant="primary" onClick={startBuild}>Build it</Button>}
                    <Button onClick={() => setChoosing(true)}>Choose a program…</Button>
                </FlexRow>}
            {buildNote && <span className={buildNote.failed ? 'error-box' : 'muted'}>{buildNote.text}</span>}
        </FlexColumn>);

    function chooseFound() {
        p.config$.exe.set(undefined);
        setChoosing(false);
    }

    async function startBuild() {
        try {
            setBuildNote({ text: 'Checking the tools that the build needs…' });
            const start = await callApi<EngineBuildStart>('POST', `/api/engines/${engine.name}/build`);
            setBuildNote('missing' in start
                ? { failed: true, text: `To build ${engine.name}, this computer needs:\n• ${start.missing.join('\n• ')}`
                    + (start.installer ? `\n${start.installer} installs most of them.` : '') }
                : { text: `A new window is building ${engine.name}. When it has finished, Strataq finds the `
                    + 'program by itself. If the window shows an error, it says what went wrong.' });
        } catch (e) {
            setBuildNote({ text: (e as Error).message, failed: true });
        }
    }

    async function startDownload() {
        try {
            setBuildNote({ text: 'Looking for the engines of the newest release…' });
            const { title } = await callApi<{ title: string }>('POST', '/api/engines/download');
            setBuildNote({ text: `Downloading ${title}; the Download tab shows how far it is. `
                + 'When it has finished, Strataq finds the program by itself.' });
        } catch (e) {
            setBuildNote({ text: (e as Error).message, failed: true });
        }
    }
});

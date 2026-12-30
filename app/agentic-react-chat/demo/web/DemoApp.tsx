import { useEffect, useMemo, useRef, useState } from 'react';
import {
    AgentChat, autoTheme, ChatConfig, makeHousekeepingPlugin, makeHtmlPreviewPlugin, makeQuestionPlugin,
    makeRemoteWorkspacePlugin, SettingSelect, type RemoteEngine,
} from 'agentic-react-chat';

import type { DemoSettings } from '../shared/api.js';
import { DemoSettingsNotes, makeDemoSettingsTabs } from './DemoSettingsTabs.js';

/** The demo page: a chat with the demo's server, or with another machine that it is connected to. */
export function DemoApp(p: { engine: RemoteEngine }) {
    const [machines, setMachines] = useState<readonly string[]>([]);
    const [shown, setShown] = useState<{ name: string; engine: RemoteEngine }>({ name: '', engine: p.engine });
    const [error, setError] = useState('');
    useEffect(() => void loadMachines(), [shown]);
    return (
        <ChatConfig slots={{ 'sidebar.top': () => renderMachinePicker() }}>
            <DemoChat key={shown.name} engine={shown.engine} />
        </ChatConfig>
    );

    function renderMachinePicker() {
        return machines.length > 0 && (
            <SettingSelect className="demo-machine" label="Machine" hint={error} value={shown.name}
                options={[{ value: '', label: 'This one' }, ...machines.map(name => ({ value: name, label: name }))]}
                onChange={name => void show(name)} />
        );
    }

    async function show(name: string) {
        setError('');
        try {
            const engine = name ? await p.engine.connectMachine(name) : p.engine;
            if (shown.name) {
                void shown.engine.dispose();
            }
            setShown({ name, engine });
        } catch (cause) {
            setError(`${name} can't be reached. ${cause instanceof Error ? cause.message : ''}`);
        }
    }

    async function loadMachines() {
        setMachines((await p.engine.callBackend('listMachines')).map(machine => machine.name));
    }
}

/** An `AgentChat` whose conversations, agents and working folders are on the machine of `engine`,
 *  plus settings of the agents that the machine offers. */
function DemoChat({ engine }: { engine: RemoteEngine }) {
    const [settings, setSettings] = useState<DemoSettings>();
    // Edits apply when the user leaves Settings (`DemoSettingsNotes`)
    const [draft, setDraft] = useState<DemoSettings>();
    const latestDraft = useRef(draft);
    // The agents have these plugins on the server; here they show what the plugins did
    const plugins = useMemo(() => [
        makeRemoteWorkspacePlugin({ transport: engine.workspace }), makeQuestionPlugin(), makeHtmlPreviewPlugin(),
        makeHousekeepingPlugin(),
    ], [engine]);
    useEffect(() => {
        void engine.call<DemoSettings>('demo.getSettings').then(loaded => {
            setSettings(loaded);
            latestDraft.current = loaded;
            setDraft(loaded);
        });
    }, [engine]);
    return (
        <AgentChat
            engine={engine}
            plugins={plugins}
            terminals={engine.terminals}
            theme={autoTheme}
            renderSettings={items => (
                <>
                    {items}
                    {draft && <DemoSettingsNotes settings={draft} onExit={applySettings} />}
                </>
            )}
            renderSettingsTabs={tabs => (
                draft ? makeDemoSettingsTabs(tabs, { settings: draft, change: changeDraft }) : tabs
            )}
        />
    );

    function changeDraft(changes: Partial<DemoSettings>) {
        latestDraft.current = latestDraft.current && { ...latestDraft.current, ...changes };
        setDraft(latestDraft.current);
    }

    function applySettings() {
        const next = latestDraft.current;
        if (next && JSON.stringify(next) !== JSON.stringify(settings)) {
            setSettings(next);
            engine.call('demo.setSettings', [next])
                .catch(error => alert(`Could not save the demo settings. ${error}`));
        }
    }
}

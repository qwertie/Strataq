import { observer } from '@legendapp/state/react';
import { useState, type ReactNode } from 'react';

import { type NetworkChange, type NetworkExposure, type NetworkInfo } from '../../../base/network.ts';
import { Button, Checkbox, Select } from '../../common/fields.tsx';
import { FlexColumn, FlexRow, Section } from '../../common/layout.tsx';
import { callApi, server$, usePolling } from '../../data/server.ts';

/** Explains how to point apps and agent harnesses at the loaded model's OpenAI- and Anthropic-compatible APIs, and
 *  lets the reader choose whether other computers on the network may use them. */
export const ConnectSection = observer(function ConnectSection() {
    const status = server$.status.get();
    const origin = status?.apiBase.replace(/\/v1$/, '') || window.location.origin;
    const model = status?.model?.modelName ?? '<model name>';
    const [network, setNetwork] = useState<NetworkInfo>();
    const [error, setError] = useState('');
    usePolling(() => call('GET'), 10_000, []);
    return (
        <Section title="Connect your apps" info={<>Strataq answers the OpenAI Chat Completions API
            (<code>/v1/chat/completions</code>), the OpenAI Responses API (<code>/v1/responses</code>, which Codex
            uses) and the Anthropic Messages API (<code>/v1/messages</code>), with streaming, reasoning and tool calls.
            Apps on this computer need no API key; type anything if an app insists on one. Apps on other computers
            send the API key shown below.
        </>}>
            <FlexColumn gap={10}>
                <Fact label="OpenAI base URL" value={`${origin}/v1`}/>
                <Fact label="Anthropic base URL" value={origin}/>
                <Fact label="Model name" value={model}/>
                {network && <OtherComputers network={network} onChange={change => call('PUT', change)}/>}
                {error && <div className="error-box">{error}</div>}
                <Example title="Claude Code">
                    {`ANTHROPIC_BASE_URL=${origin} ANTHROPIC_AUTH_TOKEN=local claude --model ${model}`}
                </Example>
                <Example title="Codex: add to ~/.codex/config.toml">
                    {`model = "${model}"
model_provider = "strataq"

[model_providers.strataq]
name = "Strataq"
base_url = "${origin}/v1"
wire_api = "responses"`}
                </Example>
                <Example title="Any OpenAI-compatible app (opencode, Aider, Continue, OpenWebUI…)">
                    {`base URL: ${origin}/v1    API key: local    model: ${model}`}
                </Example>
                <Example title="Test from a terminal">
                    {`curl ${origin}/v1/chat/completions -H "Content-Type: application/json" `
                        + `-d '{"model":"${model}","messages":[{"role":"user","content":"Hello"}]}'`}
                </Example>
            </FlexColumn>
        </Section>);

    /** Reads or changes the use from other computers; a failure is shown below it. */
    async function call(method: string, change?: NetworkChange) {
        try {
            setNetwork(await callApi<NetworkInfo>(method, '/api/network', change));
            setError('');
        } catch (e) {
            setError((e as Error).message);
        }
    }
});

/** Lets the reader choose whether other computers on the network may use Strataq, and shows what they need: the
 *  addresses and the API key. */
function OtherComputers(p: { network: NetworkInfo; onChange(change: NetworkChange): void }) {
    const n = p.network;
    const exposure = { get: () => n.exposure, set: (v?: NetworkExposure) => v && p.onChange({ exposure: v }) };
    const requireKey = { get: () => n.requireApiKey, set: (v?: boolean) => p.onChange({ requireApiKey: !!v }) };
    return (
        <FlexColumn gap={8}>
            <Select label="Let other computers on my network use Strataq" value={exposure}
                disabled={!n.canChange || !!n.fixedBy} choices={[
                    ['auto', 'Auto: yes in the browser, no in the desktop window'
                        + ` (now ${n.autoExpose ? 'yes' : 'no'})`],
                    ['yes', 'Yes'], ['no', 'No']]}
                info={<>Other computers open the page or send API requests to one of the addresses below. The first
                    time, Windows Firewall asks whether Node.js may use the network: allow it on private networks.
                    Only this computer can change this setting.</>}/>
            {n.fixedBy && <span className="muted small">Strataq was started with <code>{n.fixedBy}</code>, which
                decides this.</span>}
            {n.exposed && <>
                {n.addresses.map(a => <Fact key={a} label="Address on the network" value={a}/>)}
                {n.apiKey && <Fact label="API key" value={n.apiKey}/>}
                <Checkbox label="Other computers must send the API key" value={requireKey}
                    disabled={!n.canChange || n.keyFromCommandLine}
                    info={<>Turn this off only on a network whose computers you trust, such as your home's. A page
                        opened from another computer asks for the key once and keeps it.</>}/>
            </>}
        </FlexColumn>);
}

function Fact(p: { label: string; value: string }) {
    return (
        <FlexRow align="center">
            <span className="muted" style={{ width: 160 }}>{p.label}</span>
            <code>{p.value}</code>
            <Button className="icon-button" title="Copy"
                onClick={() => navigator.clipboard?.writeText(p.value)}>⧉</Button>
        </FlexRow>);
}

function Example(p: { title: string; children: ReactNode }) {
    return (
        <div>
            <div className="muted small">{p.title}</div>
            <pre>{p.children}</pre>
        </div>);
}

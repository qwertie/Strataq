import { observer } from '@legendapp/state/react';
import { useState, type ReactNode } from 'react';

import { type NetworkChange, type NetworkExposure, type NetworkInfo } from '../../../base/network.ts';
import { Button, Checkbox, Select } from '../../common/fields.tsx';
import { FlexColumn, FlexRow, Section } from '../../common/layout.tsx';
import { Tabs } from '../../common/Tabs.tsx';
import { callApi, server$, usePolling } from '../../data/server.ts';

/** The tabs of the connection examples, by the API or app they are for. */
const API_TABS = [['openai', 'OpenAI API'], ['anthropic', 'Anthropic API'], ['opencode', 'OpenCode']] as const;
type ApiTab = typeof API_TABS[number][0];

/** Explains how to point apps and agent harnesses at the loaded model's OpenAI- and Anthropic-compatible APIs, by
 *  API, and lets the reader choose whether other computers on the network may use them. */
export const ConnectSection = observer(function ConnectSection() {
    const status = server$.status.get();
    const origin = status?.apiBase.replace(/\/v1$/, '') || window.location.origin;
    const model = status?.model?.modelName ?? '<model name>';
    const [network, setNetwork] = useState<NetworkInfo>();
    const [error, setError] = useState('');
    const [tab, setTab] = useState<ApiTab>('openai');
    usePolling(() => call('GET'), 10_000, []);
    return (
        <Section title="Connect your apps" info={<>Strataq answers the OpenAI Chat Completions API
            (<code>/v1/chat/completions</code>), the OpenAI Responses API (<code>/v1/responses</code>, which Codex
            uses) and the Anthropic Messages API (<code>/v1/messages</code>), with streaming, reasoning and tool calls.
            Apps on this computer need no API key; type anything if an app insists on one. Apps on other computers
            send the API key shown below.
        </>}>
            <FlexColumn gap={10}>
                <Fact label="Model name" value={model}/>
                {network && <OtherComputers network={network} onChange={change => call('PUT', change)}/>}
                {error && <div className="error-box">{error}</div>}
                <Tabs selected={{ get: () => tab, set: key => key && setTab(key) }} tabs={API_TABS}/>
                {tab === 'openai' && <>
                    <Fact label="OpenAI base URL" value={`${origin}/v1`}/>
                    <Example title="Codex: add to ~/.codex/config.toml (T3 Code's Codex provider reads it too)">
                        {`model = "${model}"
model_provider = "strataq"

[model_providers.strataq]
name = "Strataq"
base_url = "${origin}/v1"
wire_api = "responses"`}
                    </Example>
                    <Example title="Any OpenAI-compatible app (Aider, Continue, OpenWebUI…)">
                        {`base URL: ${origin}/v1    API key: local    model: ${model}`}
                    </Example>
                    <Example title="Test from a terminal">
                        {`curl ${origin}/v1/chat/completions -H "Content-Type: application/json" `
                            + `-d '{"model":"${model}","messages":[{"role":"user","content":"Hello"}]}'`}
                    </Example>
                </>}
                {tab === 'anthropic' && <>
                    <Fact label="Anthropic base URL" value={origin}/>
                    <Example title="Claude Code">
                        {`ANTHROPIC_BASE_URL=${origin} ANTHROPIC_AUTH_TOKEN=local claude --model ${model}`}
                    </Example>
                    <Example title={<>T3 Code: in its settings, add a provider instance of the Claude kind, name it
                        Strataq, and give it these environment variables. Add a custom model named
                        {' '}<code>{model}</code> to it, then choose that model in a new thread.</>}>
                        {`ANTHROPIC_BASE_URL=${origin}
ANTHROPIC_AUTH_TOKEN=local
ANTHROPIC_MODEL=${model}
ANTHROPIC_DEFAULT_OPUS_MODEL=${model}
ANTHROPIC_DEFAULT_SONNET_MODEL=${model}
ANTHROPIC_DEFAULT_HAIKU_MODEL=${model}
CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`}
                    </Example>
                </>}
                {tab === 'opencode' && <>
                    <Example title={<>Add to OpenCode's <code>~/.config/opencode/opencode.json</code>, then choose
                        the model <code>strataq/{model}</code>. Its <code>output</code> limit is the longest
                        answer OpenCode asks for; change it if you like.</>}>
                        {JSON.stringify({
                            $schema: 'https://opencode.ai/config.json',
                            provider: { strataq: {
                                npm: '@ai-sdk/openai-compatible', name: 'Strataq',
                                options: { baseURL: `${origin}/v1`, apiKey: 'local' },
                                models: { [model]: { name: `${model} (Strataq)`, tool_call: true, reasoning: true,
                                    ...status?.model && { limit: { context: status.model.maxContext,
                                        output: OPENCODE_OUTPUT_TOKENS } } } },
                            } },
                        }, undefined, 2)}
                    </Example>
                </>}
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

/** The longest answer, in tokens, that the OpenCode example lets OpenCode ask for. */
const OPENCODE_OUTPUT_TOKENS = 32768;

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
                    ['auto', 'Auto: no when starting the desktop app, yes when running in the browser only'
                        + ` (now ${n.autoExpose ? 'yes' : 'no'})`],
                    ['yes', 'Yes'], ['no', 'No']]}
                info={<>Other computers open the page or send API requests to one of the addresses below. The first
                    time, Windows Firewall asks whether Node.js may use the network: allow it on private networks.
                    Changing this setting remotely is not allowed.</>}/>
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

function Example(p: { title: ReactNode; children: ReactNode }) {
    return (
        <div>
            <div className="muted small">{p.title}</div>
            <pre>{p.children}</pre>
        </div>);
}

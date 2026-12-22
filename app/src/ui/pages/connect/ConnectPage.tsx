import { observer } from '@legendapp/state/react';
import { useState, type ReactNode } from 'react';

import { type NetworkChange, type NetworkExposure, type NetworkInfo } from '../../../base/network.ts';
import { Button, Checkbox, Select } from '../../common/fields.tsx';
import { Icon } from '../../common/Icon.tsx';
import { FlexColumn, FlexRow, PageColumn, Section } from '../../common/layout.tsx';
import { Tabs } from '../../common/Tabs.tsx';
import { callApi, server$, usePolling } from '../../data/server.ts';
import { t } from '../../i18n.ts';

/** The tabs of the connection examples, by the API or app they are for. */
const API_TABS = [['openai', t('OpenAI API')], ['anthropic', t('Anthropic API')], ['opencode', 'OpenCode']] as const;
type ApiTab = typeof API_TABS[number][0];

/** The Connect page: who may use Strataq, and how to point apps and agent harnesses at the loaded model's OpenAI- and
 *  Anthropic-compatible APIs. */
export const ConnectPage = observer(function ConnectPage() {
    const status = server$.status.get();
    const origin = status?.apiBase.replace(/\/v1$/, '') || window.location.origin;
    const model = status?.model?.modelName ?? t('<model name>');
    const [network, setNetwork] = useState<NetworkInfo>();
    const [error, setError] = useState('');
    const [tab, setTab] = useState<ApiTab>('openai');
    usePolling(() => call('GET'), 10_000, []);
    return (
        <PageColumn title={t('Connect')}>
            {error && <div className="error-box">{error}</div>}
            {network && <Section title={t('Who may use it')}>
                <OtherComputers network={network} onChange={change => call('PUT', change)}/>
            </Section>}
            <Section title={t('Connect your apps')} info={t('Strataq answers the OpenAI Chat Completions API '
                + '(/v1/chat/completions), the OpenAI Responses API (/v1/responses, which Codex uses) and the '
                + 'Anthropic Messages API (/v1/messages), with streaming, reasoning and tool calls. Apps on this computer '
                + 'need no API key; type anything if an app insists on one. Apps on other computers send the API key shown '
                + 'above.', 'connect.help')}>
            <FlexColumn gap={10}>
                <Fact label={t('Model name')} value={model}/>
                <Tabs selected={{ get: () => tab, set: key => key && setTab(key) }} tabs={API_TABS}/>
                {tab === 'openai' && <>
                    <Fact label={t('OpenAI base URL')} value={`${origin}/v1`}/>
                    <Example title={t('Codex: add to {file} (T3 Code\'s Codex provider reads it too)',
                        { file: '~/.codex/config.toml' })}>
                        {`model = "${model}"
model_provider = "strataq"

[model_providers.strataq]
name = "Strataq"
base_url = "${origin}/v1"
wire_api = "responses"`}
                    </Example>
                    <Example title={t('Any OpenAI-compatible app (Aider, Continue, OpenWebUI…)')}>
                        {`base URL: ${origin}/v1    API key: local    model: ${model}`}
                    </Example>
                    <Example title={t('Test from a terminal')}>
                        {`curl ${origin}/v1/chat/completions -H "Content-Type: application/json" `
                            + `-d '{"model":"${model}","messages":[{"role":"user","content":"Hello"}]}'`}
                    </Example>
                </>}
                {tab === 'anthropic' && <>
                    <Fact label={t('Anthropic base URL')} value={origin}/>
                    <Example title="Claude Code">
                        {`ANTHROPIC_BASE_URL=${origin} ANTHROPIC_AUTH_TOKEN=local claude --model ${model}`}
                    </Example>
                    <Example title={t('T3 Code: in its settings, add a provider instance of the Claude kind, name it '
                        + 'Strataq, and give it these environment variables. Add a custom model named {model} to it, '
                        + 'then choose that model in a new thread.', { model }, 'connect.t3-code')}>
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
                    <Example title={t('Add to OpenCode\'s {file}, then choose the model {model}. Its "output" limit '
                        + 'is the longest answer OpenCode asks for; change it if you like.',
                        { file: '~/.config/opencode/opencode.json', model: `strataq/${model}` }, 'connect.opencode')}>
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
            </Section>
        </PageColumn>);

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
            <Select label={t('Let other computers on my network use Strataq')} value={exposure}
                disabled={!n.canChange || !!n.fixedBy} choices={[
                    ['auto', n.autoExpose
                        ? t('Auto: no when starting the desktop app, yes when running in the browser only (now yes)')
                        : t('Auto: no when starting the desktop app, yes when running in the browser only (now no)')],
                    ['yes', t('Yes')], ['no', t('No')]]}
                info={t('Other computers open the page or send API requests to one of the addresses below. The first '
                    + 'time, Windows Firewall asks whether Node.js may use the network: allow it on private networks. '
                    + 'Changing this setting remotely is not allowed.', 'connect.network-help')}/>
            {n.fixedBy && <span className="muted small">
                {t('Strataq was started with {option}, which decides this.', { option: n.fixedBy })}</span>}
            {n.exposed && <>
                {n.addresses.map(a => <Fact key={a} label={t('Address on the network')} value={a}/>)}
                {n.apiKey && <Fact label={t('API key')} value={n.apiKey}/>}
                <Checkbox label={t('Other computers must send the API key')} value={requireKey}
                    disabled={!n.canChange || n.keyFromCommandLine}
                    info={t('Turn this off only on a network whose computers you trust, such as your home\'s. A page '
                        + 'opened from another computer asks for the key once and keeps it.', 'connect.key-help')}/>
            </>}
        </FlexColumn>);
}

function Fact(p: { label: string; value: string }) {
    return (
        <FlexRow align="center">
            <span className="muted" style={{ width: 160 }}>{p.label}</span>
            <code>{p.value}</code>
            <CopyButton text={p.value}/>
        </FlexRow>);
}

function Example(p: { title: ReactNode; children: string }) {
    return (
        <div>
            <FlexRow align="center"><span className="muted small" style={{ flex: 1 }}>{p.title}</span>
                <CopyButton text={p.children}/></FlexRow>
            <pre>{p.children}</pre>
        </div>);
}

function CopyButton(p: { text: string }) {
    return <Button className="icon-button" title={t('Copy')} onClick={() => navigator.clipboard?.writeText(p.text)}>
        <Icon name="copy" size={15}/></Button>;
}

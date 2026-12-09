import { observer } from '@legendapp/state/react';
import { type ReactNode } from 'react';

import { Button } from '../../common/fields.tsx';
import { FlexColumn, FlexRow, Section } from '../../common/layout.tsx';
import { server$ } from '../../data/server.ts';
import { t } from '../../i18n.ts';

/** Explains how to point apps and agent harnesses at the loaded model's OpenAI- and Anthropic-compatible APIs. */
export const ConnectSection = observer(function ConnectSection() {
    const status = server$.status.get();
    const origin = status?.apiBase.replace(/\/v1$/, '') || window.location.origin;
    const model = status?.model?.modelName ?? t('<model name>');
    return (
        <Section title={t('Connect your apps')} info={t('Strataq answers the OpenAI Chat Completions API '
            + '(/v1/chat/completions), the OpenAI Responses API (/v1/responses, which Codex uses) and the Anthropic '
            + 'Messages API (/v1/messages), with streaming, reasoning and tool calls. Apps on this computer need no '
            + 'API key; type anything if an app insists on one. To allow other computers, start Strataq with '
            + '--host 0.0.0.0 --api-key KEY.', 'connect.help')}>
            <FlexColumn gap={10}>
                <Fact label={t('OpenAI base URL')} value={`${origin}/v1`}/>
                <Fact label={t('Anthropic base URL')} value={origin}/>
                <Fact label={t('Model name')} value={model}/>
                <Example title="Claude Code">
                    {`ANTHROPIC_BASE_URL=${origin} ANTHROPIC_AUTH_TOKEN=local claude --model ${model}`}
                </Example>
                <Example title={t('Codex: add to {file}', { file: '~/.codex/config.toml' })}>
                    {`model = "${model}"
model_provider = "strataq"

[model_providers.strataq]
name = "Strataq"
base_url = "${origin}/v1"
wire_api = "responses"`}
                </Example>
                <Example title={t('Any OpenAI-compatible app (opencode, Aider, Continue, OpenWebUI…)')}>
                    {`base URL: ${origin}/v1    API key: local    model: ${model}`}
                </Example>
                <Example title={t('Test from a terminal')}>
                    {`curl ${origin}/v1/chat/completions -H "Content-Type: application/json" `
                        + `-d '{"model":"${model}","messages":[{"role":"user","content":"Hello"}]}'`}
                </Example>
            </FlexColumn>
        </Section>);
});

function Fact(p: { label: string; value: string }) {
    return (
        <FlexRow align="center">
            <span className="muted" style={{ width: 160 }}>{p.label}</span>
            <code>{p.value}</code>
            <Button className="icon-button" title={t('Copy')}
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

import { observer } from '@legendapp/state/react';
import { useState } from 'react';

import { Button } from '../../common/fields.tsx';
import { FlexColumn, FlexRow, Section } from '../../common/layout.tsx';
import { getApiKey, server$, setApiKey } from '../../data/server.ts';

/** The About tab: what Strataq is, where its files are, and the API key for using it from another computer. */
export const AboutTab = observer(function AboutTab() {
    const status = server$.status.get();
    const [key, setKey] = useState(getApiKey());
    return (
        <FlexColumn gap={14} style={{ maxWidth: 900, margin: '0 auto' }}>
            <Section title="About Strataq">
                <FlexColumn gap={6}>
                    <div>Strataq runs large mixture-of-experts models on one PC with an NVIDIA or AMD GPU, keeping the
                        experts a token needs in the GPU and the rest in RAM or on the SSD. It is a fork of{' '}
                        <a href="https://github.com/Niko1221/Strata" target="_blank" rel="noreferrer">Strata</a>.</div>
                    <div className="muted">User data folder: <code>{server$.userDataFolder.get() || '–'}</code></div>
                    <div className="muted">API: <code>{status?.apiBase ?? '–'}</code></div>
                    {status?.model &&
                        <div className="muted">Engine: <code>{String(status.model.info.engine ?? '–')}</code></div>}
                </FlexColumn>
            </Section>
            <Section title="API key" info={<>Only needed when this page is opened from another computer: the page asks
                for it then. It is kept in this browser. The computer that runs Strataq shows it on the Models tab.</>}>
                <FlexRow align="center">
                    <input type="text" className="mono" style={{ flex: 1 }} value={key} placeholder="(none)"
                        onChange={e => setKey(e.target.value)}/>
                    <Button variant="primary" onClick={() => setApiKey(key)}>Save</Button>
                </FlexRow>
            </Section>
        </FlexColumn>);
});

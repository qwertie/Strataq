import { observable } from '@legendapp/state';
import { observer } from '@legendapp/state/react';
import { useState } from 'react';

import { type McpOverview, type McpServerStatus } from '../../../base/mcp-types.ts';
import { Button, Checkbox } from '../../common/fields.tsx';
import { type Holder } from '../../common/holders.ts';
import { Expander, FlexColumn, FlexRow } from '../../common/layout.tsx';
import { callApi, usePolling } from '../../data/server.ts';
import { t } from '../../i18n.ts';

const STORAGE_KEY = 'strataq.mcpServers';

/** Tick-box selection of MCP server names enabled for the Chat page, kept in browser storage. */
export const mcpServers$ = observable<string[]>(loadSavedServers());
mcpServers$.onChange(({ value }) => {
    try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(value));
    } catch { /* storage unavailable */ }
});

/** Latest MCP overview polled from `/api/mcp` so `ChatTab` can expose enabled servers' tools to the agent. */
export const mcpOverview$ = observable<McpOverview | undefined>(undefined);

/** The Chat page's choice of MCP servers whose tools the model may use, with each server's state, and an editor of
 *  the tool server file. */
export const ToolServers = observer(function ToolServers() {
    const overview = mcpOverview$.get();
    const [error, setError] = useState<string>();
    /** The edited text of the tool server file, until it is saved. */
    const [draft, setDraft] = useState<string>();
    const show = (o: McpOverview) => {
        mcpOverview$.set(o);
        setError(undefined);
        if (!o.error) {
            const names = new Set(o.servers.map(s => s.name));
            const current = mcpServers$.peek();
            if (current.some(n => !names.has(n)))
                mcpServers$.set(current.filter(n => names.has(n)));
        }
    };
    usePolling(() => callApi<McpOverview>('GET', '/api/mcp').then(show, (e: Error) => setError(e.message)), 3000, []);
    const save = () => callApi<McpOverview>('PUT', '/api/mcp', { text: draft ?? overview?.text ?? '' })
        .then(o => {
            show(o);
            setDraft(undefined);
        }, (e: Error) => setError(e.message));

    return (
        <FlexColumn gap={6}>
            <div className="muted small">
                {t('MCP servers are small programs that give the model new abilities, such as searching the web or '
                    + 'reading a database. Tick a server to let the model use its tools on the Chat page. Tools run on '
                    + 'this computer with your rights, so add only servers you trust.', 'tools.help')}
            </div>
            {overview?.servers.map(s =>
                <FlexRow key={s.name} gap={6} align="baseline">
                    <Checkbox label={s.name} value={holdServer(s.name)}/>
                    <span className="muted small"
                        title={s.tools.map(tool => `${tool.name}: ${tool.description}`).join('\n')}>
                        {describeServer(s)}
                    </span>
                </FlexRow>)}
            {overview && !overview.servers.length && !overview.error &&
                <div className="muted small">{t('No servers yet: add one below.')}</div>}
            {overview?.error && <div className="error-box">{overview.error}</div>}
            {error && <div className="error-box">{error}</div>}
            {overview && <Expander title={t('Add or edit servers')} initiallyOpen={!overview.servers.length}>
                <FlexColumn gap={6}>
                    <div className="muted small">
                        {t('Paste the settings from a server\'s setup page: most give a block for Claude Desktop that '
                            + 'starts with "mcpServers", and this list uses the same format. For several servers, put '
                            + 'them all in one "mcpServers" block. Saved in {file}. Optional limits, in a "settings" '
                            + 'block: timeout_s, start_timeout_s, max_result_chars, max_rounds.',
                        { file: overview.file }, 'tools.file-help')}
                    </div>
                    <textarea className="mono" rows={8} value={draft ?? overview.text} placeholder={EXAMPLE}
                        onChange={e => setDraft(e.target.value)}/>
                    <FlexRow>
                        <Button variant="primary" disabled={draft === undefined} onClick={save}>
                            {t('Save and restart the servers')}
                        </Button>
                        <Button disabled={draft === undefined} onClick={() => setDraft(undefined)}>{t('Undo')}</Button>
                    </FlexRow>
                </FlexColumn>
            </Expander>}
        </FlexColumn>);
});

const EXAMPLE = `{
  "mcpServers": {
    "files": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "C:\\\\Users\\\\me\\\\Documents"]
    }
  }
}`;

function holdServer(name: string): Holder<boolean> {
    return {
        get: () => mcpServers$.get().includes(name),
        set: on => mcpServers$.set(list => (on
            ? (list.includes(name) ? list : [...list, name])
            : list.filter(n => n !== name))),
    };
}

function describeServer(s: McpServerStatus): string {
    return s.state === 'ready'
        ? t('Tools ({n}): {names}', { n: s.tools.length, names: s.tools.map(tool => tool.name).join(', ') })
        : s.state === 'starting' ? t('starting…')
        : s.state === 'failed' ? t('Failed: {error}', { error: s.error ?? '' })
        : `${t('Stopped')}${s.error ? `: ${s.error}` : ''}`;
}

function loadSavedServers(): string[] {
    try {
        const raw = localStorage.getItem(STORAGE_KEY);
        const parsed: unknown = raw ? JSON.parse(raw) : [];
        return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === 'string') : [];
    } catch {
        return [];
    }
}

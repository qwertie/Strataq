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

/** Tick-box selection of MCP server names enabled for the Chat tab, kept in browser storage. */
export const mcpServers$ = observable<string[]>(loadSavedServers());
mcpServers$.onChange(({ value }) => {
    try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(value));
    } catch { /* storage unavailable */ }
});

/** Latest MCP overview polled from `/api/mcp` so `ChatTab` can expose enabled servers' tools to the agent. */
export const mcpOverview$ = observable<McpOverview | undefined>(undefined);

/** The Chat tab's choice of MCP servers whose tools the model may use, with each server's state, and an editor of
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
                {t('The model can use the tools of the servers you tick. Tools run programs on this computer with '
                    + 'your rights, so tick only servers you trust.', 'tools.help')}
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
                <div className="muted small">{t('No MCP servers are listed yet: add them to the list below.')}</div>}
            {overview?.error && <div className="error-box">{overview.error}</div>}
            {error && <div className="error-box">{error}</div>}
            {overview && <Expander title={t('Edit the server list')}>
                <FlexColumn gap={6}>
                    <div className="muted small">
                        {t('{file}, in Claude Desktop\'s format: paste its mcpServers block as is. Optional '
                            + 'settings: timeout_s, start_timeout_s, max_result_chars, max_rounds.',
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
    return s.state === 'ready' ? t('Tools: {n}', { n: s.tools.length })
        : s.state === 'starting' ? t('starting…') : `${s.state}${s.error ? `: ${s.error}` : ''}`;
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

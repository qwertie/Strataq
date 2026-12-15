import { observer } from '@legendapp/state/react';
import {
    AgentChat, autoTheme, ChatController, darkTheme, lightTheme, makeHtmlPreviewPlugin, makeMcpToolPluginSync,
    makeOpenAIProvider, makeQuestionPlugin, makeRemoteWorkspacePlugin, MarkdownTable, setReactivityAdapter,
    setTranslator,
    type FileContextAction,
    type MarkdownRenderers, type ProviderToolSpec, type ToolCallResult, type ToolDefinition, type ToolPlugin,
} from 'agentic-react-chat';
import 'agentic-react-chat/chat.css';
import { legendReactivityAdapter } from 'agentic-react-chat/legend';
import { makeBrowserWorkspacePlugin } from 'agentic-react-chat/web-sandbox';
import 'datatable-tree/datatable.css';
import { useEffect, useMemo, useRef, useState } from 'react';

import { type ToolOutcome } from '../../../base/mcp-types.ts';
import { isDesktopApp, pickPath } from '../../common/desktop.ts';
import { Button } from '../../common/fields.tsx';
import { callApi, getApiKey, server$ } from '../../data/server.ts';
import { t } from '../../i18n.ts';
import { mcpOverview$, mcpServers$, ToolServers } from './ToolServers.tsx';

// Wire Legend-State reactivity and Strataq's localization into agentic-react-chat once at startup
setReactivityAdapter(legendReactivityAdapter);
setTranslator((english, values, key) => (values ? t(english, values, key) : t(english, key)));

/** The localStorage key of App mode's working folders, the last one used first. */
const FOLDER_KEY = 'strataq.chat.folder';
/** Held a recent-folders list, which kept even mistyped folders in the folder dropdown. */
const OLD_FOLDERS_KEY = 'strataq.chat.folders';

const MARKDOWN_RENDERERS: MarkdownRenderers = {
    table: parsed => <MarkdownTable table={parsed}/>,
};

/** The Chat tab: agentic chat interface powered by `agentic-react-chat`, supporting both Web mode (browser storage
 *  + QuickJS sandbox) and App mode (`--grant-agent-access`: real working folders + Node.js execution). */
export const ChatTab = observer(function ChatTab() {
    const status = server$.status.get();
    const model = status?.model;
    const agentAccess = !!status?.agentAccess;
    const workFolder = status?.workFolder;
    const enabledServers = mcpServers$.get();
    const mcpOverview = mcpOverview$.get();
    // Stable ref backing a single dynamic MCP plugin so ChatController always sees live tools without remounting
    const mcpToolsRef = useRef<readonly ToolDefinition[]>([]);
    const [mcpOpen, setMcpOpen] = useState(false);
    const theme = useStrataqTheme();

    const mcpStateKey = useMemo(() => {
        const enabledKey = enabledServers.join('\0');
        const statusKey = (mcpOverview?.servers ?? [])
            .filter(s => enabledServers.includes(s.name))
            .map(s => `${s.name}:${s.state}:${s.tools.length}`)
            .join('\0');
        return `${enabledKey}|${statusKey}`;
    }, [enabledServers, mcpOverview]);

    useEffect(() => {
        if (!enabledServers.length) {
            mcpToolsRef.current = [];
            return;
        }
        let cancelled = false;
        void callApi<{ tools: ProviderToolSpec[] }>('POST', '/api/mcp/tools', { servers: enabledServers })
            .then(r => {
                if (!cancelled) {
                    mcpToolsRef.current = makeMcpToolPluginSync('strataq-mcp', {
                        listTools: async () => r.tools,
                        callTool: callStrataqMcpTool,
                    }, r.tools).tools;
                }
            }, () => {
                if (!cancelled)
                    mcpToolsRef.current = [];
            });
        return () => {
            cancelled = true;
        };
    }, [mcpStateKey]);

    const provider = useMemo(() => makeOpenAIProvider({
        baseUrl: '/v1',
        model: model?.modelName ?? 'strataq',
        fetch: fetchWithApiKey,
        capabilities: () => {
            const m = server$.status.peek()?.model;
            return {
                modelName: m?.modelName,
                maxContext: m?.maxContext,
                supportsVision: m ? !m.picturesOff : false,
                visionDisabledReason: m ? m.picturesOff : t('Load a model on the Models tab to attach pictures.'),
                maxConcurrency: getEngineConcurrency(m?.info),
            };
        },
    }), [model?.modelName]);

    const plugins = useMemo<ToolPlugin[]>(() => {
        const list: ToolPlugin[] = [];
        if (agentAccess) {
            list.push(makeRemoteWorkspacePlugin({
                baseUrl: '/api/agent',
                headers: makeAuthHeaders,
                pickFolder: isDesktopApp() ? current => pickPath('folder', current, undefined) : undefined,
                fileContextActions: makeDesktopFileActions(),
            }));
        } else {
            list.push(makeBrowserWorkspacePlugin({
                dbName: 'strataq-browser-workspace',
                fetchProxy: proxyWebFetch,
            }));
        }
        list.push(
            makeQuestionPlugin(),
            makeHtmlPreviewPlugin(),
            {
                id: 'strataq-mcp',
                get tools() {
                    return mcpToolsRef.current;
                },
            },
        );
        return list;
    }, [agentAccess]);

    const controller = useMemo(() => new ChatController({ provider, plugins, ...getStartingFolder(workFolder) }),
        [provider, plugins, workFolder]);
    useEffect(() => {
        void controller.init();
        const stopRemembering = workFolder ? rememberFolder(controller) : undefined;
        return () => {
            stopRemembering?.();
            void controller.dispose();
        };
    }, [controller]);

    return (
        <div style={{ display: 'flex', flexDirection: 'column', height: '100%', minHeight: 0 }}>
            <div style={{
                display: 'flex', alignItems: 'center', gap: 10, padding: '4px 12px',
                borderBottom: '1px solid var(--border)', background: 'var(--panel)', fontSize: 12,
            }}>
                <span className="pill">
                    {agentAccess ? t('App mode (local folder & Node.js)') : t('Web mode (browser sandbox)')}
                </span>
                {!model && (
                    <span className="muted">{t('Load a model on the Models tab to chat with it.')}</span>
                )}
                <div style={{ flex: 1 }}/>
                <Button onClick={() => setMcpOpen(v => !v)}>
                    {t('MCP Tools')}{enabledServers.length ? ` (${enabledServers.length})` : ''}
                </Button>
            </div>
            {mcpOpen && (
                <div style={{
                    padding: '10px 14px', borderBottom: '1px solid var(--border)', background: 'var(--panel)',
                    maxHeight: 280, overflow: 'auto',
                }}>
                    <ToolServers/>
                </div>
            )}
            <div style={{ flex: 1, minHeight: 0 }}>
                <AgentChat
                    key={agentAccess ? 'app' : 'web'}
                    controller={controller}
                    theme={theme}
                    markdownRenderers={MARKDOWN_RENDERERS}
                    emptyState={model
                        ? t('Ask {model} something.', { model: model.modelName })
                        : t('Load a model on the Models tab to chat with it.')}
                />
            </div>
        </div>
    );
});

/** Gets App mode's starting folder for ChatController: the folder used last, else the server's `workFolder`
 *  (`~/Strataq/work` by default). Web mode, which has no `workFolder`, gets none. */
function getStartingFolder(workFolder: string | undefined) {
    if (!workFolder)
        return {};
    let saved: string | null = null;
    try {
        localStorage.removeItem(OLD_FOLDERS_KEY);
        saved = localStorage.getItem(FOLDER_KEY);
    } catch { /* not kept */ }
    return { initialWorkingFolder: saved || workFolder };
}

/** Saves `controller`'s working folder whenever it changes, for getStartingFolder. */
function rememberFolder(controller: ChatController): () => void {
    let saved = controller.workingFolder;
    return controller.subscribe(() => {
        const folder = controller.workingFolder;
        if (folder === saved)
            return;
        saved = folder;
        try {
            if (folder)
                localStorage.setItem(FOLDER_KEY, folder);
            else
                localStorage.removeItem(FOLDER_KEY);
        } catch { /* not kept */ }
    });
}

/** Tracks Strataq's `data-theme` attribute on `<html>` so `<AgentChat>` switches light/dark live. */
function useStrataqTheme() {
    const readTheme = () => {
        const attr = document.documentElement.dataset.theme;
        return attr === 'dark' ? darkTheme : attr === 'light' ? lightTheme : autoTheme;
    };
    const [theme, setTheme] = useState(readTheme);
    useEffect(() => {
        const obs = new MutationObserver(() => setTheme(readTheme()));
        obs.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
        return () => obs.disconnect();
    }, []);
    return theme;
}

/** Extracts concurrent slot/batch capacity from `ServerStatus.model.info` for auto-title defaults. */
function getEngineConcurrency(info?: Record<string, number | string>): number {
    if (!info)
        return 1;
    const raw = info.slots ?? info.batch ?? info.max_batch ?? info.sessions;
    const num = typeof raw === 'number' ? raw : Number(raw);
    return Number.isFinite(num) && num > 0 ? num : 1;
}

function makeAuthHeaders(): Record<string, string> {
    const key = getApiKey();
    return key ? { Authorization: `Bearer ${key}` } : {};
}

/** Attaches the current Strataq API key on every request so changes on the About tab take effect live. */
function fetchWithApiKey(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
    const key = getApiKey();
    if (!key)
        return fetch(input, init);
    const headers = new Headers(init?.headers);
    if (!headers.has('Authorization'))
        headers.set('Authorization', `Bearer ${key}`);
    return fetch(input, { ...init, headers });
}

/** Routes Web-mode JS `fetch()` through Strataq's SSRF-guarded `/api/agent/fetch` CORS proxy. */
async function proxyWebFetch(url: string, init?: RequestInit): Promise<Response> {
    const headers: Record<string, string> = {};
    if (init?.headers) {
        new Headers(init.headers).forEach((v, k) => {
            headers[k] = v;
        });
    }
    return fetch('/api/agent/fetch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...makeAuthHeaders() },
        body: JSON.stringify({
            url,
            method: init?.method ?? 'GET',
            headers,
            body: typeof init?.body === 'string' ? init.body : undefined,
        }),
        signal: init?.signal,
    });
}

/** Host file context menu actions for App mode: Open in VS Code, Reveal in Explorer/Files, Copy full path. */
function makeDesktopFileActions(): FileContextAction[] {
    return [
        {
            id: 'open-vscode',
            label: t('Open in VS Code'),
            run: async (filePath, workingFolder) => {
                await callApi('POST', '/api/agent/open-vscode', { path: filePath, workingFolder });
            },
        },
        {
            id: 'reveal-file',
            label: t('Reveal in file manager'),
            run: async (filePath, workingFolder) => {
                await callApi('POST', '/api/agent/reveal-file', { path: filePath, workingFolder });
            },
        },
        {
            id: 'copy-full-path',
            label: t('Copy full path'),
            run: async (filePath, workingFolder) => {
                let full = filePath;
                if (workingFolder && !/^([a-z]:)?[\\/]/i.test(filePath)) {
                    const sep = workingFolder.includes('\\') ? '\\' : '/';
                    const rel = filePath.replace(/^[\\/]+/, '').replace(/[\\/]/g, sep);
                    full = `${workingFolder.replace(/[\\/]+$/, '')}${sep}${rel}`;
                }
                await navigator.clipboard?.writeText(full);
            },
        },
    ];
}

async function callStrataqMcpTool(name: string, args: Record<string, unknown>,
    signal?: AbortSignal): Promise<ToolCallResult> {
    const res = await fetch('/api/mcp/call', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...makeAuthHeaders() },
        body: JSON.stringify({ name, arguments: args }),
        signal,
    });
    const outcome = await res.json().catch(() => ({})) as Partial<ToolOutcome> & { error?: { message?: string } };
    if (!res.ok)
        return { ok: false, text: outcome.error?.message ?? `${res.status} ${res.statusText}` };
    return {
        ok: !!outcome.ok,
        text: outcome.text ?? '',
        ms: outcome.ms,
        truncated: outcome.truncated,
        pictures: outcome.pictures?.map(url => ({ url })),
    };
}

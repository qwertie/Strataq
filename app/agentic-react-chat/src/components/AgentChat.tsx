import React, { useEffect, useMemo, useState } from 'react';

import { useChatConfig, type FileEditorRenderProps } from '../config.js';
import { ChatController } from '../core/ChatController.js';
import { t } from '../i18n.js';
import { OverhangSplitPane } from '../layout/OverhangSplitPane.js';
import { SplitPane } from '../layout/SplitPane.js';
import { makeHtmlPreviewPlugin } from '../plugins/html-preview-plugin.js';
import { makeQuestionPlugin } from '../plugins/question-plugin.js';
import { reactive, useWatched } from '../reactivity.js';
import { cx } from '../styles.js';
import { themeProps, type ChatTheme } from '../theme.js';
import type {
    AgentHarness,
    FileContextAction,
    InferenceProvider,
    MarkdownRenderers,
    OutputPlugin,
    PanelTabBarProps,
    SystemPromptConfig,
    TextPostProcessor,
    ThreadStore,
    ToolPlugin,
} from '../types.js';
import { Composer } from './Composer.js';
import { FollowupQueue } from './FollowupQueue.js';
import { MessageList } from './MessageList.js';
import { RightPanel } from './RightPanel.js';
import { SettingsView } from './SettingsView.js';
import { ThreadList } from './ThreadList.js';

/** Props for `AgentChat`. */
export interface AgentChatProps {
    controller?: ChatController;
    /** Run the agent turns when there is no `controller` (see `ChatControllerOptions`). */
    harnesses?: readonly AgentHarness[];
    /** Shorthand for `harnesses: [makeApiHarness(provider)]`. */
    provider?: InferenceProvider;
    store?: ThreadStore;
    plugins?: readonly ToolPlugin[];
    systemPrompt?: SystemPromptConfig;
    autoTitle?: 'auto' | boolean;
    theme?: ChatTheme | string;
    initialSidebarOpen?: boolean;
    leftWidth?: number;
    chatMinWidth?: number;
    chatPreferredWidth?: number;
    rightMinWidth?: number;
    rightPreferredWidth?: number;
    emptyState?: React.ReactNode;
    placeholder?: string;
    markdownRenderers?: MarkdownRenderers;
    outputPlugins?: readonly OutputPlugin[];
    postProcessors?: readonly TextPostProcessor[];
    enableRepeatDetector?: boolean;
    renderPanelTabs?: (props: PanelTabBarProps) => React.ReactNode;
    renderFileEditor?: (props: FileEditorRenderProps) => React.ReactNode;
    fileContextActions?: readonly FileContextAction[];
    /** Builds the settings (shown in place of the conversation) from the built-in ones. */
    renderSettings?: (defaultItems: React.ReactNode) => React.ReactNode;
    /** Builds the thread list's footer tray from its built-in items (the Settings button). */
    renderThreadListFooter?: (defaultItems: React.ReactNode) => React.ReactNode;
    /** Builds what is pinned above the composer from the built-in `FollowupQueue`, e.g. to
     *  replace it with a custom view of `controller.followups`. */
    renderFollowups?: (defaultView: React.ReactNode) => React.ReactNode;
    className?: string;
    style?: React.CSSProperties;
}

/** Top-level chat shell combining thread sidebar, message list, composer, and right panel. */
export const AgentChat = reactive(function AgentChat(p: AgentChatProps) {
    if (!p.controller && !p.harnesses && !p.provider) {
        throw new Error('AgentChat requires a controller, harnesses or provider prop.');
    }

    const ownedController = useMemo(() => {
        if (p.controller) {
            return undefined;
        }
        return new ChatController({
            harnesses: p.harnesses,
            provider: p.provider,
            store: p.store,
            plugins: p.plugins ?? [makeQuestionPlugin(), makeHtmlPreviewPlugin()],
            systemPrompt: p.systemPrompt,
            autoTitle: p.autoTitle,
        });
    }, [p.controller, p.harnesses, p.provider, p.store]);

    const controller = useWatched(p.controller ?? ownedController!);
    const config = useChatConfig();
    const [sidebarOpen, setSidebarOpen] = useState(p.initialSidebarOpen ?? true);

    useEffect(() => {
        if (!ownedController) {
            return;
        }
        void ownedController.init();
        return () => {
            void ownedController.dispose();
        };
    }, [ownedController]);

    const followupQueue = <FollowupQueue controller={controller} />;
    const shellProps = themeProps(p.theme ?? config.theme, cx('arc-shell', p.className), p.style);

    const chatColumn = (
        <div className={cx('arc-chat-column', !sidebarOpen && 'arc-sidebar-closed')}>
            {controller.settingsOpen ? (
                <SettingsView controller={controller} renderSettings={p.renderSettings} />
            ) : <MessageList
                controller={controller}
                emptyState={p.emptyState}
                markdownRenderers={p.markdownRenderers}
                outputPlugins={p.outputPlugins}
                postProcessors={p.postProcessors}
                enableRepeatDetector={p.enableRepeatDetector}
                onClickPath={handleClickPath}
                onClickSymbol={handleClickSymbol}
                footer={(
                    <div className="arc-composer-dock">
                        {p.renderFollowups ? p.renderFollowups(followupQueue) : followupQueue}
                        <Composer
                            controller={controller}
                            placeholder={p.placeholder}
                            onOpenWorkspaceFiles={handleOpenWorkspaceFiles}
                        />
                    </div>
                )}
            />}
        </div>
    );

    const mainPane = (
        <OverhangSplitPane
            rightOpen={controller.rightPanelOpen}
            leftMinWidth={p.chatMinWidth ?? 240}
            leftPreferred={p.chatPreferredWidth ?? 600}
            rightMinWidth={p.rightMinWidth ?? 160}
            rightPreferred={p.rightPreferredWidth ?? 700}
            left={chatColumn}
            right={(
                <RightPanel
                    controller={controller}
                    renderPanelTabs={p.renderPanelTabs}
                    renderFileEditor={p.renderFileEditor}
                    fileContextActions={p.fileContextActions}
                />
            )}
        />
    );

    return (
        <div {...shellProps}>
            <div className="arc-sidebar-toggle-anchor">
                <button
                    type="button"
                    className="arc-icon-btn"
                    aria-label={sidebarOpen ? t('Hide sidebar') : t('Show sidebar')}
                    aria-expanded={sidebarOpen}
                    title={sidebarOpen ? t('Hide sidebar') : t('Show sidebar')}
                    onClick={() => setSidebarOpen(open => !open)}
                >
                    {config.icons.sidebarToggle}
                </button>
            </div>

            {sidebarOpen ? (
                <SplitPane primary="left" size={p.leftWidth ?? 240} minSize={170} maxSize={420}>
                    <ThreadList controller={controller} renderFooter={p.renderThreadListFooter} />
                    {mainPane}
                </SplitPane>
            ) : (
                mainPane
            )}
        </div>
    );

    function handleClickPath(path: string, line?: number) {
        controller.openPanelTab({
            id: `file:${path}`,
            kind: 'file',
            title: getBaseName(path),
            path,
            line,
            workingFolder: controller.workingFolder,
        });
    }

    function handleClickSymbol(symbol: string) {
        controller.openPanelTab({
            id: `search:${symbol}`,
            kind: 'search',
            title: t('Search: {q}', { q: symbol }),
            query: symbol,
            workingFolder: controller.workingFolder,
        });
    }

    function handleOpenWorkspaceFiles() {
        controller.openPanelTab({
            id: 'workspace-files',
            kind: 'workspace-files',
            title: t('Workspace files'),
            workingFolder: controller.workingFolder,
        });
    }
});

function getBaseName(path: string): string {
    const normalized = path.replace(/\\/g, '/');
    return normalized.split('/').pop() || path;
}

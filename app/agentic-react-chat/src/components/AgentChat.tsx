import React, { useEffect, useMemo, useState } from 'react';

import { useChatConfig, type FileEditorRenderProps } from '../config.js';
import { ArcViewModel } from '../core/ArcViewModel.js';
import { makeFilePane, makeSearchPane, makeWorkspaceFilesPane } from '../core/panes.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { t } from '../i18n.js';
import { OverhangSplitPane } from '../layout/OverhangSplitPane.js';
import { SplitPane } from '../layout/SplitPane.js';
import { makeHtmlPreviewPlugin } from '../plugins/html-preview-plugin.js';
import { makeQuestionPlugin } from '../plugins/question-plugin.js';
import { makeDefaultThreadListPlugins, type ThreadListPlugin } from '../plugins/thread-list-plugin.js';
import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';
import type { TerminalBackend } from '../terminals/terminal-types.js';
import { themeProps, type ChatTheme } from '../theme.js';
import type {
    AgentHarness,
    FileContextAction,
    InferenceProvider,
    MarkdownRenderers,
    OutputPlugin,
    PaneTabBarProps,
    SystemPromptConfig,
    TextPostProcessor,
    ThreadStore,
    ToolPlugin,
} from '../types.js';
import { BottomTray } from './BottomTray.js';
import { ChatToolbar } from './ChatToolbar.js';
import { Composer } from './Composer.js';
import { FollowupQueue } from './FollowupQueue.js';
import { ThreadTranscript } from './ThreadTranscript.js';
import { getBaseName, makeDefaultPaneKinds, type PaneKinds } from './pane-kinds.js';
import { RightPanel } from './RightPanel.js';
import { SettingsView, type SettingsTab } from './SettingsView.js';
import { ThreadList } from './ThreadList.js';

/** Props for `AgentChat`. */
export interface AgentChatProps {
    vm?: ArcViewModel;
    /** Run the agent turns when there is no `vm` (see `ArcViewModelOptions`). */
    harnesses?: readonly AgentHarness[];
    /** Shorthand for `harnesses: [makeApiHarness(provider)]`. */
    provider?: InferenceProvider;
    store?: ThreadStore;
    plugins?: readonly ToolPlugin[];
    systemPrompt?: SystemPromptConfig;
    autoTitle?: 'auto' | boolean;
    /** Opens shells for the user when there is no `vm` (`ArcViewModelOptions.terminals`). */
    terminals?: TerminalBackend;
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
    renderPaneTabs?: (props: PaneTabBarProps) => React.ReactNode;
    renderFileEditor?: (props: FileEditorRenderProps) => React.ReactNode;
    fileContextActions?: readonly FileContextAction[];
    /** Draws kinds of panes besides (or instead of) the built-in ones (`makeDefaultPaneKinds`). */
    paneKinds?: PaneKinds;
    /** Add sections, menu items, statuses and settings to the thread list (default:
     *  `makeDefaultThreadListPlugins()`); leave one out to disable it. */
    threadListPlugins?: readonly ThreadListPlugin[];
    /** Builds the General tab of the settings (shown in place of the conversation) from the
     *  built-in settings. */
    renderSettings?: (defaultItems: React.ReactNode) => React.ReactNode;
    /** Builds the tabs of the settings from the built-in ones (`SettingsViewProps.renderTabs`). */
    renderSettingsTabs?: (defaultTabs: SettingsTab[]) => SettingsTab[];
    /** Builds the thread list's footer tray from its built-in items (the Settings and Back
     *  buttons). */
    renderThreadListFooter?: (defaultItems: React.ReactNode) => React.ReactNode;
    /** Views of conversation types (`ThreadMeta.type`), besides the built-in `chat` and `settings`
     *  views; unknown types use the `chat` view. */
    conversationViews?: Readonly<Record<string, ConversationView>>;
    /** Builds what is pinned above the composer from the built-in `FollowupQueue`, e.g. to
     *  replace it with a custom view of `ThreadViewModel.followups`. */
    renderFollowups?: (defaultView: React.ReactNode) => React.ReactNode;
    className?: string;
    style?: React.CSSProperties;
}

/** Draws the selected conversation of some type in `AgentChat`. */
export type ConversationView = (thread: ThreadViewModel) => React.ReactNode;

const SETTINGS_ID = '__settings__';

/** Top-level chat shell combining thread sidebar, message list, composer, and right panel. */
export const AgentChat = reactive(function AgentChat(p: AgentChatProps) {
    if (!p.vm && !p.harnesses && !p.provider) {
        throw new Error('AgentChat requires a vm, harnesses or provider prop.');
    }

    const ownedVm = useMemo(() => {
        if (p.vm) {
            return undefined;
        }
        return new ArcViewModel({
            harnesses: p.harnesses,
            provider: p.provider,
            store: p.store,
            plugins: p.plugins ?? [makeQuestionPlugin(), makeHtmlPreviewPlugin()],
            systemPrompt: p.systemPrompt,
            autoTitle: p.autoTitle,
            terminals: p.terminals,
        });
    }, [p.vm, p.harnesses, p.provider, p.store, p.terminals]);

    const vm = p.vm ?? ownedVm!;
    const thread = vm.active;
    const defaultThreadListPlugins = useMemo(makeDefaultThreadListPlugins, []);
    const threadListPlugins = p.threadListPlugins ?? defaultThreadListPlugins;
    const config = useChatConfig();
    const [sidebarOpen, setSidebarOpen] = useState(p.initialSidebarOpen ?? true);
    const [trayHeight, setTrayHeight] = useState(240);

    useEffect(() => {
        if (!ownedVm) {
            return;
        }
        void ownedVm.init();
        return () => {
            void ownedVm.dispose();
        };
    }, [ownedVm]);

    const paneKinds = useMemo(
        () => ({
            ...makeDefaultPaneKinds({ renderFileEditor: p.renderFileEditor, fileContextActions: p.fileContextActions }),
            ...p.paneKinds,
        }),
        [p.renderFileEditor, p.fileContextActions, p.paneKinds],
    );
    const shellProps = themeProps(p.theme ?? config.theme, cx('arc-shell', p.className), p.style);
    const views: Record<string, ConversationView> = {
        chat: chatThread => (
            <ThreadTranscript
                thread={chatThread}
                emptyState={p.emptyState}
                markdownRenderers={p.markdownRenderers}
                outputPlugins={p.outputPlugins}
                postProcessors={p.postProcessors}
                enableRepeatDetector={p.enableRepeatDetector}
                onClickPath={(path, line) => chatThread.panes.open(makeFilePane(path, getBaseName(path),
                    { line, workingFolder: chatThread.workingFolder }))}
                onClickSymbol={symbol => chatThread.panes.open(makeSearchPane(symbol, t('Search: {q}', { q: symbol }),
                    chatThread.workingFolder))}
                header={<ChatToolbar thread={chatThread} />}
                footer={(
                    <div className="arc-composer-dock">
                        {p.renderFollowups
                            ? p.renderFollowups(<FollowupQueue thread={chatThread} />)
                            : <FollowupQueue thread={chatThread} />}
                        <Composer
                            thread={chatThread}
                            placeholder={p.placeholder}
                            onOpenWorkspaceFiles={() => chatThread.panes.open(
                                makeWorkspaceFilesPane(t('Workspace files'), chatThread.workingFolder))}
                        />
                    </div>
                )}
            />
        ),
        settings: () => (
            <SettingsView vm={vm} threadListPlugins={threadListPlugins}
                renderSettings={p.renderSettings} renderTabs={p.renderSettingsTabs} />
        ),
        ...p.conversationViews,
    };

    // The tray follows the conversation as a sibling, so opening it doesn't remount the conversation
    const chatColumn = (
        <div className={cx('arc-chat-column', !sidebarOpen && 'arc-sidebar-closed')}>
            {thread && (views[thread.type] ?? views.chat)(thread)}
            {thread?.isBottomTrayOpen && (
                <SplitPane primary="bottom" noContainer size={{ get: () => trayHeight, set: setTrayHeight }}
                    minSize={80}>
                    {null}
                    <BottomTray thread={thread} paneKinds={paneKinds} renderPaneTabs={p.renderPaneTabs} />
                </SplitPane>
            )}
        </div>
    );

    const mainPane = (
        <OverhangSplitPane
            rightOpen={!!thread?.panes.isOpen('right')}
            leftMinWidth={p.chatMinWidth ?? 240}
            leftPreferred={p.chatPreferredWidth ?? 600}
            rightMinWidth={p.rightMinWidth ?? 160}
            rightPreferred={p.rightPreferredWidth ?? 700}
            left={chatColumn}
            right={thread && <RightPanel thread={thread} paneKinds={paneKinds} renderPaneTabs={p.renderPaneTabs} />}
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
                    <ThreadList vm={vm} plugins={threadListPlugins}
                        renderFooter={renderThreadListFooter} />
                    {mainPane}
                </SplitPane>
            ) : (
                mainPane
            )}
        </div>
    );

    function renderThreadListFooter(backButton: React.ReactNode) {
        const items = (
            <>
                <button
                    type="button"
                    className="arc-icon-btn"
                    title={t('Settings')}
                    aria-label={t('Settings')}
                    aria-pressed={thread?.type === 'settings'}
                    onClick={handleOpenSettings}
                >
                    {config.icons.settings}
                </button>
                {backButton}
            </>
        );
        return p.renderThreadListFooter ? p.renderThreadListFooter(items) : items;
    }

    function handleOpenSettings() {
        void vm.openUnlisted({ id: SETTINGS_ID, title: t('Settings'), type: 'settings' });
    }
});


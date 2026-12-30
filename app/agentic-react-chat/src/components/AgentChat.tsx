import { c, m } from '@loyc/hydral/react';
import React, { useEffect, useMemo, useState } from 'react';

import { useChatConfig, useShellProps, type FileEditorRenderProps } from '../config.js';
import type { ArcEngine } from '../core/ArcEngine.js';
import { ArcViewModel } from '../core/ArcViewModel.js';
import { makeFilePane, makeSearchPane, makeWorkspaceFilesPane } from '../core/panes.js';
import { OverhangSplitPane } from '../layout/OverhangSplitPane.js';
import { SplitPane } from '../layout/SplitPane.js';
import { makeHousekeepingPlugin } from '../plugins/housekeeping-plugin.js';
import { makeHtmlPreviewPlugin } from '../plugins/html-preview-plugin.js';
import { makeQuestionPlugin } from '../plugins/question-plugin.js';
import { makeDefaultThreadListPlugins, type ThreadListPlugin } from '../plugins/thread-list-plugin.js';
import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';
import type { TerminalBackend } from '../terminals/terminal-types.js';
import type { ChatTheme } from '../theme.js';
import { t } from '../translation.js';
import type {
    AgentHarness,
    FileContextAction,
    InferenceProvider,
    MarkdownRenderers,
    OutputPlugin,
    PaneTabBarProps,
    SystemPromptConfig,
    ThreadStore,
    ToolPlugin,
    TranscriptDecorator,
} from '../types.js';
import { ChatToolbar } from './ChatToolbar.js';
import { ConversationArea, type ConversationAreaProps, type ConversationView } from './ConversationArea.js';
import { FollowupQueue } from './FollowupQueue.js';
import { LeftSidebar } from './LeftSidebar.js';
import { getBaseName, makeDefaultPaneKinds, type PaneKinds } from './pane-kinds.js';
import { PromptArea } from './PromptArea.js';
import { RightSidebar } from './RightSidebar.js';
import { SettingsToolbar } from './SettingsToolbar.js';
import { SettingsView, type SettingsTab } from './SettingsView.js';
import { ThreadTranscript } from './ThreadTranscript.js';

/** Props for `AgentChat`. */
export interface AgentChatProps {
    vm?: ArcViewModel;
    /** Keeps the conversations and runs the agents when there is no `vm`, e.g. a `RemoteEngine`. */
    engine?: ArcEngine;
    /** Run the agent turns when there is no `vm` or `engine` (see `ArcViewModelOptions`). */
    harnesses?: readonly AgentHarness[];
    /** Shorthand for `harnesses: [makeApiHarness(provider)]`. */
    provider?: InferenceProvider;
    store?: ThreadStore;
    /** The conversation's plugins when there is no `vm` (default: `makeQuestionPlugin`,
     *  `makeHtmlPreviewPlugin` and `makeHousekeepingPlugin`). */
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
    decorators?: readonly TranscriptDecorator[];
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
    /** Builds the `SettingsToolbar` from its built-in items (the Settings and Back buttons). */
    renderSettingsToolbar?: (defaultItems: React.ReactNode) => React.ReactNode;
    /** Views of conversation types (`ThreadMeta.type`), besides the built-in `chat` and `settings`
     *  views; unknown types use the `chat` view. */
    conversationViews?: Readonly<Record<string, ConversationView>>;
    /** Builds what is pinned above the prompt area from the built-in `FollowupQueue`, e.g. to
     *  replace it with a custom view of `ThreadViewModel.followups`. */
    renderFollowups?: (defaultView: React.ReactNode) => React.ReactNode;
    className?: string;
    style?: React.CSSProperties;
}

const SETTINGS_ID = '__settings__';

/** Top-level chat shell combining the `LeftSidebar`, the `ConversationArea` (with its
 *  `BottomTray`) and the `RightSidebar`. */
export const AgentChat = reactive(function AgentChat(p: AgentChatProps) {
    if (!p.vm && !p.engine && !p.harnesses && !p.provider) {
        throw new Error('AgentChat requires a vm, engine, harnesses or provider prop.');
    }

    const ownedVm = useMemo(() => {
        if (p.vm) {
            return undefined;
        }
        return new ArcViewModel({
            engine: p.engine,
            harnesses: p.harnesses,
            provider: p.provider,
            store: p.store,
            plugins: p.plugins ?? [makeQuestionPlugin(), makeHtmlPreviewPlugin(), makeHousekeepingPlugin()],
            systemPrompt: p.systemPrompt,
            autoTitle: p.autoTitle,
            terminals: p.terminals,
        });
    }, [p.vm, p.engine, p.harnesses, p.provider, p.store, p.terminals]);

    const vm = p.vm ?? ownedVm!;
    const thread = vm.active;
    const defaultThreadListPlugins = useMemo(makeDefaultThreadListPlugins, []);
    const threadListPlugins = p.threadListPlugins ?? defaultThreadListPlugins;
    const config = useChatConfig();
    const [sidebarOpen, setSidebarOpen] = useState(p.initialSidebarOpen ?? true);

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
    const shellProps = useShellProps(p);
    const views: ConversationAreaProps['views'] = {
        chat: chatThread => (
            <ThreadTranscript
                thread={chatThread}
                emptyState={p.emptyState}
                markdownRenderers={p.markdownRenderers}
                outputPlugins={p.outputPlugins}
                decorators={p.decorators}
                enableRepeatDetector={p.enableRepeatDetector}
                onClickPath={(path, line) => chatThread.panes.open(makeFilePane(path, getBaseName(path),
                    { line, workingFolder: chatThread.workingFolder }))}
                onClickSymbol={symbol => chatThread.panes.open(makeSearchPane(symbol, t('Search: {q}', { q: symbol }),
                    chatThread.workingFolder))}
                header={<ChatToolbar thread={chatThread} />}
                footer={(
                    <c.Div className="arc-prompt-area-dock">
                        {p.renderFollowups
                            ? p.renderFollowups(<FollowupQueue thread={chatThread} />)
                            : <FollowupQueue thread={chatThread} />}
                        <PromptArea
                            thread={chatThread}
                            placeholder={p.placeholder}
                            onOpenWorkspaceFiles={() => chatThread.panes.open(
                                makeWorkspaceFilesPane(t('Workspace files'), chatThread.workingFolder))}
                        />
                    </c.Div>
                )}
            />
        ),
        settings: () => (
            <SettingsView vm={vm} threadListPlugins={threadListPlugins}
                renderSettings={p.renderSettings} renderTabs={p.renderSettingsTabs} />
        ),
        ...p.conversationViews,
    };


    const mainPane = (
        <OverhangSplitPane
            rightOpen={!!thread?.panes.isOpen('right')}
            leftMinWidth={p.chatMinWidth ?? 240}
            leftPreferred={p.chatPreferredWidth ?? 600}
            rightMinWidth={p.rightMinWidth ?? 160}
            rightPreferred={p.rightPreferredWidth ?? 700}
            left={(
                <ConversationArea thread={thread} views={views} paneKinds={paneKinds}
                    renderPaneTabs={p.renderPaneTabs} className={cx(!sidebarOpen && 'arc-sidebar-closed')} />
            )}
            right={thread && <RightSidebar thread={thread} paneKinds={paneKinds} renderPaneTabs={p.renderPaneTabs} />}
        />
    );

    return (
        <c.Div {...shellProps}>
            <c.Div className="arc-sidebar-toggle-anchor">
                <m.Button
                    className="arc-icon-btn"
                    aria-label={sidebarOpen ? t('Hide sidebar') : t('Show sidebar')}
                    aria-expanded={sidebarOpen}
                    title={sidebarOpen ? t('Hide sidebar') : t('Show sidebar')}
                    onClick={() => setSidebarOpen(open => !open)}
                >
                    {config.icons.sidebarToggle}
                </m.Button>
            </c.Div>

            {sidebarOpen ? (
                <SplitPane primary="left" size={p.leftWidth ?? 240} minSize={170} maxSize={420}>
                    <LeftSidebar vm={vm} plugins={threadListPlugins} toolbar={(
                        <SettingsToolbar vm={vm} onOpenSettings={handleOpenSettings}
                            isSettingsOpen={thread?.type === 'settings'} renderItems={p.renderSettingsToolbar} />
                    )} />
                    {mainPane}
                </SplitPane>
            ) : (
                mainPane
            )}
        </c.Div>
    );

    function handleOpenSettings() {
        void vm.openUnlisted({ id: SETTINGS_ID, title: t('Settings'), type: 'settings' });
    }
});


import React from 'react';

import { useChatConfig, type FileEditorRenderProps } from '../config.js';
import type { ChatController } from '../core/ChatController.js';
import { t } from '../i18n.js';
import { reactive, useWatched } from '../reactivity.js';
import { cx } from '../styles.js';
import type { FileContextAction, PanelTab, PanelTabBarProps } from '../types.js';
import { FileEditorTab } from './FileEditorTab.js';
import { HtmlSidebar } from './HtmlSidebar.js';
import { SearchTab } from './SearchTab.js';
import { WorkspaceFilesPanel } from './WorkspaceFilesPanel.js';

/** Props for `RightPanel`. */
export interface RightPanelProps {
    controller: ChatController;
    renderPanelTabs?: (props: PanelTabBarProps) => React.ReactNode;
    renderTabContent?(tab: PanelTab): React.ReactNode;
    renderFileEditor?: (props: FileEditorRenderProps) => React.ReactNode;
    fileContextActions?: readonly FileContextAction[];
    className?: string;
    style?: React.CSSProperties;
}

/** Tabbed right panel hosting HTML previews, file editors, workspace search, and file manager. */
export const RightPanel = reactive(function RightPanel(p: RightPanelProps) {
    const controller = useWatched(p.controller);
    const config = useChatConfig();

    const tabs = controller.panelTabs;
    const activeTab = tabs.find(tab => tab.id === controller.activePanelTabId) ?? tabs[0];
    const renderTabs = p.renderPanelTabs ?? config.renderPanelTabs ?? DefaultPanelTabBar;

    return (
        <div className={cx('arc-right-panel', p.className)} style={p.style}>
            {renderTabs({
                tabs,
                activeTabId: activeTab?.id,
                onSelect: tabId => controller.selectPanelTab(tabId),
                onClose: tabId => controller.closePanelTab(tabId),
            })}

            <div className="arc-right-panel-body">
                {activeTab ? renderActiveTab(activeTab) : null}
            </div>
        </div>
    );

    function renderActiveTab(tab: PanelTab): React.ReactNode {
        const workingFolder = tab.workingFolder ?? controller.workingFolder;
        switch (tab.kind) {
            case 'html':
                return (
                    <HtmlSidebar
                        key={tab.id}
                        path={tab.path ?? ''}
                        workingFolder={workingFolder}
                        workspace={controller.workspace}
                        title={tab.title}
                    />
                );
            case 'file':
                return (
                    <FileEditorTab
                        key={tab.id}
                        path={tab.path ?? ''}
                        line={tab.line}
                        workingFolder={workingFolder}
                        workspace={controller.workspace}
                        renderFileEditor={p.renderFileEditor}
                        fileContextActions={p.fileContextActions}
                    />
                );
            case 'search':
                return (
                    <SearchTab
                        key={tab.id}
                        initialQuery={tab.query ?? ''}
                        workingFolder={workingFolder}
                        workspace={controller.workspace}
                        renderFileEditor={p.renderFileEditor}
                        fileContextActions={p.fileContextActions}
                    />
                );
            case 'workspace-files':
                if (!controller.workspace) {
                    return (
                        <div className="arc-error" style={panelErrorStyle}>
                            {t('No workspace configured.')}
                        </div>
                    );
                }
                return (
                    <WorkspaceFilesPanel
                        key={tab.id}
                        workspace={controller.workspace}
                        onOpenFile={handleOpenFile}
                        onOpenHtml={handleOpenHtml}
                    />
                );
            default:
                return p.renderTabContent?.(tab) ?? null;
        }
    }

    function handleOpenFile(path: string) {
        controller.openPanelTab({
            id: `file:${path}`,
            kind: 'file',
            title: getBaseName(path),
            path,
            workingFolder: controller.workingFolder,
        });
    }

    function handleOpenHtml(path: string) {
        controller.openPanelTab({
            id: `html:${path}`,
            kind: 'html',
            title: getBaseName(path),
            path,
            workingFolder: controller.workingFolder,
        });
    }
});

function DefaultPanelTabBar(p: PanelTabBarProps): React.ReactNode {
    return (
        <div className="arc-tab-bar" role="tablist">
            {p.tabs.map(tab => {
                const isActive = tab.id === p.activeTabId;
                return (
                    <div
                        key={tab.id}
                        role="tab"
                        tabIndex={isActive ? 0 : -1}
                        aria-selected={isActive}
                        className={cx('arc-tab', isActive && 'arc-active')}
                        onClick={() => p.onSelect(tab.id)}
                        onKeyDown={event => {
                            if (event.target === event.currentTarget && (event.key === 'Enter' || event.key === ' ')) {
                                event.preventDefault();
                                p.onSelect(tab.id);
                            }
                        }}
                    >
                        <span className="arc-tab-title" title={tab.title}>
                            {tab.title}
                        </span>
                        <button
                            type="button"
                            className="arc-tab-close"
                            aria-label={t('Close {title}', { title: tab.title })}
                            onClick={event => {
                                event.stopPropagation();
                                p.onClose(tab.id);
                            }}
                        >
                            ×
                        </button>
                    </div>
                );
            })}
        </div>
    );
}

const panelErrorStyle: React.CSSProperties = {
    margin: 10,
};

function getBaseName(path: string): string {
    const normalized = path.replace(/\\/g, '/');
    return normalized.split('/').pop() || path;
}

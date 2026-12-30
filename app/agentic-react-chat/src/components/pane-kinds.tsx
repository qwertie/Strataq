import { c } from '@loyc/hydral/react';
import React from 'react';

import type { FileEditorRenderProps } from '../config.js';
import {
    makeFilePane, makeHtmlPane, type FilePaneData, type HtmlPaneData, type SearchPaneData, type SubagentPaneData,
    type TerminalPaneData, type WorkspaceFilesPaneData,
} from '../core/panes.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { t } from '../translation.js';
import type { FileContextAction, Pane } from '../types.js';
import { TerminalView } from '../widgets/TerminalView.js';
import { FileEditorTab } from './FileEditorTab.js';
import { HtmlSidebar } from './HtmlSidebar.js';
import { SearchTab } from './SearchTab.js';
import { SubagentTab } from './SubagentTab.js';
import { WorkspaceFilesPanel } from './WorkspaceFilesPanel.js';

/** Draws a pane of one kind, beside conversation `thread`. */
export type PaneRenderer = (pane: Pane, thread: ThreadViewModel) => React.ReactNode;

/** What draws each kind of pane (`Pane.kind`). */
export type PaneKinds = Readonly<Record<string, PaneRenderer>>;

/** Options for `makeDefaultPaneKinds`. */
export interface DefaultPaneKindsOptions {
    renderFileEditor?: (props: FileEditorRenderProps) => React.ReactNode;
    fileContextActions?: readonly FileContextAction[];
}

/** Makes the renderers of the built-in kinds of panes: `'html'`, `'file'`, `'search'`,
 *  `'workspace-files'`, `'subagent'` and `'terminal'` (see `core/panes.ts` for their data). */
export function makeDefaultPaneKinds(options: DefaultPaneKindsOptions = {}): PaneKinds {
    return {
        html: (pane, thread) => {
            const data = pane.data as HtmlPaneData;
            return (
                <HtmlSidebar key={pane.id} path={data.path} workingFolder={data.workingFolder ?? thread.workingFolder}
                    workspace={thread.vm.workspace} title={pane.title} />
            );
        },
        file: (pane, thread) => {
            const data = pane.data as FilePaneData;
            return (
                <FileEditorTab key={pane.id} path={data.path} line={data.line}
                    workingFolder={data.workingFolder ?? thread.workingFolder} workspace={thread.vm.workspace}
                    renderFileEditor={options.renderFileEditor} fileContextActions={options.fileContextActions} />
            );
        },
        search: (pane, thread) => {
            const data = pane.data as SearchPaneData;
            return (
                <SearchTab key={pane.id} initialQuery={data.query}
                    workingFolder={data.workingFolder ?? thread.workingFolder} workspace={thread.vm.workspace}
                    renderFileEditor={options.renderFileEditor} fileContextActions={options.fileContextActions} />
            );
        },
        'workspace-files': (pane, thread) => {
            const workspace = thread.vm.workspace;
            const folder = (pane.data as WorkspaceFilesPaneData | undefined)?.workingFolder ?? thread.workingFolder;
            const data = { workingFolder: folder };
            return workspace ? (
                <WorkspaceFilesPanel key={pane.id} workspace={workspace}
                    onOpenFile={path => thread.panes.open(makeFilePane(path, getBaseName(path), data))}
                    onOpenHtml={path => thread.panes.open(makeHtmlPane(path, getBaseName(path), data))} />
            ) : (
                <c.Div className="arc-error" style={{ margin: 10 }}>{t('No workspace configured.')}</c.Div>
            );
        },
        subagent: (pane, thread) => (
            <SubagentTab key={pane.id} vm={thread.vm} threadId={(pane.data as SubagentPaneData).threadId} />
        ),
        terminal: (pane, thread) => {
            const terminals = thread.vm.terminals;
            const folder = (pane.data as TerminalPaneData | undefined)?.workingFolder ?? thread.workingFolder;
            return terminals && (
                <TerminalView key={pane.id} backend={terminals} terminalId={pane.id} cwd={folder}
                    takeInitialInput={() => thread.takeTerminalInput(pane.id)} />
            );
        },
    };
}

/** Gets the last segment of `path`. */
export function getBaseName(path: string): string {
    const normalized = path.replace(/\\/g, '/');
    return normalized.split('/').pop() || path;
}

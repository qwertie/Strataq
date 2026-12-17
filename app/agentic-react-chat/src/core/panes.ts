import type { Pane, PanePlacement } from '../types.js';

// The kinds of panes built into `AgentChat`, and the data each one needs. Apps add their own kinds
// (`AgentChatProps.paneKinds`) with whatever data they like.

/** `data` of a `'file'` pane: a file to edit. */
export interface FilePaneData {
    path: string;
    line?: number;
    workingFolder?: string;
}

/** `data` of an `'html'` pane: an HTML file to preview. */
export interface HtmlPaneData {
    path: string;
    workingFolder?: string;
    /** `HtmlFileLink.id` of the link that opened it. */
    linkId?: string;
}

/** `data` of a `'search'` pane: a search of the workspace. */
export interface SearchPaneData {
    query: string;
    workingFolder?: string;
}

/** `data` of a `'workspace-files'` pane, which lists the workspace's files. */
export interface WorkspaceFilesPaneData {
    workingFolder?: string;
}

/** `data` of a `'terminal'` pane, whose id names its terminal. */
export interface TerminalPaneData {
    workingFolder?: string;
}

/** `data` of a `'subagent'` pane: a subagent's conversation. */
export interface SubagentPaneData {
    threadId: string;
}

export function makeFilePane(path: string, title: string, data: Omit<FilePaneData, 'path'> = {}): Pane<FilePaneData> {
    return { id: `file:${path}`, kind: 'file', title, data: { path, ...data } };
}

export function makeHtmlPane(path: string, title: string, data: Omit<HtmlPaneData, 'path'> = {}): Pane<HtmlPaneData> {
    return { id: `html:${path}`, kind: 'html', title, data: { path, ...data } };
}

export function makeSearchPane(query: string, title: string, workingFolder?: string): Pane<SearchPaneData> {
    return { id: `search:${query}`, kind: 'search', title, data: { query, workingFolder } };
}

export function makeWorkspaceFilesPane(title: string, workingFolder?: string): Pane<WorkspaceFilesPaneData> {
    return { id: 'workspace-files', kind: 'workspace-files', title, data: { workingFolder } };
}

export function makeTerminalPane(
    id: string,
    title: string,
    workingFolder?: string,
    placement?: PanePlacement,
): Pane<TerminalPaneData> {
    return { id, kind: 'terminal', title, placement, data: { workingFolder } };
}

export function makeSubagentPane(threadId: string, title: string): Pane<SubagentPaneData> {
    return { id: `subagent:${threadId}`, kind: 'subagent', title, data: { threadId } };
}

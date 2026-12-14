import { TreeList, type TreeItemProps } from 'datatable-tree';
import React, { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';

import { useChatConfig } from '../config.js';
import type { ChatController } from '../core/ChatController.js';
import { t } from '../i18n.js';
import { reactive, useWatched } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import type { ThreadMeta, ThreadSearchHit } from '../types.js';

/** Props for `ThreadList`. */
export interface ThreadListProps {
    controller: ChatController;
    className?: string;
    style?: React.CSSProperties;
    /** Builds the footer tray from its built-in items (default: just those, i.e. the Settings
     *  button). */
    renderFooter?: (defaultItems: ReactNode) => ReactNode;
}

/** A row of a thread tree: the unsent draft, a working folder (when grouping) or a thread. */
type ThreadNode =
    | { kind: 'draft' }
    | { kind: 'folder'; path: string; settled: boolean; threads: ThreadMeta[] }
    | { kind: 'thread'; thread: ThreadMeta };

const DRAFT_KEY = '__new__';

interface ContextMenuState {
    threadId: string;
    x: number;
    y: number;
}

/** Sidebar listing threads with full-conversation search, inline rename, a right-click context
 *  menu (Settle, Rename, Archive, Delete) and a Settings button. Active and settled threads go in
 *  two `TreeList`s, which group them under working folders if `controller.groupByFolder`, and
 *  which share one selection: the active thread (none while settings are open). */
export const ThreadList = reactive(function ThreadList(p: ThreadListProps) {
    const controller = useWatched(p.controller);
    const { icons } = useChatConfig();

    const [menu, setMenu] = useState<ContextMenuState | undefined>(undefined);
    const [renamingId, setRenamingId] = useState<string | undefined>(undefined);
    const [renameDraft, setRenameDraft] = useState('');
    const [collapsedFolders, setCollapsedFolders] = useState<ReadonlySet<string>>(new Set());
    const menuRef = useRef<HTMLDivElement>(null);
    const renameInputRef = useRef<HTMLInputElement>(null);
    const renameCancelledRef = useRef(false);

    const hasSearch = controller.searchQuery.trim().length > 0;

    const hitByThreadId = useMemo(() => {
        const map = new Map<string, ThreadSearchHit>();
        for (const hit of controller.searchHits) {
            map.set(hit.threadId, hit);
        }
        return map;
    }, [controller.searchHits]);

    const visibleThreads = useMemo(() => {
        if (!hasSearch) {
            return controller.threads;
        }
        return controller.threads.filter(thread => hitByThreadId.has(thread.id));
    }, [controller.threads, hasSearch, hitByThreadId]);

    const activeThreads = useMemo(
        () => visibleThreads.filter(thread => !thread.settled),
        [visibleThreads],
    );
    const settledThreads = useMemo(
        () => visibleThreads.filter(thread => Boolean(thread.settled)),
        [visibleThreads],
    );

    const activeNodes = useMemo(
        () => makeThreadNodes(activeThreads, controller.groupByFolder, false),
        [activeThreads, controller.groupByFolder],
    );
    const settledNodes = useMemo(
        () => makeThreadNodes(settledThreads, controller.groupByFolder, true),
        [settledThreads, controller.groupByFolder],
    );
    // One set for the TreeLists' lifetime, since a new one would remount all their rows
    const [expandedFolders] = useState(() => new Set<string>());
    expandedFolders.clear();
    for (const node of [...activeNodes, ...settledNodes]) {
        if (!collapsedFolders.has(getNodeKey(node))) {
            expandedFolders.add(getNodeKey(node));
        }
    }

    const selectedKey = controller.settingsOpen ? undefined : controller.activeThreadId ?? DRAFT_KEY;
    const selection = useMemo(() => new Set(selectedKey ? [selectedKey] : []), [selectedKey]);

    useEffect(() => {
        if (!menu) {
            return;
        }
        document.addEventListener('mousedown', handlePointerDown);
        document.addEventListener('keydown', handleEscape);
        return () => {
            document.removeEventListener('mousedown', handlePointerDown);
            document.removeEventListener('keydown', handleEscape);
        };

        function handlePointerDown(event: MouseEvent) {
            if (
                menuRef.current
                && event.target instanceof Node
                && !menuRef.current.contains(event.target)
            ) {
                setMenu(undefined);
            }
        }

        function handleEscape(event: KeyboardEvent) {
            if (event.key === 'Escape') {
                setMenu(undefined);
            }
        }
    }, [menu]);

    useEffect(() => {
        if (renamingId && renameInputRef.current) {
            renameInputRef.current.focus();
            renameInputRef.current.select();
        }
    }, [renamingId]);

    const isDraftMenu = menu?.threadId === DRAFT_KEY;
    const menuThread = menu && !isDraftMenu
        ? controller.threads.find(thread => thread.id === menu.threadId)
        : undefined;
    const isMenuThreadBusy = Boolean(
        menuThread && controller.isThreadBusy(menuThread.id),
    );
    const showDraftRow = controller.hasNewConversationDraft;
    const settingsButton = (
        <button
            type="button"
            className="arc-icon-btn"
            title={t('Settings')}
            aria-label={t('Settings')}
            aria-pressed={controller.settingsOpen}
            onClick={() => controller.openSettings()}
        >
            {icons.settings}
        </button>
    );

    return (
        <aside {...makePartProps(p, 'arc-thread-list')} aria-label={t('Conversations')}>
            <div className="arc-thread-list-head">
                <input
                    className="arc-thread-search"
                    type="search"
                    value={controller.searchQuery}
                    placeholder={t('Search chats...')}
                    aria-label={t('Search chats')}
                    onChange={e => void controller.setSearchQuery(e.target.value)}
                />
                <button
                    type="button"
                    className="arc-icon-btn"
                    title={t('New chat')}
                    aria-label={t('New chat')}
                    onClick={() => controller.startNewConversation()}
                >
                    {icons.newChat}
                </button>
            </div>

            <div className="arc-thread-items" role="list">
                {visibleThreads.length === 0 && !showDraftRow ? (
                    <div className="arc-thread-meta" style={{ padding: '12px 8px' }}>
                        {hasSearch ? t('No matching chats') : t('No chats yet')}
                    </div>
                ) : (
                    <>
                        {renderTree(showDraftRow ? [{ kind: 'draft' }, ...activeNodes] : activeNodes)}
                        {settledNodes.length > 0 && (
                            <>
                                <div className="arc-thread-divider">{t('Settled')}</div>
                                {renderTree(settledNodes)}
                            </>
                        )}
                    </>
                )}
            </div>

            <div className="arc-thread-list-foot">
                {p.renderFooter ? p.renderFooter(settingsButton) : settingsButton}
            </div>

            {menu && isDraftMenu && (
                <div
                    ref={menuRef}
                    className="arc-context-menu"
                    role="menu"
                    style={{ left: menu.x, top: menu.y }}
                >
                    <button
                        type="button"
                        role="menuitem"
                        className="arc-context-menu-item arc-danger"
                        onClick={() => {
                            setMenu(undefined);
                            controller.discardNewConversationDraft();
                        }}
                    >
                        {t('Discard draft')}
                    </button>
                </div>
            )}

            {menu && menuThread && (
                <div
                    ref={menuRef}
                    className="arc-context-menu"
                    role="menu"
                    aria-label={t('Thread actions')}
                    style={{ left: menu.x, top: menu.y }}
                >
                    <button
                        type="button"
                        role="menuitem"
                        className="arc-context-menu-item"
                        disabled={isMenuThreadBusy}
                        onClick={() => handleToggleSettled(menuThread)}
                    >
                        {menuThread.settled ? t('Unsettle') : t('Settle')}
                    </button>
                    <button
                        type="button"
                        role="menuitem"
                        className="arc-context-menu-item"
                        disabled={isMenuThreadBusy}
                        onClick={() => handleStartRename(menuThread)}
                    >
                        {t('Rename')}
                    </button>
                    <button
                        type="button"
                        role="menuitem"
                        className="arc-context-menu-item"
                        disabled={isMenuThreadBusy}
                        onClick={() => handleArchive(menuThread)}
                    >
                        {menuThread.archived ? t('Unarchive') : t('Archive')}
                    </button>
                    <button
                        type="button"
                        role="menuitem"
                        className="arc-context-menu-item arc-danger"
                        disabled={isMenuThreadBusy}
                        onClick={() => handleDelete(menuThread)}
                    >
                        {t('Delete')}
                    </button>
                </div>
            )}
        </aside>
    );

    function renderTree(nodes: ThreadNode[]) {
        return (
            <TreeList<ThreadNode, string>
                className="arc-thread-tree"
                style={{ overflow: 'visible' }}
                list={nodes}
                getChildren={getChildNodes}
                getKey={getNodeKey}
                getSelKey={getNodeKey}
                selection={selection}
                selMode="noSelect"
                expandedParents={expandedFolders}
                renderTreeIndent={renderIndent}
                onClickItem={node => handleClickNode(node.item)}
                renderItem={(node, props) => renderNode(node.item, Boolean(props.isSelected))}
            />
        );
    }

    function renderNode(node: ThreadNode, isSelected: boolean) {
        if (node.kind === 'thread') {
            return renderThreadRow(node.thread, isSelected);
        }
        if (node.kind === 'folder') {
            const isExpanded = expandedFolders.has(getNodeKey(node));
            return (
                <button type="button" className="arc-thread-folder" title={node.path || undefined}
                    aria-expanded={isExpanded}>
                    <span className="arc-thread-folder-arrow">{isExpanded ? '▾' : '▸'}</span>
                    <span className="arc-thread-title">{getBaseName(node.path) || t('No folder')}</span>
                    <span className="arc-thread-meta">{node.threads.length}</span>
                </button>
            );
        }
        return (
            <div
                role="listitem"
                tabIndex={0}
                aria-current={isSelected ? 'true' : undefined}
                className={cx('arc-thread-item arc-thread-draft', isSelected && 'arc-active')}
                data-thread-id={DRAFT_KEY}
                onKeyDown={e => {
                    if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        controller.startNewConversation();
                    }
                }}
                onContextMenu={e => {
                    e.preventDefault();
                    setMenu({ threadId: DRAFT_KEY, x: e.clientX, y: e.clientY });
                }}
            >
                <div className="arc-thread-title">{t('New conversation')}</div>
                <div className="arc-thread-meta">
                    <span>{controller.newConversationDraftPreview || t('Unsent draft')}</span>
                </div>
            </div>
        );
    }

    function handleClickNode(node: ThreadNode) {
        if (node.kind === 'draft') {
            controller.startNewConversation();
        } else if (node.kind === 'folder') {
            const key = getNodeKey(node);
            const next = new Set(collapsedFolders);
            if (!next.delete(key)) {
                next.add(key);
            }
            setCollapsedFolders(next);
        } else if (renamingId !== node.thread.id) {
            void controller.selectThread(node.thread.id);
        }
    }

    function renderThreadRow(thread: ThreadMeta, isActive: boolean) {
        const isRenaming = renamingId === thread.id;
        const hit = hasSearch ? hitByThreadId.get(thread.id) : undefined;
        const previewText = getThreadSubtitle(thread, hit);

        return (
            <div
                key={thread.id}
                role="listitem"
                tabIndex={isRenaming ? undefined : 0}
                aria-current={isActive ? 'true' : undefined}
                data-thread-id={thread.id}
                className={cx(
                    'arc-thread-item',
                    isActive && 'arc-active',
                    thread.settled && 'arc-settled',
                )}
                onKeyDown={e => {
                    if (!isRenaming && e.target === e.currentTarget && (e.key === 'Enter' || e.key === ' ')) {
                        e.preventDefault();
                        void controller.selectThread(thread.id);
                    }
                }}
                onContextMenu={e => {
                    e.preventDefault();
                    setMenu({ threadId: thread.id, x: e.clientX, y: e.clientY });
                }}
            >
                {isRenaming ? (
                    <input
                        ref={renameInputRef}
                        type="text"
                        className="arc-thread-search"
                        aria-label={t('Rename chat')}
                        value={renameDraft}
                        onClick={e => e.stopPropagation()}
                        onChange={e => setRenameDraft(e.target.value)}
                        onBlur={() => commitRename(thread.id)}
                        onKeyDown={e => {
                            if (e.key === 'Enter') {
                                e.preventDefault();
                                commitRename(thread.id);
                            } else if (e.key === 'Escape') {
                                e.preventDefault();
                                renameCancelledRef.current = true;
                                setRenamingId(undefined);
                            }
                        }}
                    />
                ) : (
                    <div className="arc-thread-title">
                        {!controller.groupByFolder && thread.workingFolder && (
                            <span className="arc-thread-folder-name" title={thread.workingFolder}>
                                {getBaseName(thread.workingFolder)}
                            </span>
                        )}
                        {thread.title}
                    </div>
                )}

                {(previewText || thread.archived) && (
                    <div className="arc-thread-meta">
                        {thread.archived && <span>[{t('Archived')}]</span>}
                        {previewText && <span>{previewText}</span>}
                    </div>
                )}
            </div>
        );
    }

    function handleArchive(thread: ThreadMeta) {
        setMenu(undefined);
        void controller.archiveThread(thread.id, !thread.archived);
    }

    function handleStartRename(thread: ThreadMeta) {
        setMenu(undefined);
        renameCancelledRef.current = false;
        setRenamingId(thread.id);
        setRenameDraft(thread.title);
    }

    function handleToggleSettled(thread: ThreadMeta) {
        setMenu(undefined);
        void controller.setSettled(thread.id, !thread.settled);
    }

    function handleDelete(thread: ThreadMeta) {
        setMenu(undefined);
        void controller.deleteThread(thread.id);
    }

    function commitRename(threadId: string) {
        if (renameCancelledRef.current || renamingId !== threadId) {
            return;
        }
        renameCancelledRef.current = true;
        const nextTitle = renameDraft.trim();
        setRenamingId(undefined);
        if (nextTitle) {
            void controller.renameThread(threadId, nextTitle);
        }
    }
});

/** Lists `threads` as thread nodes, or under folder nodes in order of first appearance. */
function makeThreadNodes(threads: readonly ThreadMeta[], groupByFolder: boolean, settled: boolean): ThreadNode[] {
    if (!groupByFolder) {
        return threads.map(thread => ({ kind: 'thread', thread }));
    }
    const folders = new Map<string, ThreadMeta[]>();
    for (const thread of threads) {
        const path = thread.workingFolder ?? '';
        const list = folders.get(path);
        if (list) {
            list.push(thread);
        } else {
            folders.set(path, [thread]);
        }
    }
    return [...folders].map(([path, list]) => ({ kind: 'folder', path, settled, threads: list }));
}

function getChildNodes(node: ThreadNode): ThreadNode[] | undefined {
    return node.kind === 'folder' ? node.threads.map(thread => ({ kind: 'thread', thread })) : undefined;
}

function getNodeKey(node: ThreadNode): string {
    if (node.kind === 'folder') {
        return `${node.settled ? 'settled' : 'active'}-folder:${node.path}`;
    }
    return node.kind === 'thread' ? node.thread.id : DRAFT_KEY;
}

/** Indents threads inside folders, without leaving room for expander buttons (folder rows show
 *  their own arrows). */
function renderIndent(this: TreeItemProps<ThreadNode, string>) {
    return this.item.depth > 0 ? <span className="arc-thread-indent" /> : null;
}

function getBaseName(path: string): string {
    return path.replace(/[\\/]+$/, '').split(/[\\/]/).pop() ?? '';
}

function getThreadSubtitle(thread: ThreadMeta, hit: ThreadSearchHit | undefined): string | undefined {
    if (hit?.snippet) {
        return hit.snippet;
    }
    if (thread.preview) {
        return thread.preview;
    }
    if (thread.turnCount > 0) {
        return t('{n} turns', { n: thread.turnCount });
    }
    return undefined;
}

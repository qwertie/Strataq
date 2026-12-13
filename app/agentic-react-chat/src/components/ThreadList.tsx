import React, { useEffect, useMemo, useRef, useState } from 'react';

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
    showAutoTitleToggle?: boolean;
}

interface ContextMenuState {
    threadId: string | '__new__';
    x: number;
    y: number;
}

/** Sidebar listing threads with full-conversation search, active/settled split, inline rename,
 *  and right-click context menu (Archive, Rename, Settle, Delete). */
export const ThreadList = reactive(function ThreadList(p: ThreadListProps) {
    const controller = useWatched(p.controller);
    const { icons } = useChatConfig();

    const [menu, setMenu] = useState<ContextMenuState | undefined>(undefined);
    const [renamingId, setRenamingId] = useState<string | undefined>(undefined);
    const [renameDraft, setRenameDraft] = useState('');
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

    const isDraftMenu = menu?.threadId === '__new__';
    const menuThread = menu && !isDraftMenu
        ? controller.threads.find(thread => thread.id === menu.threadId)
        : undefined;
    const isMenuThreadBusy = Boolean(
        menuThread && controller.isThreadBusy(menuThread.id),
    );
    const showDraftRow = controller.hasNewConversationDraft;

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
                {showDraftRow && (
                    <div
                        role="listitem"
                        tabIndex={0}
                        aria-current={controller.activeThreadId === undefined ? 'true' : undefined}
                        className={cx(
                            'arc-thread-item arc-thread-draft',
                            controller.activeThreadId === undefined && 'arc-active',
                        )}
                        data-thread-id="__new__"
                        onClick={() => controller.startNewConversation()}
                        onKeyDown={e => {
                            if (e.key === 'Enter' || e.key === ' ') {
                                e.preventDefault();
                                controller.startNewConversation();
                            }
                        }}
                        onContextMenu={e => {
                            e.preventDefault();
                            setMenu({ threadId: '__new__', x: e.clientX, y: e.clientY });
                        }}
                    >
                        <div className="arc-thread-title">{t('New conversation')}</div>
                        <div className="arc-thread-meta">
                            <span>{controller.newConversationDraftPreview || t('Unsent draft')}</span>
                        </div>
                    </div>
                )}
                {visibleThreads.length === 0 && !showDraftRow ? (
                    <div className="arc-thread-meta" style={{ padding: '12px 8px' }}>
                        {hasSearch ? t('No matching chats') : t('No chats yet')}
                    </div>
                ) : (
                    <>
                        {activeThreads.map(renderThreadRow)}
                        {settledThreads.length > 0 && (
                            <>
                                <div className="arc-thread-divider">{t('Settled')}</div>
                                {settledThreads.map(renderThreadRow)}
                            </>
                        )}
                    </>
                )}
            </div>

            <div className="arc-thread-list-foot">
                <label className="arc-thread-toggle">
                    <input
                        type="checkbox"
                        checked={controller.showArchived}
                        onChange={e => void controller.setShowArchived(e.target.checked)}
                    />
                    {' '}
                    <span>{t('Show archived')}</span>
                </label>

                {p.showAutoTitleToggle !== false && (
                    <label className="arc-thread-toggle">
                        <input
                            type="checkbox"
                            checked={controller.autoTitleEnabled}
                            onChange={e => controller.setAutoTitle(e.target.checked)}
                        />
                        {' '}
                        <span>{t('Auto-title')}</span>
                    </label>
                )}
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
                        onClick={() => handleArchive(menuThread)}
                    >
                        {menuThread.archived ? t('Unarchive') : t('Archive')}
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
                        onClick={() => handleToggleSettled(menuThread)}
                    >
                        {menuThread.settled ? t('Unsettle') : t('Settle')}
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

    function renderThreadRow(thread: ThreadMeta) {
        const isActive = thread.id === controller.activeThreadId;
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
                onClick={() => {
                    if (!isRenaming) {
                        void controller.selectThread(thread.id);
                    }
                }}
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
                    <div className="arc-thread-title">{thread.title}</div>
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

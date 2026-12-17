import { TreeList, type TreeItemProps } from 'datatable-tree';
import React, { useEffect, useId, useMemo, useRef, useState, type ReactNode } from 'react';

import { useChatConfig } from '../config.js';
import type { ArcViewModel } from '../core/ArcViewModel.js';
import { t } from '../i18n.js';
import {
    makeDefaultThreadListPlugins,
    type ThreadCornerAction,
    type ThreadListContext,
    type ThreadListPlugin,
    type ThreadMenuItem,
    type ThreadRowStatus,
    type ThreadSection,
} from '../plugins/thread-list-plugin.js';
import { Observer, reactive } from '../reactivity.js';
import { findSearchMatches } from '../store/thread-search.js';
import { cx, makePartProps } from '../styles.js';
import type { ThreadMeta, ThreadSearchHit, ThreadStatus } from '../types.js';
import { placePopover } from '../widgets/place-popover.js';
import { formatCompactTokens } from './ContextMeter.js';
import { getEffortLabel, HarnessIcon } from './ModelPicker.js';

/** Props for `ThreadList`. */
export interface ThreadListProps {
    vm: ArcViewModel;
    className?: string;
    style?: React.CSSProperties;
    /** Add sections, menu items and statuses (default: `makeDefaultThreadListPlugins()`). */
    plugins?: readonly ThreadListPlugin[];
    /** Builds the footer tray from its built-in items (default: just those, i.e. the Back
     *  button). */
    renderFooter?: (defaultItems: ReactNode) => ReactNode;
}

/** A row of the thread tree: the header of a section other than the main one (whose threads
 *  follow it as its siblings), an unsent new conversation, a working folder (when grouping), a
 *  thread, or the conversation of a subagent of the selected thread. */
type ThreadNode =
    | { kind: 'section'; section: ThreadSection; count: number; isCollapsed: boolean }
    | { kind: 'folder'; path: string; sectionId: string; threads: ThreadMeta[] }
    | { kind: 'thread'; thread: ThreadMeta }
    | { kind: 'subagent'; thread: ThreadMeta };

const DEFAULT_PLUGINS = makeDefaultThreadListPlugins();
/** The section of threads that no other section includes. */
const MAIN_SECTION: ThreadSection = {
    id: 'main', label: '', order: 0, priority: -Infinity, hasHotkeys: true, includes: () => true,
};
/** The longest delay `setTimeout` supports. */
const MAX_TIMEOUT_MS = 2 ** 31 - 1;
/** Number of threads that Ctrl+1, Ctrl+2... open. */
const HOTKEY_COUNT = 8;
/** How long the pointer stays on a thread before its tooltip shows. */
const TIP_DELAY_MS = 500;
const STATUS_LABELS: Record<ThreadStatus, string> = {
    working: 'Working',
    waiting: 'Waiting',
    question: 'Question',
    done: 'Done',
};

interface ContextMenuState {
    threadId: string;
    x: number;
    y: number;
}

/** The thread whose tooltip is shown, beside `anchor`, its row's bounds. */
interface TipState {
    threadId: string;
    anchor: DOMRect;
}

/** Sidebar listing threads with full-conversation search, inline rename, a right-click context
 *  menu (Mark as unread, plugins' items, Rename, Delete) and a Back button. Threads go in the
 *  main section or the sections of `plugins` (under headers that show their thread counts and
 *  collapse them when clicked). One `TreeList` holds the headers and threads as siblings,
 *  grouping threads under working folders (each with a button for a new chat in it) if
 *  `vm.groupByFolder`. Its selection is the active thread (none if it is unlisted).
 *  Each thread row shows its working folder
 *  (unless grouped), status, title, preview and harness (just the title and status in a compact
 *  section, e.g. Settled), and is tinted if it has an unsent prompt. A search lists matching
 *  threads by relevance, and shows up to three snippets in place of each preview (even in a
 *  compact section), with the matches in bold. While the pointer is on a thread, a plugin's button (e.g. Settle) replaces
 *  its status, and a tooltip beside it shows its folder, branch, model and subagents.
 *  Clicking the selected thread shows or hides its
 *  subagents' conversations under it. Holding Ctrl numbers the first threads of the main
 *  section, which Ctrl+1, Ctrl+2... open. */
export const ThreadList = reactive(function ThreadList(p: ThreadListProps) {
    const vm = p.vm;
    const catalog = vm.catalog;
    const { icons, harnessIcons } = useChatConfig();
    const plugins = p.plugins ?? DEFAULT_PLUGINS;
    const [timeTick, setTimeTick] = useState(0);
    const ctx: ThreadListContext = { vm, now: Date.now() };

    const [menu, setMenu] = useState<ContextMenuState | undefined>(undefined);
    const [renamingId, setRenamingId] = useState<string | undefined>(undefined);
    const [renameDraft, setRenameDraft] = useState('');
    const [collapsedFolders, setCollapsedFolders] = useState<ReadonlySet<string>>(new Set());
    /** The thread whose subagents are shown, until another thread is selected. */
    const [expandedThreadId, setExpandedThreadId] = useState<string | undefined>(undefined);
    const menuRef = useRef<HTMLDivElement>(null);
    const renameInputRef = useRef<HTMLInputElement>(null);
    const renameCancelledRef = useRef(false);
    const [tip, setTip] = useState<TipState | undefined>(undefined);
    const tipTimerRef = useRef<ReturnType<typeof setTimeout>>(undefined);
    const tipId = useId();
    useEffect(() => () => clearTimeout(tipTimerRef.current), []);

    const hasSearch = catalog.searchQuery.trim().length > 0;

    const hitByThreadId = useMemo(() => {
        const map = new Map<string, ThreadSearchHit>();
        for (const hit of catalog.searchHits) {
            map.set(hit.threadId, hit);
        }
        return map;
    }, [catalog.searchHits]);

    /** All threads, or the threads that match the search, in order of relevance */
    const visibleThreads = useMemo(() => {
        if (!hasSearch) {
            return catalog.threads;
        }
        const threadById = new Map(catalog.threads.map(thread => [thread.id, thread]));
        return catalog.searchHits.flatMap(hit => threadById.get(hit.threadId) ?? []);
    }, [catalog.threads, hasSearch, catalog.searchHits]);

    const sections = useMemo(
        () => [MAIN_SECTION, ...plugins.flatMap(plugin => plugin.sections ?? [])].sort((a, b) => a.order - b.order),
        [plugins],
    );
    const sectionNodes = sections.map(section => {
        const threads = visibleThreads.filter(thread => findSection(thread) === section);
        // A search shows its hits in collapsed sections too
        const isCollapsed = !hasSearch && vm.settings.get(makeCollapsedSettingKey(section), false);
        const nodes = isCollapsed ? [] : makeThreadNodes(threads, vm.groupByFolder, section.id);
        return { section, count: threads.length, isCollapsed, nodes };
    });
    // One set for the TreeList's lifetime, since a new one would remount all its rows
    const [expandedKeys] = useState(() => new Set<string>());
    expandedKeys.clear();
    for (const node of sectionNodes.flatMap(({ nodes }) => nodes)) {
        if (node.kind === 'folder' && !collapsedFolders.has(getNodeKey(node))) {
            expandedKeys.add(getNodeKey(node));
        }
    }
    if (expandedThreadId !== undefined && expandedThreadId === vm.activeId) {
        expandedKeys.add(expandedThreadId);
    }

    const statusThreads = catalog.threads.flatMap(thread => [thread, ...catalog.getSubagents(thread.id)]);
    const nextChange = Math.min(...plugins.map(plugin => plugin.getNextChange?.(statusThreads, ctx) ?? Infinity));
    useEffect(() => {
        if (nextChange === Infinity) {
            return;
        }
        const delay = Math.min(nextChange - Date.now(), MAX_TIMEOUT_MS);
        const timer = setTimeout(() => setTimeTick(tick => tick + 1), delay);
        return () => clearTimeout(timer);
    }, [nextChange, timeTick]);

    const activeThread = catalog.threads.find(thread => thread.id === vm.activeId);
    useEffect(() => {
        if (activeThread) {
            for (const plugin of plugins) {
                plugin.onViewThread?.(activeThread, ctx);
            }
        }
    }, [vm.activeId, timeTick]);

    const selectedKey = vm.activeId;
    const selection = useMemo(() => new Set(selectedKey === undefined ? [] : [selectedKey]), [selectedKey]);

    const [isCtrlHeld, setCtrlHeld] = useState(false);
    const hotkeyNodes = sectionNodes.flatMap(({ section, nodes }) => (section.hasHotkeys ? nodes : []));
    const hotkeyThreadIds = getHotkeyThreadIds(hotkeyNodes, expandedKeys);
    const hotkeyThreadIdsRef = useRef(hotkeyThreadIds);
    hotkeyThreadIdsRef.current = hotkeyThreadIds;

    useEffect(() => {
        window.addEventListener('keydown', handleKeyDown);
        window.addEventListener('keyup', updateCtrlHeld);
        window.addEventListener('blur', handleBlur);
        return () => {
            window.removeEventListener('keydown', handleKeyDown);
            window.removeEventListener('keyup', updateCtrlHeld);
            window.removeEventListener('blur', handleBlur);
        };

        function handleKeyDown(event: KeyboardEvent) {
            updateCtrlHeld(event);
            const threadId = isCtrlOnly(event) && /^\d$/.test(event.key)
                ? hotkeyThreadIdsRef.current[Number(event.key) - 1]
                : undefined;
            if (threadId) {
                event.preventDefault();
                void vm.select(threadId);
            }
        }

        function updateCtrlHeld(event: KeyboardEvent) {
            setCtrlHeld(isCtrlOnly(event));
        }

        function handleBlur() {
            setCtrlHeld(false);
        }
    }, [vm]);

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

    const menuThread = catalog.threads.find(thread => thread.id === menu?.threadId);
    const tipThread = !menu && tip?.threadId !== renamingId
        ? catalog.threads.find(thread => thread.id === tip?.threadId)
        : undefined;
    const treeNodes = sectionNodes.flatMap(({ section, count, isCollapsed, nodes }): ThreadNode[] => {
        if (section === MAIN_SECTION) {
            return nodes;
        }
        return count > 0 ? [{ kind: 'section', section, count, isCollapsed }, ...nodes] : [];
    });
    // Free space goes above the compact sections (e.g. Settled), keeping them at the bottom
    const firstCompactNode = treeNodes.find(node => node.kind === 'section' && node.section.isCompact);
    const menuItems = menuThread && getMenuItems(menuThread);
    const backButton = (
        <button
            type="button"
            className="arc-icon-btn arc-back-btn"
            title={t('Back')}
            aria-label={t('Back')}
            disabled={!vm.canGoBack}
            onClick={() => void vm.goBack()}
        >
            {icons.back}
        </button>
    );

    return (
        <aside {...makePartProps(p, 'arc-thread-list')} aria-label={t('Conversations')}>
            <div className="arc-thread-list-head">
                <input
                    className="arc-thread-search"
                    type="search"
                    value={catalog.searchQuery}
                    placeholder={t('Search chats...')}
                    aria-label={t('Search chats')}
                    onChange={e => void catalog.setSearchQuery(e.target.value)}
                />
                <button
                    type="button"
                    className="arc-icon-btn"
                    title={t('New chat')}
                    aria-label={t('New chat')}
                    onClick={() => void vm.newThread()}
                >
                    {icons.newChat}
                </button>
            </div>

            <div className="arc-thread-items" role="list" onScroll={hideTip}>
                {visibleThreads.length === 0 ? (
                    <div className="arc-thread-meta" style={{ padding: '12px 8px' }}>
                        {hasSearch ? t('No matching chats') : t('No chats yet')}
                    </div>
                ) : (
                    <TreeList<ThreadNode, string>
                        className="arc-thread-tree"
                        style={{ overflow: 'visible' }}
                        list={treeNodes}
                        getChildren={getChildNodes}
                        getKey={getNodeKey}
                        getSelKey={getNodeKey}
                        selection={selection}
                        selMode="noSelect"
                        expandedParents={expandedKeys}
                        renderTreeIndent={renderIndent}
                        itemProps={node => (node.item === firstCompactNode
                            ? { className: 'arc-thread-push-down' }
                            : undefined)}
                        onClickItem={node => handleClickNode(node.item)}
                        renderItem={(node, props) => (
                            // TreeList draws items in its own components, which aren't reactive
                            <Observer>{() => renderNode(node.item, Boolean(props.isSelected))}</Observer>
                        )}
                    />
                )}
            </div>

            <div className="arc-thread-list-foot">
                {p.renderFooter ? p.renderFooter(backButton) : backButton}
            </div>

            {menu && menuItems && (
                <div
                    ref={menuRef}
                    className="arc-context-menu"
                    role="menu"
                    aria-label={t('Thread actions')}
                    style={{ left: menu.x, top: menu.y }}
                >
                    {renderMenuItems(menuItems)}
                </div>
            )}
            {tipThread && renderThreadTip(tipThread)}
        </aside>
    );

    /** Finds the section that `thread` goes in: the one with the highest priority that includes
     *  it. */
    function findSection(thread: ThreadMeta): ThreadSection {
        return sections.reduce((found, section) => (
            section.priority > found.priority && section.includes(thread, ctx) ? section : found
        ), MAIN_SECTION);
    }

    function getMenuItems(thread: ThreadMeta): ThreadMenuItem[] {
        const isBusy = !!vm.findConversation(thread.id)?.isBusy;
        return [
            {
                label: thread.unread ? t('Mark as read') : t('Mark as unread'),
                onSelect: () => void catalog.update(thread.id, { unread: !thread.unread || undefined }),
            },
            ...plugins.flatMap(plugin => plugin.getMenuItems?.(thread, ctx) ?? []),
            { label: t('Rename'), disabled: isBusy, onSelect: () => handleStartRename(thread) },
            {
                label: t('Delete'), disabled: isBusy, isDangerous: true,
                onSelect: () => void vm.deleteThread(thread.id),
            },
        ];
    }

    function renderMenuItems(items: readonly ThreadMenuItem[]): ReactNode {
        return items.map(item => (item.submenu ? (
            <div key={item.label} className="arc-context-menu-sub">
                <button type="button" role="menuitem" aria-haspopup="menu" className="arc-context-menu-item"
                    disabled={!hasSubmenu(item)}>
                    {item.label}
                    <span aria-hidden="true">▸</span>
                </button>
                {hasSubmenu(item) && (
                    <div className="arc-context-menu arc-context-submenu" role="menu" aria-label={item.label}>
                        {renderMenuItems(item.submenu)}
                    </div>
                )}
            </div>
        ) : (
            <button key={item.label} type="button" role="menuitem"
                className={cx('arc-context-menu-item', item.isDangerous && 'arc-danger')} disabled={item.disabled}
                onClick={() => {
                    setMenu(undefined);
                    item.onSelect?.();
                }}>
                {item.label}
            </button>
        )));
    }

    function getChildNodes(node: ThreadNode): ThreadNode[] | undefined {
        if (node.kind === 'folder') {
            return node.threads.map(thread => ({ kind: 'thread', thread }));
        }
        const subagents = node.kind === 'thread' ? catalog.getSubagents(node.thread.id) : [];
        return subagents.length > 0 ? subagents.map(thread => ({ kind: 'subagent', thread })) : undefined;
    }

    function renderNode(node: ThreadNode, isSelected: boolean) {
        if (node.kind === 'thread') {
            return renderThreadRow(node.thread, isSelected);
        }
        if (node.kind === 'subagent') {
            return renderSubagentRow(node.thread);
        }
        if (node.kind === 'section') {
            return renderSectionHeader(node.section, node.count, node.isCollapsed);
        }
        if (node.kind === 'folder') {
            const isExpanded = expandedKeys.has(getNodeKey(node));
            const name = getBaseName(node.path) || t('No folder');
            const newChatLabel = t('New chat in {folder}', { folder: name });
            return (
                <div className="arc-thread-folder-row">
                    <button type="button" className="arc-thread-folder" title={node.path || undefined}
                        aria-expanded={isExpanded}>
                        {node.path && <FolderIcon path={node.path} url={catalog.getFolderIconUrl(node.path)} />}
                        <span className="arc-thread-title">{name}</span>
                        <span className="arc-thread-folder-arrow">{isExpanded ? '▾' : '▸'}</span>
                        <span className="arc-thread-meta">{node.threads.length}</span>
                    </button>
                    <button type="button" className="arc-icon-btn arc-thread-folder-new"
                        title={newChatLabel} aria-label={newChatLabel}
                        onClick={e => {
                            e.stopPropagation();
                            void vm.newThread({ workingFolder: node.path || undefined });
                        }}>
                        {icons.newChat}
                    </button>
                </div>
            );
        }
        return null;
    }

    /** Renders the header of `section`, which shows its label and its `count` of threads (a click
     *  on its row collapses or expands it). */
    function renderSectionHeader(section: ThreadSection, count: number, isCollapsed: boolean) {
        return (
            <button type="button" className="arc-thread-divider" aria-expanded={!isCollapsed} disabled={hasSearch}>
                <span className="arc-thread-divider-label">{t(section.label)}</span>
                {' '}
                <span className="arc-thread-divider-count">({count})</span>
                <span className="arc-thread-folder-arrow" aria-hidden="true">{isCollapsed ? '▸' : '▾'}</span>
            </button>
        );
    }

    function handleClickNode(node: ThreadNode) {
        if (node.kind === 'section') {
            // A search shows the hits of collapsed sections, so it disables their headers
            if (!hasSearch) {
                vm.settings.set(makeCollapsedSettingKey(node.section), !node.isCollapsed);
            }
        } else if (node.kind === 'folder') {
            const key = getNodeKey(node);
            const next = new Set(collapsedFolders);
            if (!next.delete(key)) {
                next.add(key);
            }
            setCollapsedFolders(next);
        } else if (node.kind === 'subagent') {
            void vm.openSubagent(node.thread.id);
        } else if (renamingId !== node.thread.id) {
            handleSelectThread(node.thread.id);
        }
    }

    /** Selects a thread, or shows or hides the subagents of the thread already selected. */
    function handleSelectThread(id: string) {
        if (id === vm.activeId) {
            setExpandedThreadId(expandedThreadId === id ? undefined : id);
        } else {
            void vm.select(id);
        }
    }

    /** Renders the row of a subagent's conversation, which opens it in the right panel. */
    function renderSubagentRow(thread: ThreadMeta) {
        return (
            <div
                role="listitem"
                tabIndex={0}
                data-thread-id={thread.id}
                className="arc-thread-item arc-thread-subagent"
                onKeyDown={e => {
                    if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        void vm.openSubagent(thread.id);
                    }
                }}
            >
                <div className="arc-thread-title">{thread.title}</div>
                {thread.preview && <div className="arc-thread-meta"><span>{thread.preview}</span></div>}
                {renderCorner(thread)}
            </div>
        );
    }

    function renderThreadRow(thread: ThreadMeta, isActive: boolean) {
        const isRenaming = renamingId === thread.id;
        const section = findSection(thread);
        const snippets = (hasSearch && hitByThreadId.get(thread.id)?.snippets) || [];
        const previewText = section.isCompact || snippets.length > 0 ? undefined : getThreadSubtitle(thread);
        const harness = section.isCompact ? undefined : thread.harness;
        const folder = vm.groupByFolder || section.isCompact ? undefined : thread.workingFolder;

        return (
            <div
                key={thread.id}
                role="listitem"
                tabIndex={isRenaming ? undefined : 0}
                aria-current={isActive ? 'true' : undefined}
                aria-describedby={tipThread?.id === thread.id ? tipId : undefined}
                data-thread-id={thread.id}
                className={cx(
                    'arc-thread-item',
                    isActive && 'arc-active',
                    thread.settled && 'arc-settled',
                    section.isCompact && 'arc-compact',
                    !!thread.draftPreview && 'arc-has-draft',
                )}
                onKeyDown={e => {
                    if (!isRenaming && e.target === e.currentTarget && (e.key === 'Enter' || e.key === ' ')) {
                        e.preventDefault();
                        handleSelectThread(thread.id);
                    }
                }}
                onContextMenu={e => {
                    e.preventDefault();
                    setMenu({ threadId: thread.id, x: e.clientX, y: e.clientY });
                }}
                onMouseEnter={e => showTipSoon(thread.id, e.currentTarget)}
                onMouseLeave={hideTip}
            >
                {folder && renderFolderPath(folder, catalog.getFolderIconUrl(folder))}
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
                    <div className="arc-thread-title">{renderHighlighted(thread.title)}</div>
                )}
                {snippets.map((snippet, i) => (
                    <div key={i} className="arc-thread-snippet">{renderHighlighted(snippet)}</div>
                ))}
                {(previewText || harness) && (
                    <div className="arc-thread-meta">
                        {previewText && <span>{previewText}</span>}
                        {harness && renderHarnessBadge(harness, thread.model)}
                    </div>
                )}
                {renderCorner(thread, section)}
            </div>
        );
    }

    /** Renders `text` with the words of the search in bold. */
    function renderHighlighted(text: string): ReactNode {
        if (!hasSearch) {
            return text;
        }
        const nodes: ReactNode[] = [];
        let pos = 0;
        for (const [start, end] of findSearchMatches(text, catalog.searchQuery)) {
            nodes.push(text.slice(pos, start), <strong key={start}>{text.slice(start, end)}</strong>);
            pos = end;
        }
        nodes.push(text.slice(pos));
        return nodes;
    }

    /** Renders the Ctrl+N hint while Ctrl is held, or else the thread's status. Passing its
     *  section enables a plugin's button that replaces the status on hover or focus. */
    function renderCorner(thread: ThreadMeta, section?: ThreadSection) {
        const hotkeyIndex = isCtrlHeld ? hotkeyThreadIds.indexOf(thread.id) : -1;
        if (hotkeyIndex >= 0) {
            return (
                <span className="arc-thread-corner arc-thread-hotkey">
                    {t('Ctrl+{n}', { n: hotkeyIndex + 1 })}
                </span>
            );
        }
        const action = section && findCornerAction(thread, section);
        return (
            <>
                {action && (
                    <button type="button" disabled={action.disabled}
                        aria-label={action.icon && action.label} title={action.icon && action.label}
                        className={cx('arc-thread-corner arc-thread-action', action.icon && 'arc-thread-action-icon',
                            action.isDangerous && 'arc-danger')}
                        onClick={e => {
                            e.stopPropagation();
                            action.onSelect?.();
                        }}>
                        {action.icon ? icons[action.icon] : action.label}
                    </button>
                )}
                {renderStatus(getRowStatus(thread), 'arc-thread-corner')}
            </>
        );
    }

    /** Finds the button for the corner of `thread`: that of the plugin owning `section` if it
     *  has one, or else the first plugin's. */
    function findCornerAction(thread: ThreadMeta, section: ThreadSection): ThreadCornerAction | undefined {
        const owner = plugins.find(plugin => plugin.sections?.includes(section));
        return owner?.getCornerAction?.(thread, ctx)
            ?? findPluginResult(plugins, plugin => plugin.getCornerAction?.(thread, ctx));
    }

    function renderStatus(status: ThreadRowStatus | undefined, className?: string) {
        return status && <span className={cx(className, 'arc-thread-status', status.className)}>{status.label}</span>;
    }

    function getRowStatus(thread: ThreadMeta): ThreadRowStatus | undefined {
        const status = vm.getThreadStatus(thread.id);
        if (status) {
            return { label: t(STATUS_LABELS[status]), className: `arc-${status}` };
        }
        return findPluginResult(plugins, plugin => plugin.getStatus?.(thread, ctx));
    }

    /** Shows the tooltip of `card`, the row of thread `threadId`, unless the pointer leaves it
     *  first, and looks up the thread's branch for it. */
    function showTipSoon(threadId: string, card: HTMLElement) {
        clearTimeout(tipTimerRef.current);
        tipTimerRef.current = setTimeout(() => {
            setTip({ threadId, anchor: card.getBoundingClientRect() });
            void catalog.refreshBranch(threadId);
        }, TIP_DELAY_MS);
    }

    function hideTip() {
        clearTimeout(tipTimerRef.current);
        setTip(undefined);
    }

    /** Renders the tooltip of `thread`, beside its row: its title, folder, branch, harness, model
     *  and effort, its running subagents with their statuses and tokens used in context, and the
     *  number of the others. */
    function renderThreadTip(thread: ThreadMeta) {
        const model = thread.harness && thread.model
            ? vm.models.findModelInfo(thread.harness, thread.model)?.name ?? thread.model
            : thread.model;
        const runSettings = [
            thread.harness && getHarnessName(thread.harness), model, thread.effort && getEffortLabel(thread.effort),
        ].filter(Boolean).join(' · ');
        const subagents = catalog.getSubagents(thread.id);
        // Idle subagents are only counted, so that the ones at work stand out
        const running = subagents.filter(subagent => subagent.agent?.status === 'running');
        const idleCount = subagents.length - running.length;
        return (
            <div id={tipId} role="tooltip" className="arc-infotip-bubble arc-thread-tip"
                ref={bubble => placePopover(bubble, tip!.anchor, { beside: true })}>
                <div className="arc-thread-tip-title">{thread.title}</div>
                {renderTipLine(t('in'), thread.workingFolder)}
                {renderTipLine(t('Branch'), thread.lastKnownBranch)}
                {(runSettings || thread.contextTokens !== undefined) && (
                    <div className="arc-thread-tip-row">
                        <span>{runSettings}</span>
                        {renderContextSize(thread)}
                    </div>
                )}
                {subagents.length > 0 && (
                    <>
                        <div className="arc-thread-tip-heading" id={`${tipId}-subagents`}>{t('Subagents')}</div>
                        <ul className="arc-thread-tip-subagents" aria-labelledby={`${tipId}-subagents`}>
                            {running.map(subagent => (
                                <li key={subagent.id} className="arc-thread-tip-row">
                                    <span>{subagent.title}</span>
                                    {renderStatus(getRowStatus(subagent))}
                                    {renderContextSize(subagent)}
                                </li>
                            ))}
                            {idleCount > 0 && (
                                <li className="arc-thread-tip-idle">{t('{count} completed', { count: idleCount })}</li>
                            )}
                        </ul>
                    </>
                )}
            </div>
        );
    }

    function getHarnessName(harnessId: string): string {
        return vm.models.harnesses.find(harness => harness.id === harnessId)?.name ?? harnessId;
    }

    function renderHarnessBadge(harnessId: string, model: string | undefined) {
        const name = getHarnessName(harnessId);
        const harness = vm.models.harnesses.find(item => item.id === harnessId);
        const icon = harnessIcons?.[harnessId]
            ?? (harness?.icon ? <HarnessIcon harness={harness} /> : name.slice(0, 2).toUpperCase());
        return (
            <span className={cx('arc-thread-harness', typeof icon !== 'string' && 'arc-thread-harness-icon')}
                title={model ? `${name} · ${model}` : name}>
                {icon}
            </span>
        );
    }

    function handleStartRename(thread: ThreadMeta) {
        renameCancelledRef.current = false;
        setRenamingId(thread.id);
        setRenameDraft(thread.title);
    }

    function commitRename(threadId: string) {
        if (renameCancelledRef.current || renamingId !== threadId) {
            return;
        }
        renameCancelledRef.current = true;
        const nextTitle = renameDraft.trim();
        setRenamingId(undefined);
        if (nextTitle) {
            void catalog.rename(threadId, nextTitle);
        }
    }
});

/** Returns the first result from the plugins, in order. */
function findPluginResult<T>(
    plugins: readonly ThreadListPlugin[],
    get: (plugin: ThreadListPlugin) => T | undefined,
): T | undefined {
    for (const plugin of plugins) {
        const result = get(plugin);
        if (result) {
            return result;
        }
    }
    return undefined;
}

/** Renders a line of a thread's tooltip, if it has a `value`. */
function renderTipLine(label: string, value: string | undefined) {
    return value && (
        <>
            <span className="arc-thread-tip-label">{label}</span>
            <span>{value}</span>
        </>
    );
}

/** Renders the tokens used in `thread`'s context, if known, at the right of a tooltip row. */
function renderContextSize(thread: ThreadMeta) {
    return thread.contextTokens !== undefined && (
        <span className="arc-thread-tip-context"
            title={t('{used} tokens in context', { used: thread.contextTokens.toLocaleString() })}>
            {formatCompactTokens(thread.contextTokens)}
        </span>
    );
}

/** Lists `threads` as thread nodes, or under folder nodes in order of first appearance. */
function makeThreadNodes(threads: readonly ThreadMeta[], groupByFolder: boolean, sectionId: string): ThreadNode[] {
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
    return [...folders].map(([path, list]) => ({ kind: 'folder', path, sectionId, threads: list }));
}

/** Gets the key of the setting that collapses `section` in `ThreadList`. */
function makeCollapsedSettingKey(section: ThreadSection): string {
    return `collapsed:${section.id}`;
}

/** Gets the IDs of the first threads shown in `nodes`, which Ctrl+1, Ctrl+2... open. */
function getHotkeyThreadIds(nodes: readonly ThreadNode[], expandedKeys: ReadonlySet<string>): string[] {
    const ids = nodes.flatMap(node => {
        if (node.kind === 'folder') {
            return expandedKeys.has(getNodeKey(node)) ? node.threads.map(thread => thread.id) : [];
        }
        return node.kind === 'thread' ? [node.thread.id] : [];
    });
    return ids.slice(0, HOTKEY_COUNT);
}

function getNodeKey(node: ThreadNode): string {
    if (node.kind === 'section') {
        return `section:${node.section.id}`;
    }
    if (node.kind === 'folder') {
        return `${node.sectionId}-folder:${node.path}`;
    }
    return node.thread.id;
}

/** Indents threads inside folders and subagents under their threads, without leaving room for
 *  expander buttons (folder rows show their own arrows). Each level adds `--arc-thread-indent`. */
function renderIndent(this: TreeItemProps<ThreadNode, string>) {
    const depth = this.item.depth;
    const style = { '--arc-depth': depth } as React.CSSProperties;
    return depth > 0 ? <span className="arc-thread-indent" style={style} /> : null;
}

/** Whether `item` opens a submenu: it isn't disabled and its submenu has items. */
function hasSubmenu(item: ThreadMenuItem): item is ThreadMenuItem & { submenu: readonly ThreadMenuItem[] } {
    return !item.disabled && !!item.submenu?.length;
}

function isCtrlOnly(event: KeyboardEvent): boolean {
    return event.ctrlKey && !event.altKey && !event.shiftKey && !event.metaKey;
}

/** Shows a ThreadList folder's favicon, falling back to a tile with the first and last
 *  words' initials and a color based on the folder path. */
function FolderIcon({ path, url }: { path: string; url: string | undefined }) {
    const [failedUrl, setFailedUrl] = useState<string | undefined>(undefined);
    if (url && url !== failedUrl) {
        return <img className="arc-folder-icon" src={url} alt="" onError={() => setFailedUrl(url)} />;
    }
    const letters = getBaseName(path).split(/[^\p{L}\p{N}]+|(?<=\p{Ll})(?=\p{Lu})/u)
        .filter(Boolean).map(word => [...word][0]);
    const initials = letters.length > 1 ? letters[0] + letters[letters.length - 1] : (letters[0] ?? '');
    const style = { '--arc-folder-hue': getStringHash(path) % 360 } as React.CSSProperties;
    // The initials are drawn by CSS so that they stay out of the row's text
    return <span className="arc-folder-icon arc-folder-monogram" data-initials={initials.toUpperCase()}
        style={style} aria-hidden="true" />;
}

/** Hashes folder paths so ThreadList can assign stable monogram colors. */
function getStringHash(text: string): number {
    let hash = 0;
    for (const char of text) {
        hash = (hash * 31 + char.codePointAt(0)!) >>> 0;
    }
    return hash;
}

function getBaseName(path: string): string {
    return path.replace(/[\\/]+$/, '').split(/[\\/]/).pop() ?? '';
}

/** Renders `path` on one line after its folder's icon, eliding the middle if needed so its last
 *  folder stays visible (CSS can only elide the end of a text, so the head is elided before the
 *  last folder). */
function renderFolderPath(path: string, iconUrl: string | undefined) {
    const trimmed = path.replace(/(?<=[^\\/:])[\\/]+$/, '');
    const [, head, tail] = /^(.*?)([\\/]?[^\\/]*)$/.exec(trimmed)!;
    return (
        <div className="arc-thread-path" title={path}>
            <FolderIcon path={path} url={iconUrl} />
            <span className="arc-thread-path-text">
                <span className="arc-thread-path-head">{head}</span>
                <span className="arc-thread-path-tail">{tail}</span>
            </span>
        </div>
    );
}

function getThreadSubtitle(thread: ThreadMeta): string | undefined {
    if (thread.preview) {
        return thread.preview;
    }
    if (thread.turnCount > 0) {
        return t('{n} turns', { n: thread.turnCount });
    }
    return undefined;
}

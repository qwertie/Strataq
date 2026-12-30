import type {} from '@loyc/hydral-html';
import { c, e, m, type MenuItem } from '@loyc/hydral/react';
import React, { useEffect, useId, useMemo, useRef, useState, type CSSProperties, type ReactNode } from 'react';

import { Slot, useChatConfig } from '../config.js';
import type { ArcViewModel } from '../core/ArcViewModel.js';
import { ScrollArea } from '../layout/ScrollArea.js';
import {
    makeDefaultThreadListPlugins,
    type ThreadCornerAction,
    type ThreadListContext,
    type ThreadListPlugin,
    type ThreadMenuItem,
    type ThreadRowStatus,
    type ThreadSection,
} from '../plugins/thread-list-plugin.js';
import { reactive } from '../reactivity.js';
import { findSearchMatches } from '../store/thread-search.js';
import { cx, makePartProps } from '../styles.js';
import { t } from '../translation.js';
import type { ThreadMeta, ThreadSearchHit, ThreadStatus } from '../types.js';
import { placePopover } from '../widgets/place-popover.js';
import { formatCompactTokens } from './ContextMeter.js';
import { getEffortLabel, HarnessIcon } from './ModelPicker.js';

/** Props for `ThreadList`. */
export interface ThreadListProps {
    vm: ArcViewModel;
    className?: string;
    style?: CSSProperties;
    /** Add sections, menu items and statuses (default: `makeDefaultThreadListPlugins()`). */
    plugins?: readonly ThreadListPlugin[];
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

/** Lists threads, with inline rename and a right-click context menu (Mark as unread, plugins'
 *  items, Rename, Delete); `LeftSidebar` puts it between the search box and the
 *  `SettingsToolbar`. Threads go in the main section or the sections of `plugins` (under
 *  headers that show their thread counts and collapse them when clicked). One tree holds
 *  the headers and threads as siblings, grouping threads under working folders (each with a
 *  button for a new chat in it) if `vm.groupByFolder`. The active thread is marked as current
 *  (none if it is unlisted). Each thread row shows its working folder (unless grouped), status, title,
 *  preview and harness (just the title and status in a compact section, e.g. Settled), and is
 *  tinted if it has an unsent prompt. A search (`catalog.searchQuery`) lists matching threads by
 *  relevance, and shows up to three snippets in place of each preview (even in a compact
 *  section), with the matches in bold. While the pointer is on a thread, a plugin's button (e.g.
 *  Settle) replaces its status, and (on HTML heads) a tooltip beside it shows its folder, branch,
 *  model and subagents. Clicking the selected thread shows or hides its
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
    const expandedKeys = new Set<string>();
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

    const [isCtrlHeld, setCtrlHeld] = useState(false);
    const hotkeyNodes = sectionNodes.flatMap(({ section, nodes }) => (section.hasHotkeys ? nodes : []));
    const hotkeyThreadIds = getHotkeyThreadIds(hotkeyNodes, expandedKeys);
    const hotkeyThreadIdsRef = useRef(hotkeyThreadIds);
    hotkeyThreadIdsRef.current = hotkeyThreadIds;

    useEffect(() => {
        // Only browsers have keyboard events on the window
        if (typeof window === 'undefined' || typeof window.addEventListener !== 'function') {
            return;
        }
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

    return (
        <>
            <ScrollArea {...makePartProps(p, 'arc-thread-items')} role="list" htmlDiv={{ onScroll: hideTip }}>
                {visibleThreads.length === 0 ? (
                    <c.Div className="arc-thread-meta" style={{ padding: '12px 8px' }}>
                        {hasSearch ? t('No matching chats') : t('No chats yet')}
                    </c.Div>
                ) : (
                    <c.Div className="arc-thread-tree">
                        {flattenTree(treeNodes, 0).map(({ node, depth }) => (
                            <c.Div key={getNodeKey(node)}
                                className={cx('arc-thread-tree-row', node === firstCompactNode && 'arc-thread-push-down')}
                                onClick={() => handleClickNode(node)}>
                                {depth > 0 && (
                                    <m.Span className="arc-thread-indent" style={{ '--arc-depth': String(depth) }} />
                                )}
                                {renderNode(node, node.kind === 'thread' && node.thread.id === vm.activeId)}
                            </c.Div>
                        ))}
                    </c.Div>
                )}
            </ScrollArea>

            {menuThread && (
                <m.Menu className="arc-context-menu" aria-label={t('Thread actions')} items={getMenuItems(menuThread)}
                    open={{ get: () => true, set: isOpen => !isOpen && setMenu(undefined) }}
                    anchor={{ x: menu!.x, y: menu!.y }} />
            )}
            {tipThread && <c.Html>{renderThreadTipHtml(tipThread)}</c.Html>}
        </>
    );

    /** Lists the rows of `nodes` and, under the expanded ones, their children's, with their depths
     *  (subagents and threads in folders are indented). */
    function flattenTree(nodes: readonly ThreadNode[], depth: number): { node: ThreadNode; depth: number }[] {
        return nodes.flatMap(node => [
            { node, depth },
            ...expandedKeys.has(getNodeKey(node)) ? flattenTree(getChildNodes(node) ?? [], depth + 1) : [],
        ]);
    }

    /** Finds the section that `thread` goes in: the one with the highest priority that includes
     *  it. */
    function findSection(thread: ThreadMeta): ThreadSection {
        return sections.reduce((found, section) => (
            section.priority > found.priority && section.includes(thread, ctx) ? section : found
        ), MAIN_SECTION);
    }

    function getMenuItems(thread: ThreadMeta): MenuItem[] {
        const isBusy = !!vm.engine.getActivity(thread.id)?.isBusy;
        return toMenuItems([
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
        ]);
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
                <c.Div className="arc-thread-folder-row">
                    <m.Button className="arc-thread-folder" title={node.path || undefined} aria-expanded={isExpanded}>
                        {node.path && <FolderIcon path={node.path} url={catalog.getFolderIconUrl(node.path)} />}
                        <m.Span className="arc-thread-title">{name}</m.Span>
                        <m.Span className="arc-thread-folder-arrow">{isExpanded ? '▾' : '▸'}</m.Span>
                        <m.Span className="arc-thread-meta">{node.threads.length}</m.Span>
                    </m.Button>
                    <m.Button className="arc-icon-btn arc-thread-folder-new" title={newChatLabel}
                        aria-label={newChatLabel}
                        onClick={event => {
                            event.stopPropagation();
                            void vm.newThread({ workingFolder: node.path || undefined });
                        }}>
                        {icons.newChat}
                    </m.Button>
                </c.Div>
            );
        }
        return null;
    }

    /** Renders the header of `section`, which shows its label and its `count` of threads (a click
     *  on its row collapses or expands it). */
    function renderSectionHeader(section: ThreadSection, count: number, isCollapsed: boolean) {
        return (
            <m.Button className="arc-thread-divider" aria-expanded={!isCollapsed} disabled={hasSearch}>
                <m.Span className="arc-thread-divider-label">{t(section.label)}</m.Span>
                {' '}
                <m.Span className="arc-thread-divider-count">({count})</m.Span>
                <m.Span className="arc-thread-folder-arrow" aria-hidden="true">{isCollapsed ? '▸' : '▾'}</m.Span>
            </m.Button>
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

    /** Renders the row of a subagent's conversation, which opens it in the right sidebar. */
    function renderSubagentRow(thread: ThreadMeta) {
        return (
            <c.Div role="listitem" className="arc-thread-item arc-thread-subagent"
                htmlDiv={{ tabIndex: 0, ...{ 'data-thread-id': thread.id } }}
                onKeyDown={event => {
                    if (event.key === 'Enter' || event.key === ' ') {
                        event.preventDefault();
                        void vm.openSubagent(thread.id);
                    }
                }}>
                <c.Div className="arc-thread-title">{thread.title}</c.Div>
                {thread.preview && <c.Div className="arc-thread-meta"><m.Span>{thread.preview}</m.Span></c.Div>}
                {renderCorner(thread)}
            </c.Div>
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
            <c.Div
                role="listitem"
                aria-current={isActive ? 'true' : undefined}
                aria-describedby={tipThread?.id === thread.id ? tipId : undefined}
                className={cx(
                    'arc-thread-item',
                    isActive && 'arc-active',
                    thread.settled && 'arc-settled',
                    section.isCompact && 'arc-compact',
                    !!thread.draftPreview && 'arc-has-draft',
                )}
                htmlDiv={{
                    tabIndex: isRenaming ? undefined : 0,
                    ...{ 'data-thread-id': thread.id },
                    onKeyDown: event => {
                        if (!isRenaming && event.target === event.currentTarget
                            && (event.key === 'Enter' || event.key === ' ')) {
                            event.preventDefault();
                            handleSelectThread(thread.id);
                        }
                    },
                    onMouseEnter: event => showTipSoon(thread.id, event.currentTarget),
                    onMouseLeave: hideTip,
                }}
                onContextMenu={event => {
                    event.preventDefault();
                    setMenu({ threadId: thread.id, x: event.clientX, y: event.clientY });
                }}
            >
                {folder && renderFolderPath(folder, catalog.getFolderIconUrl(folder), thread.openFolders?.length)}
                {isRenaming ? (
                    <e.TextBox className="arc-thread-search" label={t('Rename chat')} labelPlacement="none"
                        value={{ get: () => renameDraft, set: setRenameDraft }}
                        htmlInput={{ ref: renameInputRef }}
                        onClick={event => event.stopPropagation()}
                        onBlur={() => commitRename(thread.id)}
                        onKeyDown={event => {
                            if (event.key === 'Enter') {
                                event.preventDefault();
                                commitRename(thread.id);
                            } else if (event.key === 'Escape') {
                                event.preventDefault();
                                renameCancelledRef.current = true;
                                setRenamingId(undefined);
                            }
                        }}
                    />
                ) : (
                    <c.Div className="arc-thread-title">{renderHighlighted(thread.title)}</c.Div>
                )}
                {snippets.map((snippet, i) => (
                    <c.Div key={i} className="arc-thread-snippet">{renderHighlighted(snippet)}</c.Div>
                ))}
                {(previewText || harness) && (
                    <c.Div className="arc-thread-meta">
                        {previewText && <m.Span>{previewText}</m.Span>}
                        {harness && renderHarnessBadge(harness, thread.model)}
                    </c.Div>
                )}
                {renderCorner(thread, section)}
                <Slot name="threadList.item" context={{ meta: thread }} />
            </c.Div>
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
            nodes.push(text.slice(pos, start), <m.Span key={start} class="b">{text.slice(start, end)}</m.Span>);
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
                <m.Span className="arc-thread-corner arc-thread-hotkey">
                    {t('Ctrl+{n}', { n: hotkeyIndex + 1 })}
                </m.Span>
            );
        }
        const action = section && findCornerAction(thread, section);
        return (
            <>
                {action && (
                    <m.Button disabled={action.disabled}
                        aria-label={action.icon && action.label} title={action.icon && action.label}
                        className={cx('arc-thread-corner arc-thread-action', action.icon && 'arc-thread-action-icon',
                            action.isDangerous && 'arc-danger')}
                        onClick={event => {
                            event.stopPropagation();
                            action.onSelect?.();
                        }}>
                        {action.icon ? icons[action.icon] : action.label}
                    </m.Button>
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
        return status && (
            <m.Span className={cx(className, 'arc-thread-status', status.className)}>{status.label}</m.Span>
        );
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
    function renderThreadTipHtml(thread: ThreadMeta) {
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
                {renderTipLineHtml(t('in'), thread.workingFolder)}
                {thread.openFolders?.map(({ name, folder }) => (
                    <React.Fragment key={name}>{renderTipLineHtml(t('+ {name}', { name }), folder)}</React.Fragment>
                ))}
                {renderTipLineHtml(t('Branch'), thread.lastKnownBranch)}
                {(runSettings || thread.contextTokens !== undefined) && (
                    <div className="arc-thread-tip-row">
                        <span>{runSettings}</span>
                        {renderContextSizeHtml(thread)}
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
                                    {renderContextSizeHtml(subagent)}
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
            <m.Span className={cx('arc-thread-harness', typeof icon !== 'string' && 'arc-thread-harness-icon')}
                title={model ? `${name} · ${model}` : name}>
                {icon}
            </m.Span>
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
function renderTipLineHtml(label: string, value: string | undefined) {
    return value && (
        <>
            <span className="arc-thread-tip-label">{label}</span>
            <span>{value}</span>
        </>
    );
}

/** Renders the tokens used in `thread`'s context, if known, at the right of a tooltip row. */
function renderContextSizeHtml(thread: ThreadMeta) {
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

/** Converts plugins' menu items to `m.Menu`'s, disabling those with an empty submenu. */
function toMenuItems(items: readonly ThreadMenuItem[]): MenuItem[] {
    return items.map(item => ({
        label: item.isDangerous ? <m.Span className="arc-danger">{item.label}</m.Span> : item.label,
        disabled: item.disabled || (!!item.submenu && !hasSubmenu(item)),
        submenu: hasSubmenu(item) ? toMenuItems(item.submenu) : undefined,
        run: item.onSelect,
    }));
}

/** Whether `item` opens a submenu: it isn't disabled and its submenu has items. */
function hasSubmenu(item: ThreadMenuItem): item is ThreadMenuItem & { submenu: readonly ThreadMenuItem[] } {
    return !item.disabled && !!item.submenu?.length;
}

function isCtrlOnly(event: KeyboardEvent): boolean {
    return event.ctrlKey && !event.altKey && !event.shiftKey && !event.metaKey;
}

/** Shows a ThreadList folder's favicon (on HTML heads), falling back to a tile with the first and
 *  last words' initials and a color based on the folder path. */
function FolderIcon({ path, url }: { path: string; url: string | undefined }) {
    const [failedUrl, setFailedUrl] = useState<string | undefined>(undefined);
    const letters = getBaseName(path).split(/[^\p{L}\p{N}]+|(?<=\p{Ll})(?=\p{Lu})/u)
        .filter(Boolean).map(word => [...word][0]);
    const initials = (letters.length > 1 ? letters[0] + letters[letters.length - 1] : (letters[0] ?? '')).toUpperCase();
    const style = { '--arc-folder-hue': String(getStringHash(path) % 360) };
    const className = 'arc-folder-icon arc-folder-monogram';
    return (
        <c.Html fallback={<m.Span className={className} style={style} aria-hidden="true">{initials}</m.Span>}>
            {url && url !== failedUrl
                ? <img className="arc-folder-icon" src={url} alt="" onError={() => setFailedUrl(url)} />
                // The initials are drawn by CSS so that they stay out of the row's text
                : <span className={className} data-initials={initials} style={style as CSSProperties}
                    aria-hidden="true" />}
        </c.Html>
    );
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
function renderFolderPath(path: string, iconUrl: string | undefined, openCount = 0) {
    const trimmed = path.replace(/(?<=[^\\/:])[\\/]+$/, '');
    const [, head, tail] = /^(.*?)([\\/]?[^\\/]*)$/.exec(trimmed)!;
    return (
        <c.Div className="arc-thread-path" title={path}>
            <FolderIcon path={path} url={iconUrl} />
            <m.Span className="arc-thread-path-text">
                <m.Span className="arc-thread-path-head">{head}</m.Span>
                <m.Span className="arc-thread-path-tail">{tail}</m.Span>
            </m.Span>
            {openCount > 0 && (
                <m.Span className="arc-thread-path-more" title={t('Other folders that the agent opened')}>
                    {`+${openCount}`}
                </m.Span>
            )}
        </c.Div>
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

import { c, m, ScrollerContext } from '@loyc/hydral/react';
import type {} from '@loyc/hydral-html';
import { TreeListCore } from 'datatable-tree';
import React, {
    useContext, useEffect, useImperativeHandle, useLayoutEffect, useRef, useState, type ReactNode,
} from 'react';

import { Observer } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import { t } from '../translation.js';

/** One item of a `BlockList`, drawn by the renderer of its `kind`. A block with `children` is a
 *  group that the user can collapse, e.g. "Worked for 2m" around the steps of an agent's turn. */
export interface Block {
    /** Unique and stable, as React and the list identify blocks by it. */
    key: string;
    kind: string;
    children?: readonly Block[];
    /** Whether a group shows its children (default: false). */
    isExpanded?: boolean;
    /** Added to the class of the block's row. */
    className?: string;
}

/** What a `BlockRenderer` gets besides its block and the list's context. */
export interface BlockRowState {
    depth: number;
    /** Whether a group shows its children. */
    isExpanded: boolean;
    /** Shows or hides a group's children (`BlockListProps.onToggleExpanded`). */
    setExpanded(expanded: boolean): void;
}

/** Draws one kind of block. */
export type BlockRenderer<B, C> = (block: B, context: C, row: BlockRowState) => ReactNode;

/** Draws the kinds of blocks of type `B`: a renderer per `kind`, with blocks narrowed to it. */
export type BlockRenderers<B extends Block, C> = {
    readonly [K in B['kind']]?: BlockRenderer<Extract<B, { kind: K }>, C>;
};

/** Adds something to every block that it chooses to, e.g. a gutter or notes beside it, by wrapping
 *  what the block's renderer drew. Annotators wrap in order, so the last one is outermost. */
export interface BlockAnnotator<B, C> {
    id: string;
    annotate(content: ReactNode, block: B, context: C): ReactNode;
}

/** The plugins that draw a `BlockList`'s blocks. */
export interface BlockPlugins<B extends Block, C> {
    renderers: BlockRenderers<B, C>;
    annotators?: readonly BlockAnnotator<B, C>[];
    /** Estimates the height of a block in pixels, to stand in for it while it's far off-screen;
     *  `false` keeps it rendered (default: about 40). */
    estimateHeight?(block: B): number | false;
}

/** What the owner of a `BlockList` can do with it (`BlockListProps.handleRef`). */
export interface BlockListHandle {
    /** Scrolls to the block with `key`, expanding the groups it's in, and centers the element in
     *  it that `findTarget` finds (default: the whole block). */
    scrollToBlock(key: string, findTarget?: (block: HTMLElement) => HTMLElement | undefined): void;
    /** Gets the list's scrolling element, which holds the blocks (`.arc-list-block`). */
    getElement(): HTMLElement | null;
}

/** Props for `BlockList`. */
export interface BlockListProps<B extends Block, C> {
    handleRef?: React.Ref<BlockListHandle>;
    blocks: readonly B[];
    plugins: BlockPlugins<B, C>;
    /** Passed to every renderer and annotator. */
    context: C;
    /** Called when the user expands or collapses a group (default: the list remembers it). */
    /** Called when the user expands or collapses a group; unless it returns `false`, the caller
     *  then shows the change through the group's `isExpanded`. Without it, or when it returns
     *  `false`, the list remembers the choice itself. */
    onToggleExpanded?(block: B, expanded: boolean): boolean | void;
    /** Content above the blocks, inside the scroll area (above it on heads that don't render
     *  HTML). */
    header?: ReactNode;
    /** Content below the blocks, inside the scroll area, e.g. a prompt area pinned with `sticky`
     *  (below it on heads that don't render HTML). */
    footer?: ReactNode;
    /** Shown instead of the blocks when there are none. */
    emptyState?: ReactNode;
    /** Whether there are earlier blocks to load with `onLoadEarlier`, which shows a button. */
    hasEarlier?: boolean;
    /** Loads earlier blocks, when the user scrolls to the top or clicks the button; the list keeps
     *  its scroll position as they're prepended. */
    onLoadEarlier?(): Promise<void>;
    loadEarlierLabel?: string;
    /** When this changes, the list scrolls to the bottom, e.g. when it shows another conversation. */
    scrollResetKey?: string;
    className?: string;
    style?: React.CSSProperties;
}

const NEAR_BOTTOM_PX = 64;
const NEAR_TOP_PX = 32;
const DEFAULT_HEIGHT = 40;
const VIRTUAL_MARGIN_PX = 1200;
/** How many times `scrollToBlock` scrolls toward a block that hasn't rendered yet. */
const MAX_SCROLL_STEPS = 30;
const SCROLL_STEP_MS = 50;
const useIsoLayoutEffect = typeof window !== 'undefined' ? useLayoutEffect : useEffect;

/** A scrolling list of blocks of any kinds, drawn by plugins, as a tree whose groups the user can
 *  collapse. On heads that render HTML, it renders only the blocks near the viewport (where the
 *  browser can tell), follows new content while scrolled to the bottom, and loads earlier blocks
 *  when scrolled to the top; other heads render every visible block in a `c.Scroller` that
 *  follows new content while scrolled to the bottom, between the header and footer (which HTML
 *  pins with `sticky`), with a button that loads earlier blocks. It knows nothing of what the
 *  blocks are: see e.g. `decomposeTurns` for a conversation's. */
export function BlockList<B extends Block, C>(p: BlockListProps<B, C>) {
    const scrollRef = useRef<HTMLDivElement>(null);
    const stickToBottomRef = useRef(true);
    const loadingEarlierRef = useRef(false);
    /** The scroll position before earlier blocks load, until the first block changes. */
    const pendingAnchorRef = useRef<{ height: number; top: number; firstKey?: string } | undefined>(undefined);
    const [ownExpanded, setOwnExpanded] = useState<ReadonlyMap<string, boolean>>(new Map());
    const [follower] = useState(makeBottomFollower);
    follower.resetIfChanged(p.scrollResetKey);
    const { plugins, context } = p;

    // One set, updated in place, since TreeListCore remounts all rows when it gets another
    const [expandedKeys] = useState(() => new Set<string>());
    const expandedList = findExpandedKeys(p.blocks, ownExpanded);
    if (expandedList.length !== expandedKeys.size || expandedList.some(key => !expandedKeys.has(key))) {
        expandedKeys.clear();
        for (const key of expandedList) {
            expandedKeys.add(key);
        }
    }

    useEffect(() => {
        stickToBottomRef.current = true;
        pendingAnchorRef.current = undefined;
        scrollToBottom();
    }, [p.scrollResetKey]);

    const blocksRef = useRef(p.blocks);
    blocksRef.current = p.blocks;
    useImperativeHandle(p.handleRef, () => ({ scrollToBlock, getElement: () => scrollRef.current }));

    // After every render: keep the prepended blocks from moving the view, or follow new content
    useIsoLayoutEffect(() => {
        const el = scrollRef.current;
        const anchor = pendingAnchorRef.current;
        if (el && anchor && anchor.firstKey !== p.blocks[0]?.key) {
            pendingAnchorRef.current = undefined;
            const delta = el.scrollHeight - anchor.height;
            if (delta > 0) {
                el.scrollTop = anchor.top + delta;
            }
        } else if (stickToBottomRef.current && !anchor) {
            scrollToBottom();
        }
    });

    // Content can also grow without a render of the list, e.g. as an image loads
    useEffect(() => {
        const el = scrollRef.current;
        if (!el || typeof ResizeObserver === 'undefined') {
            return;
        }
        const observer = new ResizeObserver(() => {
            if (stickToBottomRef.current) {
                scrollToBottom();
            }
        });
        for (const child of Array.from(el.children)) {
            observer.observe(child);
        }
        return () => observer.disconnect();
    });

    const loadEarlierButton = p.hasEarlier && p.onLoadEarlier && (
        <m.Button className="arc-btn arc-load-earlier" onClick={() => void loadEarlier()}>
            {p.loadEarlierLabel ?? t('Load earlier')}
        </m.Button>
    );
    const fallback = (
        <c.FlexCol gap={0} {...makePartProps({ className: p.className, style: p.style }, 'arc-block-list')}>
            {p.header}
            <c.Scroller direction="vertical" className="arc-block-list-scroller" scrollY={follower}>
                <BottomFollowerRange follower={follower} />
                {loadEarlierButton}
                {p.blocks.length === 0 ? p.emptyState
                    : <BlockRows blocks={p.blocks} depth={0} isExpanded={key => expandedKeys.has(key)}
                        renderBlock={(block, depth) => renderBlock(block as B, depth)} />}
            </c.Scroller>
            {p.footer}
        </c.FlexCol>
    );

    return (
        <c.Html fallback={fallback}>
            <div ref={scrollRef} className={cx('arc-block-list', p.className)} style={p.style} onScroll={handleScroll}>
                {p.header}
                {loadEarlierButton}
                {p.blocks.length === 0 ? p.emptyState : (
                    <TreeListCore<Block, string>
                        list={[...p.blocks]}
                        getChildren={block => (block.children ? [...block.children] : undefined)}
                        getKey={block => block.key}
                        getSelKey={block => block.key}
                        selMode="noSelect"
                        expandedParents={expandedKeys}
                        renderTreeIndent={renderNoIndent}
                        onClickItem={() => 'abort'}
                        itemProps={node => ({
                            className: cx('arc-list-block', `arc-list-block-${node.item.kind}`, node.item.className),
                            style: { alignItems: 'stretch' },
                            noPadding: true,
                        })}
                        virtualize={{
                            height: block => plugins.estimateHeight?.(block as B) ?? DEFAULT_HEIGHT,
                            margin: VIRTUAL_MARGIN_PX,
                            containerRef: scrollRef as React.RefObject<HTMLDivElement>,
                        }}
                        renderItem={node => (
                            // TreeListCore draws rows in its own components, which aren't reactive
                            <Observer>{() => renderBlock(node.item as B, node.depth)}</Observer>
                        )}
                    />
                )}
                {p.footer}
            </div>
        </c.Html>
    );

    function renderBlock(block: B, depth: number): ReactNode {
        const isExpanded = expandedKeys.has(block.key);
        const renderer = plugins.renderers[block.kind as B['kind']] as BlockRenderer<B, C> | undefined;
        const row: BlockRowState = {
            depth,
            isExpanded,
            setExpanded: expanded => setExpanded(block, expanded),
        };
        let content: ReactNode = renderer?.(block, context, row) ?? null;
        for (const annotator of plugins.annotators ?? []) {
            content = annotator.annotate(content, block, context);
        }
        return (
            <c.Div className="arc-list-block-content" htmlDiv={{ ['data-block-key' as string]: block.key }}>
                {content}
            </c.Div>
        );
    }

    function setExpanded(block: B, expanded: boolean) {
        const isHandled = p.onToggleExpanded ? p.onToggleExpanded(block, expanded) !== false : false;
        if (!isHandled) {
            setOwnExpanded(previous => new Map(previous).set(block.key, expanded));
        }
    }

    function scrollToBlock(key: string, findTarget?: (block: HTMLElement) => HTMLElement | undefined) {
        const path = findBlockPath(p.blocks, key);
        if (!path) {
            return;
        }
        for (const group of path.slice(0, -1)) {
            if (!expandedKeys.has(group.key)) {
                setExpanded(group as B, true);
            }
        }
        stickToBottomRef.current = false;
        let steps = 0;
        step();

        // Rows far off-screen are placeholders, so scroll toward the block until it renders
        function step() {
            const el = scrollRef.current;
            if (!el) {
                return;
            }
            const rows = Array.from(el.querySelectorAll<HTMLElement>('[data-block-key]'));
            const row = rows.find(item => item.dataset.blockKey === key);
            if (row) {
                (findTarget?.(row) ?? row).scrollIntoView({ block: 'center', behavior: 'smooth' });
                return;
            }
            if (steps++ >= MAX_SCROLL_STEPS) {
                return;
            }
            const order = flattenBlockKeys(blocksRef.current);
            const target = order.indexOf(key);
            const shown = rows.map(item => order.indexOf(item.dataset.blockKey ?? ''));
            if (steps === 1 || shown.length === 0) {
                el.scrollTop = (target / Math.max(1, order.length)) * el.scrollHeight - el.clientHeight / 2;
            } else {
                el.scrollTop += target < Math.min(...shown) ? -el.clientHeight : el.clientHeight;
            }
            setTimeout(step, SCROLL_STEP_MS);
        }
    }

    function scrollToBottom() {
        const el = scrollRef.current;
        if (el) {
            el.scrollTop = el.scrollHeight;
        }
    }

    function handleScroll() {
        const el = scrollRef.current;
        if (el) {
            stickToBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight <= NEAR_BOTTOM_PX;
            if (p.hasEarlier && el.scrollTop <= NEAR_TOP_PX) {
                void loadEarlier();
            }
        }
    }

    async function loadEarlier() {
        const el = scrollRef.current;
        if (!p.onLoadEarlier || loadingEarlierRef.current) {
            return;
        }
        loadingEarlierRef.current = true;
        stickToBottomRef.current = false;
        follower.stopFollowing();
        const firstKey = p.blocks[0]?.key;
        pendingAnchorRef.current = el ? { height: el.scrollHeight, top: el.scrollTop, firstKey } : undefined;
        try {
            await p.onLoadEarlier();
        } catch {
            // Scrolling up again tries again
            pendingAnchorRef.current = undefined;
        } finally {
            loadingEarlierRef.current = false;
            // Once React has rendered what loaded, forget the anchor if nothing was prepended
            setTimeout(() => {
                if (pendingAnchorRef.current?.firstKey === firstKey) {
                    pendingAnchorRef.current = undefined;
                }
            });
        }
    }
}

/** Renders `blocks` and the children of the expanded ones, for heads without TreeListCore. */
function BlockRows(p: {
    blocks: readonly Block[];
    depth: number;
    isExpanded(key: string): boolean;
    renderBlock(block: Block, depth: number): ReactNode;
}) {
    return (
        <>
            {p.blocks.map(block => (
                <React.Fragment key={block.key}>
                    <c.Div className={cx('arc-list-block', `arc-list-block-${block.kind}`, block.className)}>
                        <Observer>{() => p.renderBlock(block, p.depth)}</Observer>
                    </c.Div>
                    {block.children && p.isExpanded(block.key) && <BlockRows {...p} blocks={block.children}
                        depth={p.depth + 1} />}
                </React.Fragment>
            ))}
        </>
    );
}

function findExpandedKeys(blocks: readonly Block[], overrides: ReadonlyMap<string, boolean>): string[] {
    const keys: string[] = [];
    addKeys(blocks);
    return keys;

    function addKeys(level: readonly Block[]) {
        for (const block of level) {
            if (block.children?.length && (overrides.get(block.key) ?? block.isExpanded)) {
                keys.push(block.key);
                addKeys(block.children);
            }
        }
    }
}

/** Finds the block with `key` and the groups it's in, outermost first. */
function findBlockPath(blocks: readonly Block[], key: string): Block[] | undefined {
    for (const block of blocks) {
        if (block.key === key) {
            return [block];
        }
        const inner = block.children && findBlockPath(block.children, key);
        if (inner) {
            return [block, ...inner];
        }
    }
    return undefined;
}

function flattenBlockKeys(blocks: readonly Block[]): string[] {
    return blocks.flatMap(block => [block.key, ...flattenBlockKeys(block.children ?? [])]);
}

function renderNoIndent() {
    return null;
}

/** Gets the native list's measured scroll range from its enclosing Scroller. */
function BottomFollowerRange(p: { follower: ReturnType<typeof makeBottomFollower> }) {
    const scroller = useContext(ScrollerContext);
    p.follower.setRange(scroller ? Math.max(0, scroller.y.contentSize - scroller.y.viewSize) : 0);
    return null;
}

/** Makes a scroll-position holder that requests the bottom (`Infinity`) until the user scrolls
 *  up, and resumes following when they reach the current bottom. BlockList resets it when the
 *  conversation changes; BottomFollowerRange supplies the Scroller's measured range. */
function makeBottomFollower() {
    let y = 0, range = 0, isFollowing = true, lastKey: unknown;
    return {
        get: () => (isFollowing ? Infinity : y),
        set(value: number) {
            y = value;
            isFollowing = value >= range - 1;
        },
        setRange(value: number) {
            range = value;
        },
        stopFollowing() {
            isFollowing = false;
        },
        resetIfChanged(key: unknown) {
            if (key !== lastKey) {
                lastKey = key;
                y = 0;
                isFollowing = true;
            }
        },
    };
}

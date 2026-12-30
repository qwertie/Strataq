import type { StyleProperties } from '@loyc/hydral/css';
import { c, isHtmlHead, m, type ElementEventProps, type ElementFocusEvent } from '@loyc/hydral/react';
import type {} from '@loyc/hydral-html';
import React, { useEffect, useRef, useState, type ReactNode } from 'react';

import { Slot, useChatConfig } from '../config.js';
import { reactive } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import { t } from '../translation.js';
import type { BlockAnnotation, PartStyle, TextSizeLevel } from '../types.js';

/** Dimensions of one horizontal hidden-size bar row inside the left gutter. */
export interface HiddenBarRow {
    widthPx: number;
    heightPx: number;
    gapTopPx: number;
}

/** Size of the content a collapsed block hides. */
export interface HiddenSize {
    /** Characters of the hidden content, always counted exactly. */
    chars: number;
    /** Characters the bars are sized from: `chars`, or four per token when a tool gave a count. */
    barChars: number;
    /** Tokens of the hidden content, when every hidden part reported a count. */
    tokens?: number;
}

/** Named soft highlight swatches shown in the block style popover. */
export interface HighlightSwatch {
    key: string;
    label: string;
    color: string;
}

/** Built-in soft highlight color palette for block annotations. */
export const HIGHLIGHT_SWATCHES: readonly HighlightSwatch[] = [
    { key: 'yellow', label: 'Yellow', color: 'rgba(253, 224, 71, 0.28)' },
    { key: 'green', label: 'Green', color: 'rgba(134, 239, 172, 0.28)' },
    { key: 'blue', label: 'Blue', color: 'rgba(147, 197, 253, 0.28)' },
    { key: 'pink', label: 'Pink', color: 'rgba(249, 168, 212, 0.28)' },
    { key: 'purple', label: 'Purple', color: 'rgba(216, 180, 254, 0.28)' },
];

/** Props for `BlockGutter`. */
export interface BlockGutterProps extends PartStyle {
    /** Out-of-band user annotation (collapsed, size, highlight). */
    annotation?: BlockAnnotation;
    /** Controlled collapsed override; defaults to `annotation?.collapsed ?? false`. */
    collapsed?: boolean;
    /** Hidden content, drawn as wrapping bars in the 47px left gutter when `barChars` > 0. */
    hiddenSize?: HiddenSize;
    /** Single-line preview shown when collapsed; clicking it expands the block. */
    collapsedPreview?: ReactNode;
    /** Single line shown above `children` when expanded; clicking it collapses the block. */
    header?: ReactNode;
    /** Source text offered by the style menu's "Copy original text" command. */
    originalText?: string;
    /** Whether to render the style menu button (default: true). */
    showStyleMenu?: boolean;
    /** Whether the style menu offers "Word wrap" for preformatted text. */
    canWordWrap?: boolean;
    /** Called when the user toggles collapse/expand. */
    onToggleCollapse?: (collapsed: boolean) => void;
    /** Called when the user edits block annotation settings (collapse, size, highlight). */
    onChangeAnnotation?: (patch: Partial<BlockAnnotation>) => void;
    /** Called when the user clicks the add-note button in the right margin. */
    onAddNote?: () => void;
    /** Optional notes floated at the right of the block body, which its text wraps around. */
    marginNotes?: ReactNode;
    /** Block content shown when expanded. */
    children: ReactNode;
}

const SIZE_LEVELS: readonly { value: TextSizeLevel; label: string }[] = [
    { value: 'sm', label: 'Shrunk' },
    { value: 'md', label: 'Normal' },
    { value: 'lg', label: 'Large' },
];

const SIZE_FONT_MAP: Record<TextSizeLevel, string | undefined> = {
    sm: '0.85em',
    md: undefined,
    lg: '1.18em',
};

/** Computes wrapping horizontal context-bar rows for `barChars` characters of hidden content.
 *  Scale is 1px per 40 characters (min 2px when `barChars > 0`), wrapping at `maxBarPx`
 *  (default 49px). Rows are 4px tall with a 1px vertical gap, or 3px tall when there are more
 *  than 4 rows. */
export function computeHiddenBars(barChars: number, maxBarPx = 49): HiddenBarRow[] {
    if (barChars <= 0 || maxBarPx <= 0) {
        return [];
    }
    const totalPx = Math.max(2, Math.round(barChars / 40));
    const count = Math.ceil(totalPx / maxBarPx);
    const rows: HiddenBarRow[] = [];
    for (let i = 0; i < count; i++) {
        rows.push({
            widthPx: Math.min(totalPx - i * maxBarPx, maxBarPx),
            heightPx: count > 4 ? 3 : 4,
            gapTopPx: i ? 1 : 0,
        });
    }
    return rows;
}

/** Measures text as hidden content, sizing its bars from its characters. */
export function measureTextSize(text: string): HiddenSize {
    return { chars: text.length, barChars: text.length };
}

/** Adds up the sizes of several hidden parts, keeping tokens only when every part has them. */
export function sumHiddenSizes(sizes: readonly HiddenSize[]): HiddenSize {
    const total = sizes.reduce(
        (sum, size) => ({ chars: sum.chars + size.chars, barChars: sum.barChars + size.barChars }),
        { chars: 0, barChars: 0 },
    );
    const hasTokens = sizes.length > 0 && sizes.every(size => size.tokens !== undefined);
    return hasTokens ? { ...total, tokens: sizes.reduce((sum, size) => sum + (size.tokens ?? 0), 0) } : total;
}

/** Resolves a named highlight swatch key or raw CSS color string to a CSS background value. */
export function resolveHighlightColor(highlight?: string): string | undefined {
    if (!highlight) {
        return undefined;
    }
    const swatch = HIGHLIGHT_SWATCHES.find(s => s.key === highlight);
    return swatch ? swatch.color : highlight;
}

/** Wraps a transcript block with the 47px left gutter (wrapping hidden-token bars + translucent
 *  18px buttons for collapse and the style menu), an add-note button in the right margin, and
 *  optional notes beside the block's text: floated at its right on heads that render HTML, else
 *  under it, right-aligned. The buttons exist only while the pointer is over the block, focus is
 *  in it, or its menu is open, so they stay out of saved pages and copied text. */
export const BlockGutter = reactive(function BlockGutter(p: BlockGutterProps) {
    const config = useChatConfig();
    const [localAnnotation, setLocalAnnotation] = useState<BlockAnnotation>({});
    const [menuOpen, setMenuOpen] = useState(false);
    const [hovered, setHovered] = useState(false);
    const [focused, setFocused] = useState(false);
    const gutterRef = useRef<HTMLDivElement>(null);
    const styleBtnRef = useRef<HTMLButtonElement>(null);

    const isControlledCollapsed = p.collapsed !== undefined || p.annotation?.collapsed !== undefined
        || Boolean(p.onToggleCollapse || p.onChangeAnnotation);
    const isCollapsed = p.collapsed !== undefined
        ? p.collapsed
        : (isControlledCollapsed ? Boolean(p.annotation?.collapsed) : Boolean(localAnnotation.collapsed));

    const annotation = p.onChangeAnnotation ? p.annotation ?? {} : { ...p.annotation, ...localAnnotation };
    const activeSize: TextSizeLevel = annotation.size ?? 'md';
    const activeHighlight = annotation.highlight;
    const highlightBg = resolveHighlightColor(activeHighlight);

    const hiddenSize = p.hiddenSize ?? { chars: 0, barChars: 0 };
    const bars = computeHiddenBars(hiddenSize.barChars, 41);
    const showStyleMenu = p.showStyleMenu !== false;
    const marginNotes = config.allowNotes === false ? undefined : p.marginNotes;
    const onAddNote = config.allowNotes === false ? undefined : p.onAddNote;

    // Closes the menu on a press outside the gutter or on Escape (on heads with a DOM)
    useEffect(() => {
        if (!menuOpen || typeof document === 'undefined') {
            return;
        }
        document.addEventListener('mousedown', handlePointerDown);
        document.addEventListener('keydown', handleKeyDown);
        return () => {
            document.removeEventListener('mousedown', handlePointerDown);
            document.removeEventListener('keydown', handleKeyDown);
        };

        function handlePointerDown(event: MouseEvent) {
            if (
                gutterRef.current
                && event.target instanceof Node
                && !gutterRef.current.contains(event.target)
            ) {
                setMenuOpen(false);
            }
        }

        function handleKeyDown(event: KeyboardEvent) {
            if (event.key === 'Escape') {
                setMenuOpen(false);
                styleBtnRef.current?.focus();
            }
        }
    }, [menuOpen]);

    const bodyStyle: StyleProperties = {
        flex: 1,
        minWidth: 0,
        ...(SIZE_FONT_MAP[activeSize] ? { fontSize: SIZE_FONT_MAP[activeSize] } : {}),
        ...(highlightBg ? { backgroundColor: highlightBg } : {}),
    };

    const previewTitle = typeof p.collapsedPreview === 'string' ? p.collapsedPreview : undefined;
    const headLine = isCollapsed ? p.collapsedPreview ?? p.children : p.header;
    const showControls = config.blockControls !== false && (hovered || focused || menuOpen);
    const hover = makeHoverHandlers(setHovered);

    return (
        <c.FlexRow
            {...makePartProps(
                p,
                cx(
                    'arc-block',
                    isCollapsed && 'arc-block-collapsed',
                    activeSize !== 'md' && `arc-block-size-${activeSize}`,
                    activeHighlight && 'arc-block-highlighted',
                    annotation.wordWrap && 'arc-block-wrap',
                ),
                { alignItems: 'flex-start', position: 'relative' },
            )}
            gap={0}
            onPointerEnter={hover.onPointerEnter}
            onPointerLeave={hover.onPointerLeave}
            onFocus={() => setFocused(true)}
            onBlur={e => setFocused(isFocusStayingInside(e))}
            htmlDiv={{
                ...hover.htmlDiv,
                ['data-size' as string]: activeSize,
                ['data-highlight' as string]: activeHighlight ?? undefined,
            }}
        >
            <c.Div
                className="arc-gutter"
                htmlDiv={{ ref: gutterRef }}
                style={{
                    width: 'var(--arc-gutter-width, 47px)',
                    flexShrink: 0,
                    position: 'relative',
                    paddingLeft: 2,
                    paddingRight: 4,
                    minHeight: 22,
                }}
            >
                {bars.length > 0 && (
                    <c.FlexCol
                        className="arc-token-bars"
                        title={describeHiddenSize(hiddenSize)}
                        gap={0}
                        style={{ position: 'absolute', top: 2, left: 2 }}
                        htmlDiv={{ ['data-hidden-chars' as string]: hiddenSize.chars }}
                    >
                        {bars.map((bar, idx) => (
                            <c.Div
                                key={idx}
                                className="arc-token-bar"
                                style={{
                                    width: bar.widthPx,
                                    height: bar.heightPx,
                                    marginTop: bar.gapTopPx,
                                    backgroundColor: 'var(--arc-context-bar-bg, rgba(100, 116, 139, 0.22))',
                                    borderRadius: 1,
                                }}
                            />
                        ))}
                    </c.FlexCol>
                )}

                {showControls && <c.FlexCol
                    className={cx('arc-gutter-controls', menuOpen && 'arc-gutter-controls-open')}
                    gap={2}
                    style={{ position: 'absolute', top: 2, left: 22, alignItems: 'center', zIndex: 1 }}
                >
                    <m.Button
                        className="arc-gutter-btn arc-gutter-collapse"
                        aria-label={isCollapsed ? t('Expand block') : t('Collapse block')}
                        aria-expanded={!isCollapsed}
                        title={isCollapsed ? t('Expand block') : t('Collapse block')}
                        onClick={handleToggleCollapse}
                        style={{ height: 18, lineHeight: '16px' }}
                    >
                        {isCollapsed ? '▸' : '▾'}
                    </m.Button>

                    {showStyleMenu && (
                        <m.Button
                            htmlButton={{ ref: styleBtnRef }}
                            className="arc-gutter-btn arc-gutter-style"
                            aria-label={t('Block style')}
                            aria-haspopup="menu"
                            aria-expanded={menuOpen}
                            title={t('Block style')}
                            onClick={() => setMenuOpen(open => !open)}
                            style={{ height: 18, lineHeight: '16px' }}
                        >
                            {config.icons.styleMenu}
                        </m.Button>
                    )}
                    <Slot name="gutter.buttons" />
                </c.FlexCol>}

                {showControls && menuOpen && (
                    <c.FlexCol
                        className="arc-style-popover"
                        role="menu"
                        aria-label={t('Block style options')}
                        style={{ position: 'absolute', top: 42, left: 22, zIndex: 20 }}
                    >
                        <c.FlexRow className="arc-style-section arc-style-sizes">
                            {SIZE_LEVELS.map(level => (
                                <m.Button
                                    key={level.value}
                                    role="menuitemradio"
                                    aria-checked={activeSize === level.value}
                                    className={cx(
                                        'arc-style-size-btn',
                                        activeSize === level.value && 'arc-style-active',
                                    )}
                                    onClick={() => handleSelectSize(level.value)}
                                >
                                    {t(level.label)}
                                </m.Button>
                            ))}
                        </c.FlexRow>

                        <c.FlexRow className="arc-style-section arc-style-highlights">
                            <m.Button
                                role="menuitemradio"
                                aria-checked={!activeHighlight}
                                aria-label={t('Clear highlight')}
                                title={t('Clear highlight')}
                                className={cx(
                                    'arc-style-swatch arc-style-swatch-clear',
                                    !activeHighlight && 'arc-style-active',
                                )}
                                onClick={() => handleSelectHighlight(undefined)}
                            >
                                ×
                            </m.Button>
                            {HIGHLIGHT_SWATCHES.map(swatch => (
                                <m.Button
                                    key={swatch.key}
                                    role="menuitemradio"
                                    aria-checked={activeHighlight === swatch.key}
                                    aria-label={t(swatch.label)}
                                    title={t(swatch.label)}
                                    className={cx(
                                        'arc-style-swatch',
                                        activeHighlight === swatch.key && 'arc-style-active',
                                    )}
                                    style={{ backgroundColor: swatch.color }}
                                    onClick={() => handleSelectHighlight(swatch.key)}
                                />
                            ))}
                        </c.FlexRow>

                        {p.canWordWrap && (
                            <c.FlexRow className="arc-style-section">
                                <m.Button
                                    role="menuitemcheckbox"
                                    aria-checked={Boolean(annotation.wordWrap)}
                                    className="arc-style-menu-item"
                                    onClick={handleToggleWordWrap}
                                >
                                    {annotation.wordWrap ? '✓ ' : ''}{t('Word wrap')}
                                </m.Button>
                            </c.FlexRow>
                        )}

                        {p.originalText !== undefined && (
                            <c.FlexRow className="arc-style-section">
                                <m.Button
                                    role="menuitem"
                                    className="arc-style-menu-item"
                                    onClick={handleCopyOriginalText}
                                >
                                    {t('Copy original text')}
                                </m.Button>
                            </c.FlexRow>
                        )}
                    </c.FlexCol>
                )}
            </c.Div>

            <c.Div className="arc-block-body" style={bodyStyle}>
                {marginNotes && <c.Html><NoteFloatHtml>{marginNotes}</NoteFloatHtml></c.Html>}
                {headLine !== undefined && (
                    <c.Div
                        className={isCollapsed ? 'arc-collapsed-line' : 'arc-block-header'}
                        role="button"
                        htmlDiv={{ tabIndex: 0 }}
                        aria-expanded={!isCollapsed}
                        title={isCollapsed ? previewTitle : undefined}
                        onClick={handleToggleCollapse}
                        onKeyDown={e => {
                            if (e.key === 'Enter' || e.key === ' ') {
                                e.preventDefault();
                                handleToggleCollapse();
                            }
                        }}
                        style={{
                            whiteSpace: 'nowrap',
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                            fontSize: '0.85em',
                            cursor: 'pointer',
                        }}
                    >
                        {headLine}
                    </c.Div>
                )}
                {!isCollapsed && p.children}
                {marginNotes && <c.Html fallback={<NotesBelow>{marginNotes}</NotesBelow>} />}
            </c.Div>

            {onAddNote && config.blockControls !== false && (
                <c.Div className="arc-note-gutter">
                    {showControls && (
                        <m.Button className="arc-icon-btn arc-add-margin-note"
                            title={t('Add note')} aria-label={t('Add note')} onClick={onAddNote}>
                            {config.icons.note}
                        </m.Button>
                    )}
                </c.Div>
            )}
        </c.FlexRow>
    );

    function updateAnnotation(patch: Partial<BlockAnnotation>) {
        if (p.onChangeAnnotation) {
            p.onChangeAnnotation(patch);
        } else {
            setLocalAnnotation(prev => ({ ...prev, ...patch }));
        }
    }

    function handleToggleCollapse() {
        const next = !isCollapsed;
        if (p.onToggleCollapse) {
            p.onToggleCollapse(next);
        } else {
            updateAnnotation({ collapsed: next });
        }
    }

    function handleSelectSize(size: TextSizeLevel) {
        updateAnnotation({ size });
        setMenuOpen(false);
    }

    function handleSelectHighlight(highlight: string | undefined) {
        updateAnnotation({ highlight });
        setMenuOpen(false);
    }

    function handleToggleWordWrap() {
        updateAnnotation({ wordWrap: !annotation.wordWrap });
        setMenuOpen(false);
    }

    function handleCopyOriginalText() {
        setMenuOpen(false);
        if (typeof navigator !== 'undefined') {
            void navigator.clipboard?.writeText(p.originalText ?? '');
        }
    }
});

/** Titles hidden bars with the reported token count when there is one, else the characters. */
function describeHiddenSize(size: HiddenSize): string {
    return size.tokens === undefined
        ? t('{n} hidden characters', { n: size.chars })
        : t('{n} hidden tokens', { n: size.tokens });
}

/** Handlers that call `setHovered` while the pointer is over a widget. On heads that render HTML,
 *  they are mouse events, since after a tap on a touch screen, they stay until the next tap
 *  elsewhere, while pointer events end with the touch; other heads emulate hovering from taps
 *  with pointer events. */
function makeHoverHandlers(setHovered: (hovered: boolean) => void): Pick<ElementEventProps,
    'onPointerEnter' | 'onPointerLeave'> & { htmlDiv?: { onMouseEnter(): void; onMouseLeave(): void } } {
    return isHtmlHead()
        ? { htmlDiv: { onMouseEnter: () => setHovered(true), onMouseLeave: () => setHovered(false) } }
        : { onPointerEnter: () => setHovered(true), onPointerLeave: () => setHovered(false) };
}

/** Whether focus is leaving for an element inside the widget that it is leaving (in a DOM). */
function isFocusStayingInside(event: ElementFocusEvent): boolean {
    const { currentTarget, relatedTarget } = event as Partial<React.FocusEvent>;
    return typeof Node !== 'undefined' && relatedTarget instanceof Node && currentTarget instanceof Node
        && currentTarget.contains(relatedTarget);
}

/** Puts margin notes under a block's text, right-aligned, on heads without floats. */
function NotesBelow(p: { children: ReactNode }) {
    return <c.FlexRow className="arc-notes-below" style={{ justifyContent: 'flex-end' }}>{p.children}</c.FlexRow>;
}

/** Floats margin notes at the right of a block body, so its text wraps around them only where
 *  they are, with a draggable left border that sets their width. */
function NoteFloatHtml(p: { children: ReactNode }) {
    const box = useRef<HTMLDivElement>(null);
    const [width, setWidth] = useState<number>();
    const [measured, setMeasured] = useState<{ width: number; max: number }>();

    useEffect(() => {
        const el = box.current;
        const body = el?.parentElement;
        if (!el || !body || typeof ResizeObserver === 'undefined') {
            return;
        }
        const observer = new ResizeObserver(() => {
            setMeasured({ width: el.offsetWidth, max: Math.round(body.clientWidth * 0.6) });
        });
        observer.observe(el);
        observer.observe(body);
        return () => observer.disconnect();
    }, []);

    const current = measured?.width || width || 200;
    const min = Math.min(100, measured?.max ?? 100);

    return (
        <div ref={box} className="arc-note-float" style={width ? { width } : undefined}>
            <m.Draggable className="arc-note-divider" role="separator" keyStep={16}
                aria-orientation="vertical" aria-label={t('Resize margin note')}
                aria-valuemin={min} aria-valuemax={measured?.max} aria-valuenow={current}
                aria-valuetext={t('{n} pixels', { n: current })}
                xValue={{ get: getWidth, set: resize }} xPerPixel={-1} />
            {p.children}
        </div>
    );

    function getWidth() {
        return box.current?.offsetWidth || current;
    }

    function resize(value: number) {
        setWidth(Math.min(measured?.max ?? Infinity, Math.max(min, value)));
    }
}

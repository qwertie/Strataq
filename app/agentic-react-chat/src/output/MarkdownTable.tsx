import { c } from '@loyc/hydral/react';
import { DataTable, SortDirection, useWatched, WatchableArray, type DataTableColumn } from 'datatable-tree';
import React, { useMemo, useRef, useState } from 'react';

import { makePartProps } from '../styles.js';
import { t } from '../translation.js';
import type { ParsedMarkdownTable, PartStyle } from '../types.js';
import { PlainTable } from './PlainTable.js';

/** Props for `MarkdownTable`. */
export interface MarkdownTableProps extends PartStyle {
    table: ParsedMarkdownTable;
    /** Height limit of the scrolling table (default: 420). */
    maxHeight?: number | string;
}

interface MarkdownTableRow {
    index: number;
    cells: ParsedMarkdownTable['rows'][number];
}

/** Average width of a character at the table's font size. */
const CHAR_PX = 7.5;
/** Room for cell padding and the sort indicator. */
const EXTRA_PX = 24;
/** Text longer than this wraps instead of widening its column further. */
const MAX_TEXT_CHARS = 48;
/** Words longer than this may break instead of widening their column further. */
const MAX_WORD_CHARS = 24;

/** Renders a parsed Markdown table with `datatable-tree`'s `DataTable`, so users can sort, unsort
 *  and resize its columns. Pass it as `markdownRenderers.table`, and import
 *  'datatable-tree/datatable.css' once alongside 'agentic-react-chat/chat.css'. Heads that cannot
 *  render HTML show a `PlainTable`. */
export function MarkdownTable(p: MarkdownTableProps) {
    return (
        <c.Html fallback={<PlainTable table={p.table} className={p.className} style={p.style} />}>
            <MarkdownTableHtml {...p} />
        </c.Html>
    );
}

function MarkdownTableHtml(p: MarkdownTableProps) {
    const [sortBy] = useState(() => new WatchableArray<[string, SortDirection]>());
    useWatched(sortBy);
    // Widths the user dragged, which outlast new suggestions as a streaming table grows
    const draggedWidths = useRef(new Map<number, number>());

    const rows = useMemo<MarkdownTableRow[]>(
        () => p.table.rows.map((cells, index) => ({ index, cells })),
        [p.table.rows],
    );

    const columns = useMemo<DataTableColumn<MarkdownTableRow>[]>(() => {
        const widths = getMarkdownTableColumnWidths(p.table);
        return p.table.headers.map((header, col) => {
            const align = p.table.align[col];
            return {
                name: `col_${col}`,
                heading: header.raw ? header.content : t('Column {n}', { n: col + 1 }),
                width: {
                    get: () => draggedWidths.current.get(col) ?? widths[col],
                    set: (width: number) => draggedWidths.current.set(col, width),
                },
                getValue: row => parseSortableValue(row.cells[col]?.raw ?? ''),
                renderCell: row => (
                    <div style={align ? { textAlign: align } : undefined}>
                        {row.item.cells[col]?.content ?? ''}
                    </div>
                ),
            };
        });
    }, [p.table]);

    return (
        <div {...makePartProps(p, 'arc-md-datatable')}>
            {sortBy.length > 0 && (
                <button type="button" className="arc-btn arc-md-datatable-reset" onClick={() => sortBy.clear()}>
                    {t('Reset sort')}
                </button>
            )}
            <DataTable<MarkdownTableRow, number>
                list={rows}
                columns={columns}
                columnsToSortBy={sortBy}
                getKey={row => row.index}
                style={{ maxHeight: p.maxHeight ?? 420 }}
            />
        </div>
    );
}

/** Chooses a starting width in pixels for each column of `table` from its visible text: wide
 *  enough for the heading, for nearly all cells up to 48 characters (the 90th percentile, so one
 *  long cell doesn't widen its column), and for the longest word up to 24 characters. The table
 *  shares out any remaining space in proportion to these widths. */
export function getMarkdownTableColumnWidths(table: ParsedMarkdownTable): number[] {
    return table.headers.map((header, col) => {
        const texts = table.rows.map(row => getVisibleText(row[col]?.raw ?? ''));
        const lengths = texts.map(text => text.length).sort((a, b) => a - b);
        const typicalChars = lengths[Math.ceil(lengths.length * 0.9) - 1] ?? 0;
        let longestWord = 0;
        for (const text of texts) {
            for (const word of text.split(/\s+/)) {
                longestWord = Math.max(longestWord, word.length);
            }
        }
        const chars = Math.max(
            getVisibleText(header.raw).length,
            Math.min(typicalChars, MAX_TEXT_CHARS),
            Math.min(longestWord, MAX_WORD_CHARS),
        );
        return Math.round(chars * CHAR_PX + EXTRA_PX);
    });
}

/** Approximates the text that Markdown source shows (link text without URLs, no emphasis marks). */
function getVisibleText(markdown: string): string {
    return markdown.replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1').replace(/[*_`~]/g, '').trim();
}

/** Parses numbers (with optional commas/percent) as numbers so numeric columns sort numerically. */
function parseSortableValue(raw: string): number | string {
    const trimmed = raw.trim().replace(/,/g, '').replace(/%$/, '');
    if (trimmed !== '' && /^-?\d+(\.\d+)?$/.test(trimmed)) {
        return Number(trimmed);
    }
    return raw.trim();
}

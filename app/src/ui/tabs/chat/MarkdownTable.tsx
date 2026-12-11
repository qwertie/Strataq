import { type ParsedMarkdownTable } from 'agentic-react-chat';
import { SortDirection, useWatched, WatchableArray, type DataTableColumn } from 'datatable-tree';
import { useMemo, useState } from 'react';

import { Table } from '../../common/Table.tsx';
import { t } from '../../i18n.ts';

interface MarkdownTableRow {
    index: number;
    cells: ParsedMarkdownTable['rows'][number];
}

/** Renders a parsed Markdown table with `datatable-tree`'s `DataTable` so users can sort, unsort, and resize
 *  columns directly inside chat responses. */
export function MarkdownTable(p: { table: ParsedMarkdownTable }) {
    const [sortBy] = useState(() => new WatchableArray<[string, SortDirection]>());
    useWatched(sortBy);

    const rows = useMemo<MarkdownTableRow[]>(
        () => p.table.rows.map((cells, index) => ({ index, cells })),
        [p.table.rows],
    );

    const columns = useMemo<DataTableColumn<MarkdownTableRow>[]>(() => p.table.headers.map((h, colIndex) => {
        const align = p.table.align[colIndex];
        return {
            name: `col_${colIndex}`,
            heading: h.raw || `Column ${colIndex + 1}`,
            width: Math.min(280, Math.max(90, (h.raw.length + 4) * 9)),
            getValue: row => parseSortableValue(row.cells[colIndex]?.raw ?? ''),
            renderCell: row => (
                <div style={align ? { textAlign: align } : undefined}>
                    {row.item.cells[colIndex]?.content ?? ''}
                </div>
            ),
        };
    }), [p.table.headers, p.table.align]);

    return (
        <div className="strataq-md-table">
            {sortBy.length > 0 && (
                <div style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: 4 }}>
                    <button type="button" className="arc-btn" style={{ padding: '2px 8px', fontSize: 11.5 }}
                        onClick={() => sortBy.clear()}>
                        {t('Reset sort')}
                    </button>
                </div>
            )}
            <Table<MarkdownTableRow, number>
                list={rows}
                columns={columns}
                columnsToSortBy={sortBy}
                getKey={row => row.index}
                maxHeight={420}
            />
        </div>
    );
}

/** Parses numbers (with optional commas/percent) as numbers so numeric Markdown columns sort numerically. */
function parseSortableValue(raw: string): number | string {
    const trimmed = raw.trim().replace(/,/g, '').replace(/%$/, '');
    if (trimmed !== '' && /^-?\d+(\.\d+)?$/.test(trimmed))
        return Number(trimmed);
    return raw.trim();
}

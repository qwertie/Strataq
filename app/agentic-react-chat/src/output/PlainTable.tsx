import { c } from '@loyc/hydral/react';
import React from 'react';

import { makePartProps } from '../styles.js';
import type { ParsedMarkdownTable, PartStyle } from '../types.js';

/** Props for `PlainTable`. */
export interface PlainTableProps extends PartStyle {
    table: ParsedMarkdownTable;
}

/** Draws a parsed Markdown table as rows of equally wide cells, without HTML's `<table>`, for heads
 *  that cannot render HTML. */
export function PlainTable(p: PlainTableProps) {
    const { headers, align, rows } = p.table;
    return (
        <c.FlexCol {...makePartProps(p, 'arc-plain-table')} gap={0} role="table">
            <c.FlexRow className="arc-plain-table-row arc-plain-table-head" gap={0} role="row">
                {headers.map((header, col) => (
                    <c.Div key={col} className="arc-plain-table-cell" role="columnheader"
                        style={getCellStyle(align[col])}>
                        {header.content}
                    </c.Div>
                ))}
            </c.FlexRow>
            {rows.map((row, rowIdx) => (
                <c.FlexRow key={rowIdx} className="arc-plain-table-row" gap={0} role="row">
                    {row.map((cell, col) => (
                        <c.Div key={col} className="arc-plain-table-cell" role="cell" style={getCellStyle(align[col])}>
                            {cell.content}
                        </c.Div>
                    ))}
                </c.FlexRow>
            ))}
        </c.FlexCol>
    );
}

function getCellStyle(align: ParsedMarkdownTable['align'][number]) {
    return align ? { flex: 1, minWidth: 0, textAlign: align } : { flex: 1, minWidth: 0 };
}

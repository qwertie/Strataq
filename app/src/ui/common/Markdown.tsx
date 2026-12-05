import { memo, type ReactNode } from 'react';

/** Shows Markdown text as React elements: headings, paragraphs, lists, quotes, pipe tables, fenced code,
 *  `code`, **bold**, *italics* and [links](https://…). No HTML in the text is interpreted, so a model's answer
 *  cannot run scripts. Text that is still streaming renders as well as it can (an open code fence is code). */
export const Markdown = memo(function Markdown(p: { text: string }) {
    return <>{parseBlocks(p.text)}</>;
});

function parseBlocks(text: string): ReactNode[] {
    const lines = text.replace(/\r\n/g, '\n').split('\n');
    const out: ReactNode[] = [];
    let i = 0;
    while (i < lines.length) {
        const line = lines[i];
        const fence = /^\s*(```+|~~~+)\s*([\w+-]*)/.exec(line);
        if (fence) {
            const body: string[] = [];
            for (i++; i < lines.length && !lines[i].trim().startsWith(fence[1]); i++)
                body.push(lines[i]);
            i++;
            out.push(<pre key={out.length} title={fence[2] || undefined}><code>{body.join('\n')}</code></pre>);
            continue;
        }
        const heading = /^(#{1,6})\s+(.*)$/.exec(line);
        if (heading) {
            const size = Math.max(14, 20 - heading[1].length * 2);
            out.push(<div key={out.length} style={{ fontWeight: 600, fontSize: size, margin: '0.6em 0 0.2em' }}>
                {parseInline(heading[2])}</div>);
            i++;
            continue;
        }
        if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
            out.push(<hr key={out.length}/>);
            i++;
            continue;
        }
        if (/^\s*\|.*\|\s*$/.test(line) && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1] ?? '')) {
            const rows: string[][] = [];
            for (; i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i]); i++)
                rows.push(lines[i].trim().slice(1, -1).split('|').map(c => c.trim()));
            out.push(
                <table key={out.length} className="md-table"><tbody>
                    {rows.filter((_, r) => r !== 1).map((cells, r) =>
                        <tr key={r}>{cells.map((c, j) => r === 0 ? <th key={j}>{parseInline(c)}</th>
                            : <td key={j}>{parseInline(c)}</td>)}</tr>)}
                </tbody></table>);
            continue;
        }
        const list = /^\s*([-*+]|\d+[.)])\s+/.exec(line);
        if (list) {
            const ordered = /\d/.test(list[1]);
            const items: string[] = [];
            for (; i < lines.length; i++) {
                const m = /^\s*([-*+]|\d+[.)])\s+(.*)$/.exec(lines[i]);
                if (m)
                    items.push(m[2]);
                else if (/^\s{2,}\S/.test(lines[i]) && items.length)
                    items[items.length - 1] += '\n' + lines[i].trim();
                else
                    break;
            }
            const children = items.map((item, j) => <li key={j}>{parseInline(item)}</li>);
            out.push(ordered ? <ol key={out.length}>{children}</ol> : <ul key={out.length}>{children}</ul>);
            continue;
        }
        if (line.startsWith('>')) {
            const quoted: string[] = [];
            for (; i < lines.length && lines[i].startsWith('>'); i++)
                quoted.push(lines[i].replace(/^>\s?/, ''));
            out.push(<blockquote key={out.length}>{parseBlocks(quoted.join('\n'))}</blockquote>);
            continue;
        }
        if (!line.trim()) {
            i++;
            continue;
        }
        const para: string[] = [];
        for (; i < lines.length && lines[i].trim()
            && !/^\s*(```|~~~|#{1,6}\s|>|[-*+]\s|\d+[.)]\s|\|)/.test(lines[i]); i++)
            para.push(lines[i]);
        if (!para.length)
            para.push(lines[i++]);
        out.push(<p key={out.length}>{parseInline(para.join('\n'))}</p>);
    }
    return out;
}

/** Inline markup, in the order of precedence: code spans, links, bold, italics. `_italics_` is left out, as it
 *  would mangle snake_case names. */
const INLINE =
    /(`+)([\s\S]*?)\1|\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)|\*\*([\s\S]+?)\*\*|__([\s\S]+?)__|\*([^*\n]+)\*/g;

function parseInline(text: string): ReactNode[] {
    const out: ReactNode[] = [];
    let pos = 0;
    for (const m of text.matchAll(INLINE)) {
        if (m.index > pos)
            out.push(text.slice(pos, m.index));
        const key = out.length;
        if (m[1])
            out.push(<code key={key}>{m[2]}</code>);
        else if (m[3])
            out.push(<a key={key} href={m[4]} target="_blank" rel="noreferrer noopener">{parseInline(m[3])}</a>);
        else if (m[5] ?? m[6])
            out.push(<b key={key}>{parseInline(m[5] ?? m[6])}</b>);
        else
            out.push(<i key={key}>{parseInline(m[7])}</i>);
        pos = m.index + m[0].length;
    }
    if (pos < text.length)
        out.push(text.slice(pos));
    return out;
}

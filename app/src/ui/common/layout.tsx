import { useState, type CSSProperties, type HTMLAttributes, type ReactNode } from 'react';

import { InfoTip } from './InfoTip.tsx';

/** Props shared by `FlexRow` and `FlexColumn`. */
export type FlexProps = HTMLAttributes<HTMLDivElement> & {
    /** Space between children in pixels (default 8). */
    gap?: number;
    /** Cross-axis alignment of children (CSS `align-items`). */
    align?: CSSProperties['alignItems'];
    /** Main-axis distribution of children (CSS `justify-content`). */
    justify?: CSSProperties['justifyContent'];
    wrap?: boolean;
};

/** Lays its children out left to right with a gap between them. */
export function FlexRow(p: FlexProps) {
    return <div {...flexAttrs(p, 'row')}/>;
}

/** Lays its children out top to bottom with a gap between them. */
export function FlexColumn(p: FlexProps) {
    return <div {...flexAttrs(p, 'column')}/>;
}

/** A titled box that groups related content, optionally with an explanation behind an InfoTip. */
export function Section(p: { title: ReactNode; info?: ReactNode; actions?: ReactNode; children: ReactNode;
    style?: CSSProperties }) {
    return (
        <section className="section" style={p.style}>
            <FlexRow align="center" className="section-title">
                <h2>{p.title}</h2>
                {p.info && <InfoTip>{p.info}</InfoTip>}
                <div style={{ flex: 1 }}/>
                {p.actions}
            </FlexRow>
            {p.children}
        </section>);
}

/** Content hidden behind a clickable heading, e.g. "Advanced settings". Children are rendered only while
 *  expanded. */
export function Expander(p: { title: ReactNode; initiallyOpen?: boolean; children: ReactNode }) {
    const [open, setOpen] = useState(p.initiallyOpen ?? false);
    return (
        <div className="expander">
            <button type="button" className="expander-head" aria-expanded={open} onClick={() => setOpen(!open)}>
                <span className="expander-arrow">{open ? '▾' : '▸'}</span> {p.title}
            </button>
            {open && <div className="expander-body">{p.children}</div>}
        </div>);
}

function flexAttrs(p: FlexProps, direction: 'row' | 'column'): HTMLAttributes<HTMLDivElement> {
    const { gap = 8, align, justify, wrap, style, ...rest } = p;
    return {
        ...rest,
        style: {
            display: 'flex', flexDirection: direction, gap, alignItems: align, justifyContent: justify,
            flexWrap: wrap ? 'wrap' : undefined, ...style,
        },
    };
}

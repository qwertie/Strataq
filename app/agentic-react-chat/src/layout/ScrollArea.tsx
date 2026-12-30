import { c, isHtmlHead, type DivProps } from '@loyc/hydral/react';
import type {} from '@loyc/hydral-html';

/** A `c.Div` that a style sheet makes scroll (with `overflow: auto`) on heads that render HTML,
 *  and a vertical `c.Scroller` on other heads, where a Div can't scroll. There, its children are
 *  in the Scroller's part `content`, and `htmlDiv` is ignored. */
export function ScrollArea(p: DivProps) {
    if (isHtmlHead()) {
        return <c.Div {...p} />;
    }
    const { htmlDiv: _, ...rest } = p;
    return <c.Scroller direction="vertical" {...rest} />;
}

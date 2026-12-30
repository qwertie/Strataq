import type { Head } from '@loyc/hydral/react';
import { createContext, createElement, useContext, type ComponentType } from 'react';

/** True for widgets that should come from the inner head of a `makeSplitHead`. */
export const InnerHeadContext = createContext(false);

/** Combines two heads, since a page has one set of widget registries (`e`, `c`, `m`, `s`): each
 *  widget comes from `inner` where `InnerHeadContext` is true, e.g. in a terminal, and from `outer`
 *  elsewhere on the page. Code that isn't a widget, such as `isHtmlHead()` and `installTheme`,
 *  can't tell where it is, so it gets `inner`'s answer. */
export function makeSplitHead(outer: Head, inner: Head): Head {
    return {
        e: splitWidgets(outer.e, inner.e),
        c: splitWidgets(outer.c, inner.c),
        m: splitWidgets(outer.m, inner.m),
        s: splitWidgets(outer.s, inner.s),
        rendersHtml: inner.rendersHtml,
        installTheme: inner.installTheme,
        useClipboard: () => (useContext(InnerHeadContext) ? inner : outer).useClipboard!(),
    };
}

function splitWidgets<W extends object>(outer: W = {} as W, inner: W = {} as W): W {
    const names = Object.keys({ ...outer, ...inner }) as (keyof W & string)[];
    return Object.fromEntries(names.map(name => [name, splitWidget(name)])) as W;

    function splitWidget(name: keyof W) {
        // A widget is a component, or for the HTML head's SVG shapes, a tag
        type Widget = ComponentType<object> | string;
        const outerWidget = (outer[name] ?? inner[name]) as Widget;
        const innerWidget = (inner[name] ?? outer[name]) as Widget;
        return (props: object) => createElement(useContext(InnerHeadContext) ? innerWidget : outerWidget, props);
    }
}

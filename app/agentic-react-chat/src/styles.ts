import type { CSSProperties } from 'react';

import type { PartStyle } from './types.js';

/** Joins truthy class names with a space. */
export function cx(...names: (string | false | null | undefined)[]): string | undefined {
    const joined = names.filter(Boolean).join(' ');
    return joined || undefined;
}

/** Builds `{ className, style }` for a component or sub-part. Appends `part.className` to
 *  `defaultClass` by default so callers do not accidentally strip structural classes; set
 *  `part.replaceClass = true` to override the default class completely. */
export function makePartProps(part?: PartStyle, defaultClass?: string, defaultStyle?: CSSProperties): {
    className?: string;
    style?: CSSProperties;
} {
    const className = part?.replaceClass
        ? part.className
        : cx(defaultClass, part?.className);
    const style = part?.style
        ? (defaultStyle ? { ...defaultStyle, ...part.style } : part.style)
        : defaultStyle;
    return {
        ...(className ? { className } : {}),
        ...(style ? { style } : {}),
    };
}

/**
 *  Number and JSON formatting as Python prints them. The packs were made by Python tools, and the TypeScript tools
 *  that replace them write the same bytes, so that a pack can be compared with one the old tools made.
 */

/** A value formatPythonJson can write. A Map keeps its keys in insertion order even when they look like numbers
 *  ("0", "1"), which a plain object would sort first. */
export type JsonLike = string | number | boolean | null | readonly JsonLike[] | ReadonlyMap<string, JsonLike>
    | { readonly [key: string]: JsonLike };

/** Formats a number as Python's `repr(float)` does: `16.0`, `1e-05`, `9.999999974752427e-07`. */
export function formatPythonFloat(x: number): string {
    if (!Number.isFinite(x))
        return Number.isNaN(x) ? 'nan' : x > 0 ? 'inf' : '-inf';
    if (x === 0)
        return Object.is(x, -0) ? '-0.0' : '0.0';
    // toExponential() gives the shortest digits that read back as x, as Python's repr does
    const [mantissa, exponent] = x.toExponential().split('e');
    const sign = x < 0 ? '-' : '', digits = mantissa.replace(/[-.]/g, ''), e = Number(exponent);
    if (e < -4 || e >= 16) {
        const fraction = digits.length > 1 ? `.${digits.slice(1)}` : '';
        return `${sign}${digits[0]}${fraction}e${e < 0 ? '-' : '+'}${String(Math.abs(e)).padStart(2, '0')}`;
    }
    if (e < 0)
        return `${sign}0.${'0'.repeat(-e - 1)}${digits}`;
    return `${sign}${digits.slice(0, e + 1).padEnd(e + 1, '0')}.${digits.slice(e + 1) || '0'}`;
}

/** Formats `value` as Python's `json.dumps` does: `", "` and `": "` between items, or one item a line when `indent`
 *  is given; non-ASCII characters escaped unless `ascii` is false (`ensure_ascii`). Whole numbers are written as
 *  integers, except the values of `floatKeys`, which Python held as floats (`0.0`). */
export function formatPythonJson(value: JsonLike,
    options: { indent?: number; ascii?: boolean; floatKeys?: readonly string[] } = {}): string {
    const { indent, ascii = true, floatKeys = [] } = options;
    return format(value, '', false);

    function format(v: JsonLike, prefix: string, isFloat: boolean): string {
        if (v === null || typeof v === 'boolean')
            return String(v);
        if (typeof v === 'string')
            return quote(v);
        if (typeof v === 'number')
            return Number.isInteger(v) && !isFloat ? String(v) : formatFloat(v);
        const isArray = Array.isArray(v);
        const entries: [string | undefined, JsonLike][] = isArray ? (v as readonly JsonLike[]).map(x => [undefined, x])
            : [...(v instanceof Map ? v : Object.entries(v))];
        const [open, close] = isArray ? ['[', ']'] : ['{', '}'];
        if (!entries.length)
            return open + close;
        const inner = indent === undefined ? '' : prefix + ' '.repeat(indent);
        const items = entries.map(([k, x]) =>
            (k === undefined ? '' : `${quote(k)}: `) + format(x, inner, k !== undefined && floatKeys.includes(k)));
        return indent === undefined ? open + items.join(', ') + close
            : `${open}\n${inner}${items.join(`,\n${inner}`)}\n${prefix}${close}`;
    }
    function quote(s: string) {
        const json = JSON.stringify(s);
        return ascii ? json.replace(/[\u007f-￿]/g, c => `\\u${c.charCodeAt(0).toString(16).padStart(4, '0')}`)
            : json;
    }
    function formatFloat(x: number) {
        return Number.isFinite(x) ? formatPythonFloat(x) : Number.isNaN(x) ? 'NaN' : x > 0 ? 'Infinity' : '-Infinity';
    }
}

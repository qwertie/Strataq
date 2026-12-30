/** Where a string is in a JSON value: the property names and indexes that lead to it. */
export type JsonPath = readonly (string | number)[];

/** Copies a JSON value with each string in it replaced by `update(text, path)`. */
export function mapStrings<T>(value: T, update: (text: string, path: JsonPath) => string, path: JsonPath = []): T {
    return mapCore(value, path) as T;

    function mapCore(item: unknown, at: JsonPath): unknown {
        if (typeof item === 'string') {
            return update(item, at);
        }
        if (Array.isArray(item)) {
            return item.map((element, i) => mapCore(element, [...at, i]));
        }
        return item && typeof item === 'object'
            ? Object.fromEntries(Object.entries(item).map(([key, element]) => [key, mapCore(element, [...at, key])]))
            : item;
    }
}

/** Formats a size in bytes like "14 KB". */
export function formatSize(bytes: number): string {
    const units = ['bytes', 'KB', 'MB'];
    const unit = bytes < 1000 ? 0 : bytes < 1_000_000 ? 1 : 2;
    const size = bytes / 1000 ** unit;
    return `${size < 10 && unit ? size.toFixed(1) : Math.round(size)} ${units[unit]}`;
}

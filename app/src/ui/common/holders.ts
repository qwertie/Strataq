import { internal, isObservable } from '@legendapp/state';

/** A value that a widget can read and change. Legend-State observables are holders, and so is anything
 *  with the same `get`/`set` pair, such as the result of `holdArg`. */
export interface Holder<T> {
    get(): T;
    set(value: T): void;
    /** Path of the field this holder edits (e.g. `vision.mmproj` or `--max-context`), used to find its
     *  validation message. Not read on observables, whose path comes from their position in the tree. */
    readonly name?: string;
}

/** Gets the field path of a holder: its `name`, or for a Legend-State observable, the keys from its root
 *  joined by dots (`config$.vision.mmproj` gives `vision.mmproj`). */
export function getFieldPath(value: Holder<unknown>): string | undefined {
    // Check this first: on an observable, `.name` would be the child observable of a `name` property
    if (!isObservable(value))
        return value.name;
    const keys: string[] = [];
    for (let node = internal.getNode(value); node.parent; node = node.parent)
        keys.unshift(node.key);
    return keys.join('.');
}

/** Gets a holder that shows `value` as text, converting with `parse` on the way back. `parse` returns
 *  `undefined` for text that is not a valid value, which is then not stored. */
export function holdAsText<T>(value: Holder<T>, format: (v: T) => string, parse: (text: string) => T | undefined)
    : Holder<string> {
    return {
        get: () => format(value.get()),
        set: text => {
            const parsed = parse(text);
            if (parsed !== undefined)
                value.set(parsed);
        },
        name: getFieldPath(value),
    };
}

/** Gets a holder that maps `undefined` to `fallback` when read. Writing `fallback` stores `undefined`, so that
 *  a setting left at its default stays absent from the file. */
export function holdWithDefault<T>(value: Holder<T | undefined>, fallback: T): Holder<T> {
    return {
        get: () => value.get() ?? fallback,
        set: v => value.set(v === fallback ? undefined : v),
        name: getFieldPath(value),
    };
}

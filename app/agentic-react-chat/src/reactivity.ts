import React, { useEffect, useMemo, useState } from 'react';

/** Pluggable reactivity layer so components work with plain React, Legend-State, or MobX
 *  without hard state-library dependencies. `observer` is typed for function components so
 *  both Legend-State and MobX plug in without casts. */
export interface ReactivityAdapter {
    observer<P extends object>(component: React.FC<P>): React.FC<P>;
    runInAction(fn: () => void): void;
    computed<T>(fn: () => T): { get(): T };
}

/** Observable value that notifies subscribers when its state changes. */
export interface Watchable {
    subscribe(onChange: () => void): () => void;
}

/** Simple subscription hub used by `ChatController` and watchable collections. */
export class WatchableBase implements Watchable {
    private readonly listeners = new Set<() => void>();

    subscribe(onChange: () => void): () => void {
        this.listeners.add(onChange);
        return () => {
            this.listeners.delete(onChange);
        };
    }

    protected notify() {
        for (const listener of this.listeners) {
            listener();
        }
    }
}

/** Default adapter: plain React, zero external dependencies. */
export const plainReactivityAdapter: ReactivityAdapter = {
    observer: component => component,
    runInAction: fn => fn(),
    computed: fn => ({ get: fn }),
};

let adapter: ReactivityAdapter = plainReactivityAdapter;

/** Installs a `ReactivityAdapter`. Call once at startup before rendering components. */
export function setReactivityAdapter(next: ReactivityAdapter) {
    adapter = next;
}

/** Gets the currently active `ReactivityAdapter`. */
export function getReactivityAdapter(): ReactivityAdapter {
    return adapter;
}

/** Wraps a function component with `adapter.observer` lazily on first render so
 *  `setReactivityAdapter` works regardless of module import order. */
export function reactive<P extends object>(component: React.FC<P>): React.FC<P> {
    let wrapped: React.FC<P> | undefined;
    let wrappedWith: ReactivityAdapter | undefined;
    const Reactive: React.FC<P> = (props: P) => {
        if (wrappedWith !== adapter) {
            wrapped = adapter.observer(component);
            wrappedWith = adapter;
        }
        return React.createElement(wrapped!, props);
    };
    Reactive.displayName = component.displayName ?? component.name;
    return Reactive;
}

/** Runs `fn` inside `adapter.runInAction`. */
export function runInAction(fn: () => void) {
    adapter.runInAction(fn);
}

/** Re-renders the calling component whenever a `Watchable` notifies. */
export function useWatched<T>(target: T): T {
    const [, setTick] = useState(0);
    const watchable = target && typeof target === 'object' && 'subscribe' in target
        && typeof (target as Partial<Watchable>).subscribe === 'function'
        ? target as Watchable
        : undefined;
    useEffect(() => {
        if (!watchable) {
            return;
        }
        return watchable.subscribe(() => setTick(t => (t + 1) % 1_000_000));
    }, [watchable]);
    return target;
}

/** Combines `useMemo` with the active adapter's `computed`. */
export function useComputed<T>(computation: () => T, deps: readonly unknown[] = []): { get(): T } {
    // eslint-disable-next-line react-hooks/exhaustive-deps
    return useMemo(() => adapter.computed(computation), deps);
}

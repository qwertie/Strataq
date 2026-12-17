import type { Holder } from 'holders';
import React, { useMemo, useState, useSyncExternalStore } from 'react';

/** Pluggable reactivity layer so components work with plain React, Legend-State, or MobX
 *  without hard state-library dependencies. State lives in `box`es (usually through
 *  `makeReactiveState`), and components wrapped with `reactive()` re-render when a box they read
 *  changes, so state holders never notify listeners themselves. `observer` is typed for
 *  function components so both Legend-State and MobX plug in without casts. */
export interface ReactivityAdapter {
    observer<P extends object>(component: React.FC<P>): React.FC<P>;
    runInAction(fn: () => void): void;
    computed<T>(fn: () => T): { get(): T };
    /** Makes an observable cell holding `value` (compared by identity, not deeply). */
    box<T>(value: T): Holder<T>;
}

/** Default adapter: plain React with a small built-in dependency tracker, so it needs no
 *  external library. */
export const plainReactivityAdapter: ReactivityAdapter = {
    observer: observeRenders,
    runInAction: fn => {
        batchDepth += 1;
        try {
            fn();
        } finally {
            batchDepth -= 1;
            if (batchDepth === 0) {
                flushInvalidations();
            }
        }
    },
    computed: fn => ({ get: fn }),
    box: value => new Cell(value),
};

let adapter: ReactivityAdapter = plainReactivityAdapter;

/** Installs a `ReactivityAdapter`. Call once at startup, before rendering components or making
 *  any reactive state (e.g. an `ArcViewModel`), since state keeps the adapter it was made with. */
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

/** Calls its `children` function while rendering as a `reactive()` component, so that what the
 *  function reads is tracked even where the caller isn't, e.g. inside another library's item
 *  renderer. */
export const Observer = reactive(function Observer(p: { children: () => React.ReactNode }) {
    return React.createElement(React.Fragment, null, p.children());
});

/** Runs `fn` inside `adapter.runInAction`, so observers see all of its changes at once. */
export function runInAction(fn: () => void) {
    adapter.runInAction(fn);
}

/** Makes an observable cell with the active adapter (`ReactivityAdapter.box`). */
export function box<T>(value: T): Holder<T> {
    return adapter.box(value);
}

/** Makes an object with the fields of `initial`, each backed by its own `box`, so that reading a
 *  field in a `reactive()` component subscribes it to that field and assigning one re-renders its
 *  readers. Only the fields present in `initial` are reactive, so give optional ones explicitly
 *  (e.g. `{ activeId: undefined as string | undefined }`). Values are compared by identity, so
 *  replace arrays and objects rather than changing them in place. */
export function makeReactiveState<T extends object>(initial: T): T {
    const state = {} as T;
    for (const key of Object.keys(initial) as (keyof T)[]) {
        const cell = adapter.box(initial[key]);
        Object.defineProperty(state, key, {
            get: () => cell.get(),
            set: (value: T[keyof T]) => cell.set(value),
            enumerable: true,
        });
    }
    return state;
}

/** Combines `useMemo` with the active adapter's `computed`. */
export function useComputed<T>(computation: () => T, deps: readonly unknown[] = []): { get(): T } {
    // eslint-disable-next-line react-hooks/exhaustive-deps
    return useMemo(() => adapter.computed(computation), deps);
}

/** The render being tracked, which records the cells it reads. */
let currentTracker: RenderTracker | undefined;
let batchDepth = 0;
const pendingInvalidations = new Set<RenderTracker>();

/** The plain adapter's observable cell. */
class Cell<T> implements Holder<T> {
    private readonly observers = new Set<RenderTracker>();

    private value: T;

    constructor(value: T) {
        this.value = value;
    }

    get(): T {
        if (currentTracker) {
            this.observers.add(currentTracker);
            currentTracker.dependencies.add(this);
        }
        return this.value;
    }

    set(value: T): void {
        if (Object.is(value, this.value)) {
            return;
        }
        this.value = value;
        for (const observer of [...this.observers]) {
            if (batchDepth > 0) {
                pendingInvalidations.add(observer);
            } else {
                observer.invalidate();
            }
        }
    }

    removeObserver(observer: RenderTracker): void {
        this.observers.delete(observer);
    }
}

/** Records the cells that one component reads while it renders, and tells React to render it
 *  again when one of them changes. */
class RenderTracker {
    readonly dependencies = new Set<Cell<unknown>>();
    private version = 0;
    private onChange: (() => void) | undefined;

    readonly subscribe = (onChange: () => void) => {
        this.onChange = onChange;
        return () => {
            // Dependencies stay, as StrictMode subscribes again without rendering again
            this.onChange = undefined;
        };
    };

    readonly getVersion = () => this.version;

    track<T>(render: () => T): T {
        this.detach();
        const previous = currentTracker;
        currentTracker = this;
        try {
            return render();
        } finally {
            currentTracker = previous;
        }
    }

    invalidate(): void {
        this.version += 1;
        if (this.onChange) {
            this.onChange();
        } else {
            // Unmounted, or not mounted yet: the new version makes React render it again on mount
            this.detach();
        }
    }

    private detach(): void {
        for (const cell of this.dependencies) {
            cell.removeObserver(this);
        }
        this.dependencies.clear();
    }
}

function flushInvalidations(): void {
    const trackers = [...pendingInvalidations];
    pendingInvalidations.clear();
    for (const tracker of trackers) {
        tracker.invalidate();
    }
}

/** The plain adapter's `observer`: renders `component` while tracking the cells it reads. */
function observeRenders<P extends object>(component: React.FC<P>): React.FC<P> {
    const Observed: React.FC<P> = (props: P) => {
        const [tracker] = useState(() => new RenderTracker());
        useSyncExternalStore(tracker.subscribe, tracker.getVersion, tracker.getVersion);
        return tracker.track(() => component(props));
    };
    Observed.displayName = component.displayName ?? component.name;
    return Observed;
}

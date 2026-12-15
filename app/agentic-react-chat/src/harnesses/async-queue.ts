/** An async iterable fed by `push`, ending at `end` or throwing the error passed to `fail`. */
export interface AsyncQueue<T> extends AsyncIterable<T> {
    push(item: T): void;
    end(): void;
    fail(error: unknown): void;
}

/** Makes an `AsyncQueue` for one consumer. */
export function makeAsyncQueue<T>(): AsyncQueue<T> {
    const items: T[] = [];
    let done = false;
    let failure: { error: unknown } | undefined;
    let wake: (() => void) | undefined;

    return {
        push(item) {
            items.push(item);
            wakeUp();
        },
        end() {
            done = true;
            wakeUp();
        },
        fail(error) {
            failure = { error };
            wakeUp();
        },
        async *[Symbol.asyncIterator]() {
            while (true) {
                if (items.length > 0) {
                    yield items.shift()!;
                } else if (failure) {
                    throw failure.error;
                } else if (done) {
                    return;
                } else {
                    await new Promise<void>(resolve => {
                        wake = resolve;
                    });
                }
            }
        },
    };

    function wakeUp(): void {
        wake?.();
        wake = undefined;
    }
}

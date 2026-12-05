/** A queue that one side pushes values into and the other reads with `for await`. Reading waits while it is
 *  empty; `close` ends the iteration after the queued values, and `fail` makes the next read throw. */
export class AsyncQueue<T> implements AsyncIterable<T> {
    private readonly items: T[] = [];
    private waiter?: () => void;
    private closed = false;
    private error?: unknown;

    push(item: T) {
        this.items.push(item);
        this.wake();
    }

    close() {
        this.closed = true;
        this.wake();
    }

    fail(error: unknown) {
        this.error ??= error;
        this.wake();
    }

    /** Waits for the next value; returns `undefined` once the queue is closed and empty. */
    async next(): Promise<T | undefined> {
        while (!this.items.length && !this.closed && this.error === undefined)
            await new Promise<void>(resolve => (this.waiter = resolve));
        if (this.items.length)
            return this.items.shift();
        if (this.error !== undefined)
            throw this.error;
        return undefined;
    }

    async *[Symbol.asyncIterator]() {
        for (let item; (item = await this.next()) !== undefined;)
            yield item;
    }

    private wake() {
        const w = this.waiter;
        this.waiter = undefined;
        w?.();
    }
}

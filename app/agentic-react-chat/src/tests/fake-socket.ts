import type { MessageSocket } from '../socket.js';

/** Two connected in-memory sockets. */
export function makeSocketPair(): [MessageSocket, MessageSocket] {
    const a = new FakeSocket();
    const b = new FakeSocket();
    a.peer = b;
    b.peer = a;
    return [a, b];
}

class FakeSocket implements MessageSocket {
    peer: FakeSocket | undefined;
    private readonly listeners: { message: ((event: { data: unknown }) => void)[]; close: (() => void)[] } = {
        message: [],
        close: [],
    };

    send(data: string): void {
        queueMicrotask(() => this.peer?.listeners.message.forEach(listener => listener({ data })));
    }

    close(): void {
        for (const end of [this, this.peer]) {
            end?.listeners.close.forEach(listener => listener());
        }
    }

    addEventListener(type: 'message', listener: (event: { data: unknown }) => void): void;
    addEventListener(type: 'close', listener: () => void): void;
    addEventListener(type: 'message' | 'close', listener: (event: { data: unknown }) => void): void {
        if (type === 'message') {
            this.listeners.message.push(listener);
        } else {
            this.listeners.close.push(() => listener({ data: undefined }));
        }
    }
}

/** The part of a WebSocket (browser `WebSocket`, or `WebSocket` from the `ws` package) that the
 *  library's remote clients and hosts use. */
export interface MessageSocket {
    send(data: string): void;
    close(): void;
    addEventListener(type: 'message', listener: (event: { data: unknown }) => void): void;
    addEventListener(type: 'close', listener: () => void): void;
}

/** Parses a socket message's JSON. */
export function parseSocketMessage<T>(data: unknown): T {
    return JSON.parse(typeof data === 'string' ? data : String(data)) as T;
}

/** Opens a browser `WebSocket` to `url`, which a `host` (e.g. "harness host") serves. */
export function openWebSocket(url: string, host: string): Promise<MessageSocket> {
    return new Promise((resolve, reject) => {
        const ws = new WebSocket(url);
        ws.addEventListener('open', () => resolve(ws));
        ws.addEventListener('error', () => reject(new Error(`Can't connect to the ${host} at ${url}.`)));
    });
}

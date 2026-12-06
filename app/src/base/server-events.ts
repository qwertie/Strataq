/** Reads a server-sent-events body (`text/event-stream`) and yields each event's data: its `data:` lines, joined
 *  by newlines. Events without data, such as keep-alive comments, are skipped. Leaving the loop early cancels the
 *  rest of the body. */
export async function* readEventData(body: ReadableStream<Uint8Array>): AsyncGenerator<string> {
    const decoder = new TextDecoder(), reader = body.getReader();
    let buffer = '';
    try {
        for (let chunk; !(chunk = await reader.read()).done;) {
            buffer += decoder.decode(chunk.value, { stream: true });
            for (let end; (end = buffer.search(/\r?\n\r?\n/)) >= 0;) {
                const event = buffer.slice(0, end);
                buffer = buffer.slice(end).replace(/^\r?\n\r?\n/, '');
                const data = event.split(/\r?\n/).filter(l => l.startsWith('data:'))
                    .map(l => l.slice(l.startsWith('data: ') ? 6 : 5));
                if (data.length)
                    yield data.join('\n');
            }
        }
    } finally {
        await reader.cancel().catch(() => {});
    }
}

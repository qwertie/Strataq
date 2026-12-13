/** One parsed Server-Sent Events frame. */
export interface SseEvent {
    event?: string;
    data: string;
}

/**
 * Reads a byte stream of Server-Sent Events, handling CRLF/LF, `event:`, and multi-line `data:`.
 */
export async function* readSseEvents(stream: ReadableStream<Uint8Array>): AsyncGenerator<SseEvent> {
    const reader = stream.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    let currentEvent: string | undefined;
    let dataLines: string[] = [];

    try {
        while (true) {
            const { done, value } = await reader.read();
            if (done) {
                break;
            }
            buffer += decoder.decode(value, { stream: true });
            const extracted = extractCompleteLines(buffer);
            buffer = extracted.remainder;
            for (const line of extracted.lines) {
                const frame = processLine(line);
                if (frame) {
                    yield frame;
                }
            }
        }

        buffer += decoder.decode();
        if (buffer.length > 0) {
            const finalLines = buffer.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
            for (const line of finalLines) {
                const frame = processLine(line);
                if (frame) {
                    yield frame;
                }
            }
        }

        const trailing = flushFrame();
        if (trailing) {
            yield trailing;
        }
    } finally {
        reader.releaseLock();
    }

    function processLine(line: string): SseEvent | undefined {
        if (line === '') {
            return flushFrame();
        }
        if (line.startsWith(':')) {
            return undefined;
        }
        const colonIdx = line.indexOf(':');
        const field = colonIdx === -1 ? line : line.slice(0, colonIdx);
        let value = colonIdx === -1 ? '' : line.slice(colonIdx + 1);
        if (value.startsWith(' ')) {
            value = value.slice(1);
        }
        if (field === 'event') {
            currentEvent = value || undefined;
        } else if (field === 'data') {
            dataLines.push(value);
        }
        return undefined;
    }

    function flushFrame(): SseEvent | undefined {
        if (dataLines.length === 0) {
            currentEvent = undefined;
            return undefined;
        }
        const frame: SseEvent = currentEvent !== undefined
            ? { event: currentEvent, data: dataLines.join('\n') }
            : { data: dataLines.join('\n') };
        currentEvent = undefined;
        dataLines = [];
        return frame;
    }
}

function extractCompleteLines(buffer: string): { lines: string[]; remainder: string } {
    const lines: string[] = [];
    let start = 0;
    let i = 0;

    while (i < buffer.length) {
        const ch = buffer.charCodeAt(i);
        if (ch === 10) {
            lines.push(buffer.slice(start, i));
            i += 1;
            start = i;
        } else if (ch === 13) {
            if (i + 1 === buffer.length) {
                // Wait for the next chunk to know whether this CR is part of CRLF.
                break;
            }
            lines.push(buffer.slice(start, i));
            i += buffer.charCodeAt(i + 1) === 10 ? 2 : 1;
            start = i;
        } else {
            i += 1;
        }
    }

    return { lines, remainder: buffer.slice(start) };
}

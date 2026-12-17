/**
 *  A small MCP server for tests/mcp.test.ts, written without an MCP SDK.
 *
 *      npm run ts -- tests/fixtures/mcp-fake-server.ts [--crash-at-start]     stdio: JSON-RPC lines on stdin and stdout
 *
 *  startHttpServer runs it in the test's own process as a Streamable HTTP server instead. Its tools: echo (returns
 *  its text), fail (a tool error), sleep (answers after `seconds`), big (`n` characters), die (the program exits
 *  during the call; stdio only), add (two numbers) and picture (text and a PNG). tools/list gives two tools a page.
 *  With FAKE_MCP_LOG set, the server appends what it saw (its arguments, calls, cancellations) to that file, one JSON
 *  line each.
 */
import { appendFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { type AddressInfo } from 'node:net';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';

/** A 1×1 PNG, base64. */
export const PNG_BASE64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jB0kAAAAASUVORK5C'
    + 'YII=';

/** Names of the fake server's tools, in the order it lists them. */
export const FAKE_TOOLS = ['echo', 'fail', 'sleep', 'big', 'die', 'add', 'picture'];

/** Starts the fake server as a Streamable HTTP server in this process: JSON answers, except that tools/call answers
 *  as an event stream with a progress notification first. Requests after initialize need its session id;
 *  `endSessions` forgets every session, as a server that restarted would. */
export async function startHttpServer() {
    const sessions = new Set<string>();
    const server = createServer(async (req, res) => {
        const session = String(req.headers['mcp-session-id']);
        if (req.method === 'DELETE') {
            sessions.delete(session);
            res.end();
            return;
        }
        const chunks: Buffer[] = [];
        for await (const chunk of req)
            chunks.push(chunk);
        const message: Message = JSON.parse(Buffer.concat(chunks).toString());
        if (message.method !== 'initialize' && !sessions.has(session)) {
            res.writeHead(404).end('no such session');
            return;
        }
        const answer = await handle(message);
        if (!answer) {
            res.writeHead(202).end();
        } else if (message.method === 'tools/call') {
            res.writeHead(200, { 'Content-Type': 'text/event-stream' });
            const progress = { jsonrpc: '2.0', method: 'notifications/progress', params: { progress: 1 } };
            res.write(`event: message\r\ndata: ${JSON.stringify(progress)}\r\n\r\n`);
            res.end(`event: message\ndata: ${JSON.stringify(answer)}\n\n`);
        } else {
            const id = `s-${sessions.size + 1}`;
            if (message.method === 'initialize')
                sessions.add(id);
            res.writeHead(200, { 'Content-Type': 'application/json',
                ...message.method === 'initialize' && { 'Mcp-Session-Id': id } }).end(JSON.stringify(answer));
        }
    });
    await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
    return {
        url: `http://127.0.0.1:${(server.address() as AddressInfo).port}/mcp`,
        endSessions: () => sessions.clear(),
        close: () => new Promise<void>(resolve => {
            server.closeAllConnections();
            server.close(() => resolve());
        }),
    };
}

/** A JSON-RPC message, as far as the fake server reads it. */
interface Message {
    id?: number;
    method?: string;
    params?: { protocolVersion?: string; cursor?: string; name?: string; arguments?: Record<string, unknown>;
        requestId?: number };
}

const TOOLS = FAKE_TOOLS.map(name => ({ name, description: `The ${name} tool.`, inputSchema: {
    type: 'object', properties: name === 'add' ? { a: { type: 'integer' }, b: { type: 'integer' } }
        : { text: { type: 'string' }, seconds: { type: 'number' }, n: { type: 'integer' } } } }));

/** Ids of the requests the client cancelled; their answers are not sent. */
const cancelled = new Set<number>();

/** Gets the answer to a request; undefined for a notification. */
async function handle(message: Message): Promise<object | undefined> {
    const { id, method, params = {} } = message;
    if (id === undefined) {
        if (method === 'notifications/cancelled' && params.requestId !== undefined) {
            cancelled.add(params.requestId);
            log({ cancelled: params.requestId });
        }
        return undefined;
    }
    const answer = (result: object) => ({ jsonrpc: '2.0', id, result });
    const text = (t: string, isError = false) => answer({ content: [{ type: 'text', text: t }], isError });
    if (method === 'initialize' && process.argv.includes('--slow-start'))
        await new Promise(resolve => setTimeout(resolve, 500));
    if (method === 'initialize')
        return answer({ protocolVersion: params.protocolVersion ?? '2025-06-18', capabilities: { tools: {} },
            serverInfo: { name: 'fake', version: '0.1' } });
    if (method === 'tools/list') {
        const start = Number(params.cursor ?? 0);
        return answer({ tools: TOOLS.slice(start, start + 2),
            ...start + 2 < TOOLS.length && { nextCursor: String(start + 2) } });
    }
    if (method !== 'tools/call')
        return { jsonrpc: '2.0', id, error: { code: -32601, message: `no method ${method}` } };
    const args = params.arguments ?? {};
    log({ call: params.name, arguments: args });
    switch (params.name) {
    case 'echo':
        return text(String(args.text ?? ''));
    case 'fail':
        return text('it failed on purpose', true);
    case 'sleep':
        await new Promise(resolve => setTimeout(resolve, Number(args.seconds ?? 1) * 1000));
        return text('slept');
    case 'big':
        return text('y'.repeat(Number(args.n ?? 100_000)));
    case 'die':
        process.stderr.write('dying on purpose\n', () => process.exit(3));
        return new Promise(() => {});
    case 'add':
        return text(String(Number(args.a) + Number(args.b)));
    case 'picture':
        return answer({ content: [{ type: 'text', text: 'a dot' },
            { type: 'image', mimeType: 'image/png', data: PNG_BASE64 }] });
    }
    return { jsonrpc: '2.0', id, error: { code: -32602, message: `unknown tool ${params.name}` } };
}

function log(event: object) {
    if (process.env.FAKE_MCP_LOG)
        appendFileSync(process.env.FAKE_MCP_LOG, JSON.stringify(event) + '\n');
}

/** Serves on stdin and stdout; calls are answered as they finish, so that a slow one does not hold up others. */
function serveStdio() {
    log({ argv: process.argv.slice(2) });
    if (process.argv.includes('--crash-at-start')) {
        process.stderr.write('cannot start: missing configuration\n', () => process.exit(2));
        return;
    }
    createInterface({ input: process.stdin }).on('line', async line => {
        if (!line.trim() || process.argv.includes('--hang-at-start'))
            return;
        const message: Message = JSON.parse(line);
        const answer = await handle(message);
        if (answer && !(message.id !== undefined && cancelled.has(message.id)))
            process.stdout.write(JSON.stringify(answer) + '\n');
    });
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url)
    serveStdio();

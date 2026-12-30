// @vitest-environment node
import { describe, expect, it } from 'vitest';

import { ArcViewModel } from '../core/ArcViewModel.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { fitMessages, getCompactionThreshold, isContextOverflow, SUMMARY_PROMPT } from '../harnesses/compaction.js';
import { estimateMessageTokens } from '../harnesses/tool-result-limit.js';
import { makeMemoryStore } from '../store/memory-store.js';
import { makeMemorySettingsStorage } from '../store/settings-store.js';
import { getTurnsSinceSummary, getTurnText } from '../turns.js';
import type {
    ChatTurn, InferenceEvent, InferenceProvider, InferenceRequest, ProviderMessage, ThreadStore, ToolPlugin,
} from '../types.js';
import { makeTextTurn } from './turn-helpers.js';

const MAX_CONTEXT = 8000;
/** About 1,000 tokens. */
const LONG = 'word '.repeat(600);

describe('compaction by the API harness', () => {
    it('summarizes the conversation before a prompt once the window fills, and goes on from that', async () => {
        const { calls, provider } = makeServer();
        const store = makeMemoryStore();
        const thread = await startChat(provider, store);
        for (let i = 1; !calls.some(isSummaryRequest); i++) {
            await thread.send(`${LONG}Prompt ${i}`);
        }
        await thread.send('Short');
        const index = calls.findIndex(isSummaryRequest);
        const [asked, next] = calls.slice(index);
        const prompt = next.messages.at(-1)!.content;

        // The request continues the previous one, so that the server can reuse its cache
        const previous = calls[index - 1].messages;
        expect(asked.messages.slice(0, previous.length)).toEqual(previous);
        expect(asked.messages.map(message => message.content)).not.toContain(prompt);
        expect(next.messages.map(message => message.role)).toEqual(['system', 'user', 'user']);
        expect(next.messages[1].content).toMatch(/Summary 1$/);
        const turn = thread.turns.find(item => item.parts[0].kind === 'compaction')!;
        expect(turn.parts).toMatchObject([{ kind: 'compaction', summary: 'Summary 1' }, { kind: 'text' }]);
        expect(turn.parts[0]).not.toHaveProperty('running');
        expect(thread.contextUsage.usedTokens).toBeLessThan(MAX_CONTEXT / 4);

        // Later requests extend that one, in this session and in another
        expect(calls.at(-1)!.messages).toHaveLength(5);
        expect(calls.at(-1)!.messages.slice(0, 3)).toEqual(next.messages);
        const reopened = await startChat(provider, store);
        await reopened.send('Again');
        expect(calls.at(-1)!.messages.slice(0, 3)).toEqual(next.messages);
    });

    it('summarizes in the middle of a turn, so that a tool loop can go on for long', async () => {
        let rounds = 0;
        const { calls, provider } = makeServer(() => (++rounds < 30 ? { tool: 'dump' } : 'Finished'));
        const thread = await startChat(provider, makeMemoryStore(), [makeDumpPlugin()]);
        await thread.send('Do it all');

        expect(rounds).toBe(30);
        expect(calls.filter(isSummaryRequest).length).toBeGreaterThan(2);
        for (const call of calls) {
            expect(estimateMessageTokens(call.messages)).toBeLessThan(MAX_CONTEXT);
        }
        const { parts } = thread.turns[1];
        expect(getTurnText({ parts })).toBe('Finished');
        // The prompt stays, before the summary of what was done about it
        const afterSummary = calls[calls.findIndex(isSummaryRequest) + 1].messages;
        expect(afterSummary.map(message => message.content))
            .toEqual([expect.anything(), 'Do it all', expect.stringMatching(/Summary 1$/)]);
        await thread.send('Next');
        const resumed = calls.at(-1)!.messages;
        expect(resumed[1].content).toBe('Do it all');
        expect(resumed[2].content).toMatch(/Summary \d+$/);
    });

    it('compacts after the server says that the request is too long, shortening it if necessary', async () => {
        // The server's window is smaller than it says
        const { calls, provider } = makeServer(() => 'Reply', { realContext: 3000 });
        const thread = await startChat(provider);
        for (let i = 1; i <= 4; i++) {
            await thread.send(`${LONG}Prompt ${i}`);
        }
        expect(thread.turns.map(turn => turn.error)).toEqual(thread.turns.map(() => undefined));
        expect(calls.some(isSummaryRequest)).toBe(true);
    });

    it('compacts when told to, even as a follow-up, and says so if there is nothing to compact', async () => {
        const { calls, provider } = makeServer();
        const thread = await startChat(provider);
        await thread.send('Hello');
        await thread.send(' /compact ');
        expect(calls).toHaveLength(2);
        expect(thread.turns.map(turn => turn.role)).toEqual(['user', 'assistant', 'assistant']);
        expect(thread.turns[2].parts).toMatchObject([{ kind: 'compaction', summary: 'Summary 1' }]);
        await thread.send('/compact');
        expect(calls).toHaveLength(2);
        expect(thread.turns[3].notice).toBe('There is nothing to compact yet.');

        const sending = thread.send('One');
        await Promise.all([thread.send('/compact'), thread.send('Two')]);
        await sending;
        expect(calls.slice(2).map(call => (isSummaryRequest(call) ? 'summary' : call.messages.at(-1)!.content)))
            .toEqual(['One', 'summary', 'Two']);
        expect(thread.followups).toEqual([]);
    });

    it('reports a failed summary, leaving the conversation as it was', async () => {
        const { calls, provider } = makeServer(() => 'Reply', { summary: '' });
        const thread = await startChat(provider);
        await thread.send('Hello');
        await thread.send('/compact');
        expect(thread.turns[2]).toMatchObject({ parts: [], error: expect.stringContaining('gave no summary') });
        await thread.send('Go on');
        expect(calls.at(-1)!.messages.map(message => message.content).slice(1)).toEqual(['Hello', 'Reply', 'Go on']);
    });

    it('stops while it summarizes', async () => {
        const { provider } = makeServer(() => 'Reply', { waitForAbort: true });
        const thread = await startChat(provider);
        await thread.send('Hello');
        const compacting = thread.send('/compact');
        while (thread.turns[2]?.parts[0]?.kind !== 'compaction') {
            await new Promise(resolve => setTimeout(resolve, 1));
        }
        expect(thread.turns[2].parts[0]).toMatchObject({ running: true });
        thread.stop();
        await compacting;
        expect(thread.turns[2]).toMatchObject({ parts: [] });
        expect(thread.turns[2].error).toBeUndefined();
    });
});

describe('compaction helpers', () => {
    it('leaves room for a response and one more tool result', () => {
        expect(getCompactionThreshold(200_000, undefined)).toBe(200_000 - 4096 - 25_000);
        expect(getCompactionThreshold(32_000, 32_000)).toBe(12_000);
    });

    it('cuts long messages, then drops the oldest, to fit', () => {
        const call = { id: 'c', name: 'run', arguments: { code: LONG } };
        const messages: ProviderMessage[] = [
            { role: 'system', content: 'System' },
            { role: 'user', content: LONG },
            { role: 'assistant', content: '', toolCalls: [call] },
            { role: 'tool', toolCallId: 'c', content: LONG.repeat(20) },
            { role: 'user', content: 'Short' },
        ];
        expect(fitMessages(messages, 1e6)).toEqual(messages);
        for (const limit of [5000, 1000, 300, 40]) {
            const fitted = fitMessages(messages, limit);
            expect(estimateMessageTokens(fitted)).toBeLessThanOrEqual(limit);
            expect(fitted[0]).toEqual(messages[0]);
            expect(fitted.at(-1)).toEqual(messages[4]);
        }
        expect(fitMessages(messages, 40).map(message => message.role)).toEqual(['system', 'user']);
    });

    it('Bug_2026_12_summaryRoleOrder drops an assistant prefix with its tool results', () => {
        const messages: ProviderMessage[] = [
            { role: 'user', content: LONG },
            { role: 'assistant', content: '', toolCalls: [{ id: 'c', name: 'run', arguments: {} }] },
            { role: 'tool', toolCallId: 'c', content: LONG },
        ];
        const fitted = fitMessages(messages, 70);
        expect(fitted[0]?.role).not.toBe('assistant');
        expect(fitted[0]?.role).not.toBe('tool');
        expect(estimateMessageTokens(fitted)).toBeLessThanOrEqual(70);
    });

    it('Bug_2026_12_summaryReasoning fits a final assistant message with long reasoning', () => {
        const messages: ProviderMessage[] = [
            { role: 'system', content: 'System' },
            { role: 'user', content: 'Hello' },
            { role: 'assistant', content: 'Reply', reasoning: LONG.repeat(20) },
        ];
        expect(estimateMessageTokens(fitMessages(messages, 100))).toBeLessThanOrEqual(100);
    });

    it('recognizes how APIs say that a request is too long', () => {
        for (const text of [
            'prompt is too long: 210000 tokens > 200000 maximum',
            'input length and `max_tokens` exceed context limit: 190000 + 20000 > 200000',
            "This model's maximum context length is 8192 tokens.",
            '{"error":{"code":"context_length_exceeded"}}',
            'the request exceeds the available context size, try increasing it',
        ]) {
            expect(isContextOverflow(new Error(text)), text).toBe(true);
        }
        expect(isContextOverflow(new Error('Rate limit reached'))).toBe(false);
    });

    it('puts the prompts of a compacted turn before or after its summary, as the agent saw them', () => {
        const [old, prompt] = [makeTextTurn('user', 'Old'), makeTextTurn('user', 'Prompt')];
        const summary = { kind: 'compaction' as const, summary: 'S' };
        const text = { kind: 'text' as const, text: 'Text' };
        const makeTurns = (parts: ChatTurn['parts']) => [old, { ...makeTextTurn('assistant', 'Reply') }, prompt,
            { ...makeTextTurn('assistant', 'x'), parts }];
        const atStart = getTurnsSinceSummary(makeTurns([summary, text]));
        expect(atStart.prompts).toEqual([]);
        expect(atStart.turns.map(getTurnText)).toEqual(['Prompt', 'Text']);
        const halfway = getTurnsSinceSummary(makeTurns([text, summary, text]));
        expect(halfway.prompts).toEqual([prompt]);
        expect(halfway.turns.map(getTurnText)).toEqual(['Text']);
    });
});

/** A server that counts tokens as ARC estimates them. It writes numbered summaries when asked to
 *  summarize, and otherwise gives what `respond` returns: text, or a call of a tool. */
function makeServer(
    respond: () => string | { tool: string } = () => 'Reply',
    options: { realContext?: number; summary?: string; waitForAbort?: boolean } = {},
) {
    const calls: InferenceRequest[] = [];
    let summaries = 0;
    const provider: InferenceProvider = {
        id: 'server',
        getCapabilities: () => ({ maxContext: MAX_CONTEXT }),
        async *streamChat(request): AsyncGenerator<InferenceEvent> {
            calls.push({ ...request, messages: structuredClone(request.messages) });
            const promptTokens = estimateMessageTokens(request.messages);
            if (promptTokens > (options.realContext ?? MAX_CONTEXT)) {
                throw new Error(`prompt is too long: ${promptTokens} tokens`);
            }
            const isSummary = isSummaryRequest(request);
            if (isSummary && options.waitForAbort) {
                await new Promise(resolve => request.signal?.addEventListener('abort', resolve));
                yield { kind: 'done', metrics: {}, finish: 'cancel' };
                return;
            }
            const answer = isSummary ? options.summary ?? `Summary ${++summaries}` : respond();
            if (typeof answer === 'string') {
                yield { kind: 'content', text: answer };
            } else {
                yield { kind: 'tool_call', id: `call${calls.length}`, name: answer.tool, arguments: {} };
            }
            yield { kind: 'done', metrics: { promptTokens, outputTokens: 5 }, finish: 'stop' };
        },
    };
    return { calls, provider };
}

function isSummaryRequest(request: InferenceRequest): boolean {
    return request.messages.at(-1)?.content === SUMMARY_PROMPT;
}

function makeDumpPlugin(): ToolPlugin {
    const execute = async () => ({ ok: true, text: LONG });
    return { id: 'dump', tools: [{ name: 'dump', description: 'dump', parameters: { type: 'object' }, execute }] };
}

async function startChat(
    provider: InferenceProvider,
    store: ThreadStore = makeMemoryStore(),
    plugins: ToolPlugin[] = [],
): Promise<ThreadViewModel> {
    const vm = new ArcViewModel({
        provider, store, plugins, autoTitle: false, settingsStorage: makeMemorySettingsStorage(),
        systemPrompt: { native: 'System' },
    });
    await vm.init();
    return vm.active!;
}

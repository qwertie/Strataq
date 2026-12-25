import { type DoneStats } from '../base/engine-types.ts';
import { formatInt, formatSeconds } from '../base/format.ts';
import { getText, type ChatMessage, type Conversation } from '../chat/messages.ts';
import { type ToolCall } from '../chat/output-parser.ts';
import { type McpHub } from '../mcp/hub.ts';
import { type ChatEvent, type ChatOptions, type LoadedModel } from './model.ts';

/** Generates the model's answer to a conversation as LoadedModel.chat does, but runs the calls it makes to the
 *  tools of the MCP servers called `servers` and lets it go on with their results, for up to the hub's `max_rounds`
 *  rounds; after the last one it answers once more with no tools offered. Yields a `tool` event for each call and
 *  each result. A call of one of the conversation's own tools ends the answer as usual (the client runs it), and MCP
 *  calls of the same round are then passed on as calls too, not run. The final `done` event counts the tokens and
 *  times of every round. Used by the Chat page's `POST /api/chat`. */
export async function* chatWithTools(model: Pick<LoadedModel, 'chat'>, conversation: Conversation,
    options: ChatOptions, hub: McpHub, servers: readonly string[]): AsyncGenerator<ChatEvent> {
    const own = conversation.tools ?? [];
    // The conversation's own tools win a name clash
    const mcp = (await hub.getTools(servers)).filter(t => !own.some(o => o.name === t.name));
    const maxRounds = hub.settings.max_rounds;
    const messages = [...conversation.messages];
    let tools = [...own, ...mcp], total: DoneStats | undefined;
    for (let round = 1; ; round++) {
        let content = '', reasoning = '', ownCall = false, done: Extract<ChatEvent, { kind: 'done' }> | undefined;
        const calls: ToolCall[] = [];
        for await (const e of model.chat({ ...conversation, messages, tools: tools.length ? tools : undefined },
            options)) {
            if (e.kind === 'done') {
                done = e;
                continue;
            }
            if (e.kind === 'tool_call' && mcp.some(t => t.name === e.call.name)) {
                calls.push(e.call);
                continue;
            }
            if (e.kind === 'tool_call')
                ownCall = true;
            else if (e.kind === 'content')
                content += e.text;
            else if (e.kind === 'reasoning')
                reasoning += e.text;
            yield e;
        }
        if (!done)
            return;
        total = total ? addRound(total, done.stats) : done.stats;
        if (!calls.length || ownCall || done.finish !== 'tool_calls') {
            for (const call of calls)
                yield { kind: 'tool_call', call };
            yield { ...done, stats: total };
            return;
        }

        for (const { id, name, arguments: args } of calls)
            yield { kind: 'tool', activity: { event: 'call', id, name, arguments: args } };
        const results: ChatMessage[] = [];
        for (const call of calls) {
            let outcome;
            try {
                outcome = await hub.call(call.name, call.arguments, options.signal);
            } catch (e) {
                if (!options.signal?.aborted)
                    throw e;
                yield { ...done, stats: total, finish: 'cancel' };
                return;
            }
            console.log(`[strataq] Tool ${call.name}: ${outcome.ok ? 'ok' : 'error'}, ${formatInt(outcome.chars)} `
                + `characters in ${formatSeconds(outcome.ms / 1000)}`
                + (outcome.truncated ? ' (cut for the model)' : ''));
            yield { kind: 'tool', activity: { event: 'result', id: call.id, ...outcome } };
            // Pictures first, as the Chat page sends them back in later turns, so that the engine's cache holds
            results.push({ role: 'tool', tool_name: call.name, content: outcome.pictures
                ? [...outcome.pictures.map(source => ({ type: 'image' as const, source })),
                    { type: 'text', text: outcome.text }]
                : outcome.text });
        }
        messages.push({ role: 'assistant', content, ...reasoning && { reasoning_content: reasoning },
            tool_calls: calls.map(c => ({ function: { name: c.name, arguments: c.arguments } })) }, ...results);
        if (round === maxRounds) {
            tools = [];
            addLimitNote(messages, maxRounds);
            yield { kind: 'tool', activity: { event: 'limit', maxRounds } };
        }
    }
}

/** Adds a round's statistics to those of the rounds before it. The prompt and the rest are the last round's. */
function addRound(total: DoneStats, round: DoneStats): DoneStats {
    return { ...round, produced: total.produced + round.produced, promptMs: total.promptMs + round.promptMs,
        decodeMs: total.decodeMs + round.decodeMs };
}

/** Tells the model, in the system message, that it must now answer without tools. The templates accept a system
 *  message only at the start, so the note joins the first one. */
function addLimitNote(messages: ChatMessage[], maxRounds: number) {
    const note = `The tool-use limit of ${maxRounds} rounds has been reached. No tools are available for this final `
        + 'reply. Answer the user\'s original request in their language using the results already obtained. Explain '
        + 'any gaps in the available evidence. Do not request or emit further tool calls.';
    if (messages[0]?.role === 'system')
        messages[0] = { ...messages[0], content: `${getText(messages[0].content)}\n\n${note}` };
    else
        messages.unshift({ role: 'system', content: note });
}

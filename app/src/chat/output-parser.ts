import { randomUUID } from 'node:crypto';

import { type JsonSchema, type ToolDefinition } from './messages.ts';

/** A tool call the model made, with arguments converted to their schema's types. */
export interface ToolCall {
    id: string;
    name: string;
    arguments: Record<string, unknown>;
}

/** A piece of a model's answer: reasoning text, answer text, or a complete tool call. */
export type OutputEvent =
    | { kind: 'reasoning' | 'content'; text: string }
    | { kind: 'tool_call'; call: ToolCall };

/** How a model writes tool calls: Qwen's XML-like form, the Hermes/Qwen3 JSON form, DeepSeek's DSML, Mistral's
 *  `[TOOL_CALLS]name[ARGS]{...}`, or Glimmer's ATEM, whose output is a series of messages that each start with whom
 *  they are to. */
export type ToolSyntax = 'xml' | 'json' | 'dsml' | 'mistral' | 'atem';

/**
 *  Splits a model's streamed output into reasoning, answer text and tool calls. Feed it text deltas as they are
 *  decoded; it holds back only text that may be the start of a tag, and whitespace at the edges of a section
 *  (so that "</think>\n\n" and the blank line before a call do not reach the client).
 *
 *  A call whose tool the request did not declare is passed through as answer text, as is a call cut off by
 *  the end of the output.
 */
export class OutputParser {
    private buffer = '';
    /** `header`: before a message's text, in a syntax with message headers. */
    private mode: 'header' | 'reasoning' | 'content' | 'call';
    /** Whitespace held back at the end of the current section until more text follows it. */
    private pendingSpace = '';
    /** Whitespace held before the current call block, restored if the block turns out to be text. */
    private spaceBeforeCall = '';
    /** True until the current section has emitted non-whitespace text. */
    private atSectionStart = true;
    /** Whether answer text was emitted. */
    private hasContent = false;
    private readonly marks: SyntaxMarks;
    private readonly tools: Map<string, ToolDefinition>;

    /** @param thinking whether the prompt left the model inside a thinking section. */
    constructor(thinking: boolean, tools: readonly ToolDefinition[] = [],
        private readonly syntax: ToolSyntax = 'xml') {
        this.marks = MARKS[syntax];
        this.mode = this.marks.headerEnd ? 'header' : thinking ? 'reasoning' : 'content';
        this.tools = new Map(tools.map(t => [t.name, t]));
    }

    /** Gets the events that `delta` completes. */
    feed(delta: string): OutputEvent[] {
        this.buffer += delta;
        const events: OutputEvent[] = [];
        for (let progressed = true; progressed;)
            progressed = this.step(events, false);
        return events;
    }

    /** Gets the events of the text still held, at the end of the output. */
    finish(): OutputEvent[] {
        const events: OutputEvent[] = [];
        while (this.step(events, true)) { /* consume */ }
        if (this.mode === 'call')
            this.emitCallAsText(events, this.buffer); // a call cut off by the end of the output
        else if (this.mode !== 'header')
            this.emitText(events, this.mode, this.buffer);
        this.buffer = '';
        return events;
    }

    /** Consumes what it can of the buffer; returns true if a section changed, so another step may progress. */
    private step(events: OutputEvent[], final: boolean): boolean {
        const { thinkStart, thinkEnd, callStart, callEnd, headerEnd } = this.marks;
        if (this.mode === 'call') {
            const block = this.findCallBlock(final);
            if (!block)
                return false;
            this.buffer = this.buffer.slice(block.length);
            const calls = this.parseCalls(block);
            if (calls) {
                events.push(...calls.map(call => ({ kind: 'tool_call' as const, call })));
                this.startSection('content');
            } else {
                this.emitCallAsText(events, block);
            }
            return true;
        }
        if (this.mode === 'header') {
            const end = this.buffer.indexOf(headerEnd!);
            if (end < 0)
                return false;
            const recipient = /\bto=(\S+)/.exec(this.buffer.slice(0, end))?.[1];
            this.buffer = this.buffer.slice(end + headerEnd!.length);
            const kind = recipient === 'self' ? 'reasoning' : 'content';
            this.startSection(kind);
            if (kind === 'content' && this.hasContent)   // (after an earlier message to the reader, such as an update)
                this.pendingSpace = '\n\n';
            return true;
        }
        // (a call without an end mark, which thinking may only mention, would swallow the rest of the output; and after
        // a header that says it is thinking, there are no calls)
        const marks = this.mode === 'content' ? [headerEnd ? thinkEnd : thinkStart, callStart]
            : callEnd && !headerEnd ? [thinkEnd, callStart] : [thinkEnd];
        const found = findFirst(this.buffer, marks);
        if (found) {
            this.emitText(events, this.mode, this.buffer.slice(0, found.index));
            this.buffer = this.buffer.slice(found.index + (found.mark === callStart ? 0 : found.mark.length));
            if (found.mark === callStart) {
                this.mode = 'call';
                this.spaceBeforeCall = this.pendingSpace;
                this.pendingSpace = '';
            } else if (headerEnd) {
                this.mode = 'header';
            } else {
                this.startSection(found.mark === thinkEnd ? 'content' : 'reasoning');
            }
            return true;
        }
        // Emit all but a tail that could be the start of a mark
        const keep = final ? 0 : getPartialMarkLength(this.buffer, marks);
        this.emitText(events, this.mode, this.buffer.slice(0, this.buffer.length - keep));
        this.buffer = this.buffer.slice(this.buffer.length - keep);
        return false;
    }

    /** Gets the call block at the start of the buffer once it is complete. A block of a syntax without an end mark
     *  ends where the next one starts, or with the output (`final`). One that its message ends before its end mark ends
     *  there, incomplete. */
    private findCallBlock(final: boolean): string | undefined {
        const { callStart, callEnd, thinkEnd, headerEnd } = this.marks;
        if (callEnd) {
            const end = findFirst(this.buffer, headerEnd ? [callEnd, thinkEnd] : [callEnd]);
            return end && this.buffer.slice(0, end.index + (end.mark === callEnd ? callEnd.length : 0));
        }
        const next = this.buffer.indexOf(callStart, callStart.length);
        return next >= 0 ? this.buffer.slice(0, next) : final ? this.buffer : undefined;
    }

    private startSection(mode: 'reasoning' | 'content') {
        this.mode = mode;
        this.pendingSpace = '';
        this.atSectionStart = true;
    }

    private emitCallAsText(events: OutputEvent[], block: string) {
        this.mode = 'content';
        this.pendingSpace = this.spaceBeforeCall;
        this.emitText(events, 'content', block);
    }

    /** Emits section text without its leading whitespace, holding back trailing whitespace. */
    private emitText(events: OutputEvent[], kind: 'reasoning' | 'content', text: string) {
        if (this.atSectionStart)
            text = text.trimStart();
        if (!text)
            return;
        const body = text.trimEnd();
        if (body) {
            const out = this.pendingSpace + body;
            const last = events.at(-1);
            if (last?.kind === kind)
                last.text += out;
            else
                events.push({ kind, text: out });
            this.pendingSpace = '';
            this.atSectionStart = false;
            this.hasContent ||= kind === 'content';
        }
        this.pendingSpace += text.slice(body.length);
    }

    /** Gets the calls in a complete call block, or undefined if it is not a valid call of declared tools. */
    private parseCalls(block: string): ToolCall[] | undefined {
        try {
            const raw = PARSERS[this.syntax](block);
            const tools = raw.map(c => this.findTool(c.name));
            if (!raw.length || !tools.every(t => t))
                return undefined;
            return raw.map((c, i) => ({
                id: `call_${randomUUID().replaceAll('-', '').slice(0, 24)}`,
                name: tools[i]!.name,
                arguments: convertArguments(c.arguments, tools[i]!.parameters),
            }));
        } catch {
            return undefined;
        }
    }

    /** Gets the declared tool that a call names: the tool of that name, or else the only tool whose name ends in `__`
     *  and that name, since models sometimes leave out the server part of an MCP tool's name (`files__read_file`). */
    private findTool(name: string): ToolDefinition | undefined {
        const endings = [...this.tools.values()].filter(t => t.name.endsWith(`__${name}`));
        return this.tools.get(name) ?? (endings.length === 1 ? endings[0] : undefined);
    }
}

/** Chooses the tool-call syntax that a chat template documents. */
export function getToolSyntax(templateSource: string): ToolSyntax {
    if (templateSource.includes('DSML'))
        return 'dsml';
    if (templateSource.includes('<atem:function_calls>'))
        return 'atem';
    if (templateSource.includes('[TOOL_CALLS]'))
        return 'mistral';
    return templateSource.includes('<function=') ? 'xml' : 'json';
}

/** The marks around the thinking and the tool calls in a model's output. */
interface SyntaxMarks {
    thinkStart: string;
    thinkEnd: string;
    callStart: string;
    /** Absent if a call ends where the next one starts, or with the output. */
    callEnd?: string;
    /** Ends the header that starts each message (` to=self<|message|>`), if messages have one; `thinkEnd` then ends
     *  every message, and the header says whether it is thinking. */
    headerEnd?: string;
}

const THINK_TAGS = { thinkStart: '<think>', thinkEnd: '</think>' };
const TOOL_CALL_TAGS = { ...THINK_TAGS, callStart: '<tool_call>', callEnd: '</tool_call>' };
const MARKS: Readonly<Record<ToolSyntax, SyntaxMarks>> = {
    xml: TOOL_CALL_TAGS,
    json: TOOL_CALL_TAGS,
    dsml: { ...THINK_TAGS, callStart: '<｜DSML｜ calls>', callEnd: '</｜DSML｜ calls>' },
    mistral: { thinkStart: '[THINK]', thinkEnd: '[/THINK]', callStart: '[TOOL_CALLS]' },
    atem: { thinkStart: '', thinkEnd: '<|eom|>', callStart: '<atem:function_calls>', callEnd: '</atem:function_calls>',
        headerEnd: '<|message|>' },
};

/** Gets the calls in a complete call block, by syntax. */
const PARSERS: Readonly<Record<ToolSyntax, (block: string) => RawCall[]>> = {
    xml: parseXml, json: parseJson, dsml: parseDsml, mistral: parseMistral,
    atem: parseAtem,
};

/** A call before its arguments are converted: values are text, except where the syntax carries JSON. */
interface RawCall {
    name: string;
    arguments: Record<string, unknown>;
}

/** Reads `<tool_call><function=NAME><parameter=P>\nVALUE\n</parameter></function></tool_call>`; a block may hold
 *  several functions. */
function parseXml(block: string): RawCall[] {
    return [...block.matchAll(/<function=\s*([^>\s]+)\s*>([\s\S]*?)<\/function>/g)].map(([, name, body]) => ({
        name,
        arguments: Object.fromEntries([...body.matchAll(/<parameter=\s*([^>\s]+)\s*>([\s\S]*?)<\/parameter>/g)]
            .map(([, key, value]) => [key, value.replace(/^\n/, '').replace(/\n$/, '')])),
    }));
}

/** Reads `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`, also in a ``` fence or with `parameters`. */
function parseJson(block: string): RawCall[] {
    const inner = block.slice('<tool_call>'.length, -'</tool_call>'.length).trim()
        .replace(/^```(?:json)?\s*/, '').replace(/\s*```$/, '');
    const value = JSON.parse(inner) as { name?: unknown; arguments?: unknown; parameters?: unknown };
    let args = value.arguments ?? value.parameters ?? {};
    if (typeof args === 'string')
        args = JSON.parse(args);
    return makeRawCall(value.name, args);
}

/** Reads Mistral's `[TOOL_CALLS]NAME[ARGS]{...}`. */
function parseMistral(block: string): RawCall[] {
    const [, name, args] = /^\[TOOL_CALLS\]([^[]+)\[ARGS\]([\s\S]*)$/.exec(block) ?? [];
    return makeRawCall(name?.trim(), JSON.parse(args));
}

/** Reads Glimmer's `<atem:invoke name="N"><atem:parameter name="P">V</atem:parameter>...</atem:invoke>`. */
function parseAtem(block: string): RawCall[] {
    return [...block.matchAll(/<atem:invoke name="([^"]*)">([\s\S]*?)<\/atem:invoke>/g)].map(([, name, body]) => ({
        name: decodeAttribute(name),
        arguments: Object.fromEntries(
            [...body.matchAll(/<atem:parameter name="([^"]*)">([\s\S]*?)<\/atem:parameter>/g)]
                .map(([, key, value]) => [decodeAttribute(key), value])),
    }));
}

/** Undoes the escapes that Glimmer's template writes in the names of tools and parameters. */
function decodeAttribute(text: string): string {
    return text.replace(/&(lt|gt|quot|#39|amp);/g, (_, name: keyof typeof ESCAPES) => ESCAPES[name]);
}
const ESCAPES = { 'lt': '<', 'gt': '>', 'quot': '"', '#39': "'", 'amp': '&' };

/** Gets the call of `name` with the JSON value `args`; none if either is not what a call needs. */
function makeRawCall(name: unknown, args: unknown): RawCall[] {
    if (typeof name !== 'string' || !args || typeof args !== 'object' || Array.isArray(args))
        return [];
    return [{ name, arguments: args as Record<string, unknown> }];
}

/** Reads DeepSeek's DSML: `<｜DSML｜invoke name="N"><｜DSML｜parameter name="P" string="true|false">V</…>`.
 *  Values marked string="false" are JSON. */
function parseDsml(block: string): RawCall[] {
    const invokes = block.matchAll(
        /<｜DSML｜\s*invoke\s+name\s*=\s*"([^"]*)"\s*>([\s\S]*?)<\/｜DSML｜\s*invoke\s*>/g);
    return [...invokes].map(([, name, body]) => ({
        name,
        arguments: Object.fromEntries([...body.matchAll(new RegExp(
            /<｜DSML｜\s*parameter\s+name\s*=\s*"([^"]*)"(?:\s+string\s*=\s*"(true|false)")?\s*>/.source
            + /([\s\S]*?)<\/｜DSML｜\s*parameter\s*>/.source, 'g'))]
            .map(([, key, isString, value]) => [key, isString === 'false' ? parseJsonOr(value) : value])),
    }));
}

/** Converts text values to the types the tool's schema gives them; values that do not parse stay text. */
function convertArguments(args: Record<string, unknown>, schema?: JsonSchema): Record<string, unknown> {
    return Object.fromEntries(Object.entries(args).map(([key, value]) => {
        const type = schema?.properties?.[key]?.type;
        const isText = type == null || type === 'string' || (Array.isArray(type) && type.includes('string'));
        return [key, typeof value === 'string' && !isText ? parseJsonOr(value) : value];
    }));
}

function parseJsonOr(text: string): unknown {
    try {
        return JSON.parse(text);
    } catch {
        return text;
    }
}

/** Finds the earliest occurrence of any of `marks` in `text`. */
function findFirst(text: string, marks: string[]): { index: number; mark: string } | undefined {
    let best: { index: number; mark: string } | undefined;
    for (const mark of marks) {
        const index = text.indexOf(mark);
        if (index >= 0 && (!best || index < best.index))
            best = { index, mark };
    }
    return best;
}

/** Gets the length of the longest end of `text` that is the start of one of `marks`. */
function getPartialMarkLength(text: string, marks: string[]): number {
    let longest = 0;
    for (const mark of marks) {
        for (let n = Math.min(mark.length - 1, text.length); n > longest; n--) {
            if (text.endsWith(mark.slice(0, n))) {
                longest = n;
                break;
            }
        }
    }
    return longest;
}

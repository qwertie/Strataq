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

/** How a model writes tool calls: Qwen's XML-like form, the Hermes/Qwen3 JSON form, or DeepSeek's DSML. */
export type ToolSyntax = 'xml' | 'json' | 'dsml';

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
    private mode: 'reasoning' | 'content' | 'call';
    /** Whitespace held back at the end of the current section until more text follows it. */
    private pendingSpace = '';
    /** Whitespace held before the current call block, restored if the block turns out to be text. */
    private spaceBeforeCall = '';
    /** True until the current section has emitted non-whitespace text. */
    private atSectionStart = true;
    private readonly marks: { callStart: string; callEnd: string };
    private readonly tools: Map<string, ToolDefinition>;
    private readonly syntax: ToolSyntax;

    /** @param thinking whether the prompt left the model inside a `<think>` section. */
    constructor(thinking: boolean, tools: readonly ToolDefinition[] = [], syntax: ToolSyntax = 'xml') {
        this.syntax = syntax;
        this.mode = thinking ? 'reasoning' : 'content';
        this.marks = syntax === 'dsml' ? { callStart: DSML_CALLS, callEnd: DSML_CALLS_END }
            : { callStart: '<tool_call>', callEnd: '</tool_call>' };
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
        else
            this.emitText(events, this.mode, this.buffer);
        this.buffer = '';
        return events;
    }

    /** Consumes what it can of the buffer; returns true if a section changed, so another step may progress. */
    private step(events: OutputEvent[], final: boolean): boolean {
        if (this.mode === 'call') {
            const end = this.buffer.indexOf(this.marks.callEnd);
            if (end < 0)
                return false;
            const block = this.buffer.slice(0, end + this.marks.callEnd.length);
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
        const marks = this.mode === 'reasoning'
            ? [THINK_END, this.marks.callStart]
            : [THINK_START, this.marks.callStart];
        const found = findFirst(this.buffer, marks);
        if (found) {
            this.emitText(events, this.mode, this.buffer.slice(0, found.index));
            this.buffer = this.buffer.slice(
                found.index + (found.mark === this.marks.callStart ? 0 : found.mark.length));
            if (found.mark === this.marks.callStart) {
                this.mode = 'call';
                this.spaceBeforeCall = this.pendingSpace;
                this.pendingSpace = '';
            } else {
                this.startSection(found.mark === THINK_END ? 'content' : 'reasoning');
            }
            return true;
        }
        // Emit all but a tail that could be the start of a mark
        const keep = final ? 0 : getPartialMarkLength(this.buffer, marks);
        this.emitText(events, this.mode, this.buffer.slice(0, this.buffer.length - keep));
        this.buffer = this.buffer.slice(this.buffer.length - keep);
        return false;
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
        }
        this.pendingSpace += text.slice(body.length);
    }

    /** Gets the calls in a complete call block, or undefined if it is not a valid call of declared tools. */
    private parseCalls(block: string): ToolCall[] | undefined {
        try {
            const raw = this.syntax === 'dsml' ? parseDsml(block) : this.syntax === 'json' ? parseJson(block)
                : parseXml(block);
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
    return templateSource.includes('<function=') ? 'xml' : 'json';
}

const THINK_START = '<think>';
const THINK_END = '</think>';
const DSML_CALLS = '<｜DSML｜ calls>';
const DSML_CALLS_END = '</｜DSML｜ calls>';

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
    if (typeof value.name !== 'string' || !args || typeof args !== 'object' || Array.isArray(args))
        return [];
    return [{ name: value.name, arguments: args as Record<string, unknown> }];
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

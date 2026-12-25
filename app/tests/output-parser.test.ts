import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

import { OutputParser, type OutputEvent, type ToolSyntax } from '../src/chat/output-parser.ts';

/** Events the Python parser gave for fixed model outputs: [kind, text, tool name, arguments]. */
const golden = JSON.parse(readFileSync(new URL('./fixtures/tool-parser-golden.json', import.meta.url), 'utf8'));

describe('OutputParser', () => {
    for (const syntax of ['xml', 'json'] as const) {
        for (const c of golden[syntax]) {
            it.each([1000000, 5, 1])(`${syntax}: ${c.name} (fed %i characters at a time)`, chunk => {
                expect(parse(c.input, c.thinking, syntax, chunk)).toEqual(c.events);
            });
        }
    }

    it.each([1000000, 3, 1])('reads DSML calls (fed %i characters at a time)', chunk => {
        const raw = 'Sure.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
            + '<｜DSML｜ parameter name="city" string="true">Zagreb</｜DSML｜ parameter>\n'
            + '<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n'
            + '</｜DSML｜ calls>';
        expect(parse(raw, false, 'dsml', chunk)).toEqual([
            ['content', 'Sure.', null, null], ['tool_call', '', 'get_weather', { city: 'Zagreb', days: 3 }]]);
    });

    it.each([1000000, 3, 1])("reads Mistral's thinking and calls (fed %i characters at a time)", chunk => {
        const call = (args: string) => `[TOOL_CALLS]get_weather[ARGS]${args}`;
        const raw = '[THINK]Two cities.[/THINK]Sure.' + call('{"city": "Zagreb", "days": 3}') + call('{"city": "[x]"}');
        const start = [['reasoning', 'Two cities.', null, null], ['content', 'Sure.', null, null]];
        expect(parse(raw, false, 'mistral', chunk)).toEqual([...start,
            ['tool_call', '', 'get_weather', { city: 'Zagreb', days: 3 }],
            ['tool_call', '', 'get_weather', { city: '[x]' }]]);
        expect(parse(call('{"city": "Zag'), false, 'mistral', chunk)).toEqual([
            ['content', call('{"city": "Zag'), null, null]]);
        // A call has no end mark, so one that the thinking only mentions must not swallow the answer
        expect(parse('[THINK]I could write [TOOL_CALLS] here.[/THINK]Sure.', false, 'mistral', chunk)).toEqual([
            ['reasoning', 'I could write [TOOL_CALLS] here.', null, null], ['content', 'Sure.', null, null]]);
    });

    it.each([1000000, 3, 1])("reads Glimmer's messages (fed %i characters at a time)", chunk => {
        const call = (args: string) => ' to=get_weather<|message|><atem:function_calls>\n'
            + `<atem:invoke name="get_weather">\n${args}</atem:invoke>\n</atem:function_calls>`;
        const next = '<|eom|><|start|>assistant';
        const raw = ` to=self<|message|>Two <atem:function_calls> cities.${next}`
            + ` to=commentary<|message|>Let me look.${next}`
            + call('<atem:parameter name="city">Zagreb</atem:parameter>\n'
                + '<atem:parameter name="days">3</atem:parameter>\n')
            + next + call('<atem:parameter name="city">a &lt; b\n</atem:parameter>\n');
        expect(parse(raw, false, 'atem', chunk)).toEqual([
            ['reasoning', 'Two <atem:function_calls> cities.', null, null], ['content', 'Let me look.', null, null],
            ['tool_call', '', 'get_weather', { city: 'Zagreb', days: 3 }],
            ['tool_call', '', 'get_weather', { city: 'a &lt; b\n' }]]);
        expect(parse(` to=commentary<|message|>Wait.${next} to=user<|message|>Done.`, false, 'atem', chunk)).toEqual([
            ['content', 'Wait.\n\nDone.', null, null]]);
        expect(parse('<|message|>To nobody', false, 'atem', chunk)).toEqual([['content', 'To nobody', null, null]]);
        // A call that the message ends before its end mark is text, and the next message is read as usual
        expect(parse(` to=user<|message|>Write <atem:function_calls> first.${next} to=user<|message|>Done.`, false, 'atem',
            chunk)).toEqual([['content', 'Write <atem:function_calls> first.\n\nDone.', null, null]]);
        expect(parse(` to=self<|message|>Hm.${next} to=us`, false, 'atem', chunk)).toEqual([
            ['reasoning', 'Hm.', null, null]]);
    });

    it('passes a call cut off by the end of the output through as text', () => {
        expect(parse('Hi <tool_call>\n<function=get_weather>', false, 'xml', 4)).toEqual([
            ['content', 'Hi <tool_call>\n<function=get_weather>', null, null]]);
    });

    it('takes a call of an MCP tool without its server part as that tool, if only one tool ends that way', () => {
        const tools = [{ name: 'read_skill' }, { name: 'assets__get_info' }, { name: 'assets__get_plan' },
            { name: 'a__search' }, { name: 'b__search' }];
        const call = (name: string) => `<tool_call>
<function=${name}>
</function>
</tool_call>`;
        const names = (raw: string) => {
            const p = new OutputParser(false, tools, 'xml');
            return [...p.feed(raw), ...p.finish()].map(e => (e.kind === 'tool_call' ? e.call.name : e.text));
        };
        expect(names(call('get_info'))).toEqual(['assets__get_info']);
        expect(names(call('read_skill'))).toEqual(['read_skill']);
        expect(names(call('search'))).toEqual([call('search')]);
    });

    function parse(raw: string, thinking: boolean, syntax: ToolSyntax, chunk: number) {
        const p = new OutputParser(thinking, golden.tools, syntax);
        const events: OutputEvent[] = [];
        for (let i = 0; i < raw.length; i += chunk)
            events.push(...p.feed(raw.slice(i, i + chunk)));
        events.push(...p.finish());
        const out: unknown[][] = [];
        for (const e of events) {
            if (e.kind === 'tool_call')
                out.push(['tool_call', '', e.call.name, e.call.arguments]);
            else if (out.at(-1)?.[0] === e.kind)
                out.at(-1)![1] += e.text;
            else
                out.push([e.kind, e.text, null, null]);
        }
        return out;
    }
});

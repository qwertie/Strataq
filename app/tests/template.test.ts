import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

import { fromAnthropic, fromOpenAI, type ChatMessage, type ToolDefinition } from '../src/chat/messages.ts';
import { ChatTemplate } from '../src/chat/template.ts';

const fixture = (name: string) => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8'));
const bundled = (name: string) => new ChatTemplate(
    readFileSync(new URL(`../src/chat/templates/${name}.jinja`, import.meta.url), 'utf8'));

/** The tool of the golden 'tool call and response' case, wrapped the way transformers passed it. */
const WEATHER = { type: 'function', function: { name: 'get_weather', description: 'Get the weather',
    parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] } } } as unknown as
    ToolDefinition;

/** Qwen4-35B-A3B's chat template, in the pack Strataq made from its GGUF on the developer's computer. */
const QWEN4_TEMPLATE = 'C:/AI-models/Qwen4-35B-A3B-GGUF/strataq-packs/Qwen4-35B-A3B-UD-Q4_K_S/tokenizer/'
    + 'chat_template.jinja';

describe('ChatTemplate', () => {
    it('renders the Qwen golden prompts as Python jinja2 did', () => {
        const qwen = bundled('qwen');
        for (const c of fixture('qwen-template-golden.json') as { name: string; messages: ChatMessage[];
            rendered: string | null; error: string | null }[]) {
            if (c.error)
                expect(() => qwen.render(c.messages), c.name).toThrow();
            else
                expect(qwen.render(c.messages, c.name === 'tool call and response' ? [WEATHER] : undefined,
                    c.name !== 'no generation prompt',
                    c.name === 'thinking disabled' ? { enable_thinking: false } : {}), c.name).toBe(c.rendered);
        }
    });

    it('gives a template that lacks an effort word the next stronger one it names', () => {
        const efforts = new ChatTemplate("{%- if reasoning_effort not in ('xhigh', 'high', 'low') -%}"
            + "{{- raise_exception('no') -}}{%- endif -%}{{- reasoning_effort -}}");
        expect(['low', 'medium', 'high', 'xhigh'].map(e => efforts.render([], undefined, true,
            { reasoning_effort: e }))).toEqual(['low', 'high', 'high', 'xhigh']);
        const qwen38 = bundled('qwen'), user: ChatMessage[] = [{ role: 'user', content: 'Hi' }];
        expect(qwen38.render(user, undefined, true, { reasoning_effort: 'medium' })).not.toMatch(/effort/);
    });

    it.skipIf(!existsSync(QWEN4_TEMPLATE))("renders Qwen4's own template with thinking on, off and at each effort",
        () => {
            const qwen4 = new ChatTemplate(readFileSync(QWEN4_TEMPLATE, 'utf8'));
            const messages: ChatMessage[] = [{ role: 'system', content: 'Be brief.' },
                { role: 'user', content: 'Weather?' }];
            const render = (kwargs: Record<string, unknown>) => qwen4.render(messages, [WEATHER], true, kwargs);
            expect(render({})).toMatch(/^<\|im_start\|>system\nReasoning effort is set to high\.\n\n# Tools\n/);
            const end = '<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n'
                + '<|im_start|>assistant\n<think>';
            expect(render({}).slice(-end.length)).toBe(end);
            expect(render({ enable_thinking: false })).toMatch(/effort is set to off\.[^]*<think><\/think>$/);
            for (const effort of ['low', 'medium', 'high', 'xhigh'])
                expect(render({ reasoning_effort: effort })).toMatch(/<think>$/);
        });

    it('renders the DeepSeek golden prompts', () => {
        const ds = bundled('deepseek41');
        for (const c of fixture('deepseek41/golden.json')) {
            const conv = fromOpenAI(c.request, 'deepseek41');
            expect(ds.render(conv.messages, conv.tools, true, conv.kwargs), `${c.id} ${c.mode}`).toBe(c.text);
        }
    });

    it("renders Mistral 5 Nano's golden prompts as Python jinja2 did", () => {
        const template = new ChatTemplate(readFileSync(
            new URL('./fixtures/nemochonk/chat_template.jinja', import.meta.url), 'utf8'), 'nemochonk');
        for (const c of fixture('nemochonk/golden.json')) {
            const conv = fromOpenAI(c.request, 'nemochonk');
            expect(template.render(conv.messages, conv.tools, true, conv.kwargs), c.name).toBe(c.rendered);
        }
    });

    it("renders Muse Glimmer's golden prompts as Python jinja2 did", () => {
        const template = new ChatTemplate(readFileSync(
            new URL('./fixtures/glimmer/chat_template.jinja', import.meta.url), 'utf8'), 'glimmer');
        for (const c of fixture('glimmer/golden.json')) {
            const conv = fromOpenAI(c.request, 'glimmer');
            // (the template shows the model today's date)
            const kwargs = { ...conv.kwargs, current_date: '2026-12-25' };
            expect(template.render(conv.messages, conv.tools, true, kwargs), c.name).toBe(c.rendered);
        }
        // each result names its tool, whatever order the results come in
        const results = fromAnthropic({ max_tokens: 9, messages: [{ role: 'user', content: 'Go' },
            { role: 'assistant', content: ['one', 'two'].map(name => ({ type: 'tool_use', id: `id-${name}`, name })) },
            { role: 'user', content: ['two', 'one'].map(name =>
                ({ type: 'tool_result', tool_use_id: `id-${name}`, content: `${name} done` })) }] }, 'glimmer');
        const text = template.render(results.messages);
        for (const name of ['one', 'two'])
            expect(text).toContain(`<|start|>tool ${name}<|message|><tool_output name="${name}">\n${name} done\n`);
    });
});

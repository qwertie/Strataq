import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

import { fromOpenAI, type ChatMessage, type ToolDefinition } from '../src/chat/messages.ts';
import { ChatTemplate } from '../src/chat/template.ts';

const fixture = (name: string) => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8'));
const bundled = (name: string) => new ChatTemplate(
    readFileSync(new URL(`../src/chat/templates/${name}.jinja`, import.meta.url), 'utf8'));

/** The tool of the golden 'tool call and response' case, wrapped the way transformers passed it. */
const WEATHER = { type: 'function', function: { name: 'get_weather', description: 'Get the weather',
    parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] } } } as unknown as
    ToolDefinition;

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

    it('renders the DeepSeek golden prompts', () => {
        const ds = bundled('deepseek41');
        for (const c of fixture('deepseek41/golden.json')) {
            const conv = fromOpenAI(c.request, 'deepseek41');
            expect(ds.render(conv.messages, conv.tools, true, conv.kwargs), `${c.id} ${c.mode}`).toBe(c.text);
        }
    });
});

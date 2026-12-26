import { Template } from '@huggingface/jinja';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';

import { type ModelFamily } from '../base/model-configs.ts';
import { type ChatMessage, type ToolDefinition, getText } from './messages.ts';

/** Template variables besides the messages, e.g. `enable_thinking` or `reasoning_effort`. */
export type TemplateKwargs = Record<string, unknown>;

/** A model's Jinja chat template, which turns a conversation into the text the model reads. */
export class ChatTemplate {
    private readonly template: Template;

    constructor(
        /** Gets the template's Jinja text. */
        readonly source: string,
        /** The family's own way to render, where it differs from Qwen's. */
        private readonly family: ModelFamily = 'qwen',
    ) {
        this.template = new Template(adaptToLibrary(source));
    }

    /** Loads the template of a pack's tokenizer folder, or the bundled one for the model family when the pack
     *  has none. DeepSeek V4.1 always uses the bundled template: some packs spell tool calls differently from
     *  what the parser reads. */
    static load(tokenizerFolder: string, family: ModelFamily): ChatTemplate {
        const own = path.join(tokenizerFolder, 'chat_template.jinja');
        if (family in OWN_TOKENS && !existsSync(own))
            throw new Error('The model has no chat template (tokenizer.chat_template).');
        const file = family !== 'deepseek41' && existsSync(own) ? own
            : new URL(`./templates/${family === 'qwen' ? 'qwen' : 'deepseek41'}.jinja`, import.meta.url);
        return new ChatTemplate(readFileSync(file, 'utf8'), family);
    }

    /** Renders `messages`. A finished assistant turn with no text, images or tool calls is left out (except as
     *  the last message), so that empty answers are not shown to the model as examples to follow. */
    render(messages: readonly ChatMessage[], tools?: readonly ToolDefinition[], addGenerationPrompt = true,
        kwargs: TemplateKwargs = {}): string {
        const kept = messages.filter((m, i) => i === messages.length - 1 || !isEmptyAssistantTurn(m));
        const ownTokens = OWN_TOKENS[this.family];
        return this.template.render({
            // (Glimmer's template names the tool of each result)
            messages: this.family === 'glimmer'
                ? kept.map(m => (m.role === 'tool' ? { ...m, name: m.tool_name ?? 'tool' } : m)) : kept,
            add_generation_prompt: addGenerationPrompt, dict: makeDict,
            // (a template that does not spell its start token itself reads OpenAI's wrapped tools)
            tools: !tools?.length ? undefined : ownTokens ? tools.map(t => ({ type: 'function', function: t })) : tools,
            ...ownTokens,
            ...kwargs, ...this.getNamedEffort(kwargs.reasoning_effort),
        });
    }

    /** Gets a replacement for the reasoning effort `effort` if it is a word of QWEN_EFFORTS that the template does
     *  not name (Qwen4's template refuses "medium"): the next stronger word that it names. Returns no variables if
     *  `effort` needs no replacement or has none. */
    private getNamedEffort(effort: unknown): TemplateKwargs {
        const isNamed = (word: string) => this.source.includes(`'${word}'`) || this.source.includes(`"${word}"`);
        const at = QWEN_EFFORTS.indexOf(String(effort));
        const stronger = at < 0 || isNamed(QWEN_EFFORTS[at]) ? undefined : QWEN_EFFORTS.slice(at + 1).find(isNamed);
        return stronger ? { reasoning_effort: stronger } : {};
    }
}

/** Spells what @huggingface/jinja lacks in `source` (Glimmer's template) with what it has: the `sameas` test of true
 *  and false, and the `unique` filter, whose list there repeats a name only for tools in namespaces, which Strataq
 *  does not send. */
function adaptToLibrary(source: string): string {
    return source.replace(/\bis (not )?sameas (true|false)\b/g, 'is $1$2')
        .replace('| unique(case_sensitive=true) | sort(', '| sort(');
}

/** The start and end tokens of the families whose templates take them as variables. */
const OWN_TOKENS: Readonly<Partial<Record<ModelFamily, TemplateKwargs>>> = {
    nemochonk: { bos_token: '<s>', eos_token: '</s>' }, glimmer: { bos_token: '<|begin_of_text|>' },
};

/** The reasoning efforts that the Qwen templates know, weakest first. */
const QWEN_EFFORTS = ['low', 'medium', 'high', 'xhigh'];

function isEmptyAssistantTurn(m: ChatMessage) {
    return m.role === 'assistant' && !getText(m.content).trim() && !m.tool_calls?.length
        && !(Array.isArray(m.content) && m.content.some(part => part.type === 'image'));
}

/** Python's `dict(mapping, key=value, ...)`, which @huggingface/jinja lacks and the DeepSeek template uses. The
 *  library passes the template's values (and keyword arguments, as the last one) as Maps of its runtime values,
 *  and converts the plain object returned back into runtime values. */
function makeDict(...mappings: Map<string, unknown>[]): Record<string, unknown> {
    return Object.fromEntries(mappings.flatMap(m => [...m.entries()].map(([k, v]) => [k, toPlain(v)])));
}

/** Converts a @huggingface/jinja runtime value back into a plain JavaScript value. */
function toPlain(v: unknown): unknown {
    if (!v || typeof v !== 'object' || !('type' in v) || !('value' in v))
        return v;
    const value = v.value;
    if (value instanceof Map)
        return Object.fromEntries([...value.entries()].map(([k, x]) => [k, toPlain(x)]));
    return Array.isArray(value) ? value.map(toPlain) : value;
}

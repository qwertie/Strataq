import { afterEach, describe, expect, it, vi } from 'vitest';

import { type ChatMessage } from '../src/chat/messages.ts';
import { ChatTemplate } from '../src/chat/template.ts';
import { Tokenizer } from '../src/chat/tokenizer.ts';
import { type GenerateOptions } from '../src/engine/engine.ts';
import { LoadedModel } from '../src/server/model.ts';

const { start } = vi.hoisted(() => ({ start: vi.fn() }));
vi.mock('../src/engine/engine.ts', () => ({ Engine: { start } }));

/** Supplies enough model metadata to exercise prompt validation without an engine. */
const ENTRY = { name: 'test', file: '/user-data/test.json', config: { exe: 'mock', tokenizer: '/tokens' } };
/** Engine folders that hold no engines: the tests' model configurations name their own program. */
const ENGINES = { downloads: '/engines', gpuLibraries: '/gpu-libraries' };

afterEach(() => {
    vi.restoreAllMocks();
    start.mockReset();
});

describe('Model startup and prompt validation', () => {
    it('does not start an engine when the tokenizer cannot load', async () => {
        vi.spyOn(Tokenizer, 'load').mockRejectedValue(new Error('missing vocabulary'));
        await expect(LoadedModel.load(ENTRY, '/logs', ENGINES)).rejects.toThrow('missing vocabulary');
        expect(start).not.toHaveBeenCalled();
    });

    it('does not start an engine when its template cannot load', async () => {
        vi.spyOn(Tokenizer, 'load').mockResolvedValue(new Tokenizer(['a'], []));
        vi.spyOn(ChatTemplate, 'load').mockImplementation(() => { throw new Error('invalid template'); });
        await expect(LoadedModel.load(ENTRY, '/logs', ENGINES)).rejects.toThrow('invalid template');
        expect(start).not.toHaveBeenCalled();
    });

    it('rejects an oversized prompt before yielding a streaming event', async () => {
        vi.spyOn(Tokenizer, 'load').mockResolvedValue(new Tokenizer(['a'], []));
        vi.spyOn(ChatTemplate, 'load').mockReturnValue(new ChatTemplate('a'));
        start.mockResolvedValue({ maxContext: 8 });
        const model = await LoadedModel.load(ENTRY, '/logs', ENGINES);
        await expect(model.chat({ messages: [], kwargs: {} }, {}).next()).rejects.toThrow('does not fit');
    });

    it.each([0, -1, 1.5, NaN])('rejects the invalid output token limit %s', async maxTokens => {
        vi.spyOn(Tokenizer, 'load').mockResolvedValue(new Tokenizer(['a'], []));
        vi.spyOn(ChatTemplate, 'load').mockReturnValue(new ChatTemplate('a'));
        start.mockResolvedValue({ maxContext: 8192 });
        const model = await LoadedModel.load(ENTRY, '/logs', ENGINES);
        await expect(model.chat({ messages: [], kwargs: {} }, { maxTokens }).next())
            .rejects.toThrow('positive whole number');
    });

    it('asks the engine for restore points at the turns of a long prompt', async () => {
        const tokens = ['a', 'Ċ', '<|im_start|>', '<|im_end|>', 'user', 'system', 'assistant'];
        vi.spyOn(Tokenizer, 'load').mockResolvedValue(new Tokenizer(tokens, [], [1, 1, 3, 3, 1, 1, 1], 'qwen4'));
        vi.spyOn(ChatTemplate, 'load').mockReturnValue(new ChatTemplate('{% for m in messages %}<|im_start|>'
            + '{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n'));
        const generate = vi.fn(async function* (_tokens: readonly number[], _options: GenerateOptions) {
            yield { type: 'done', stats: { finish: 'stop' } };
        });
        start.mockResolvedValue({ maxContext: 1 << 20, generate });
        const model = await LoadedModel.load(ENTRY, '/logs', ENGINES);
        const turns: [ChatMessage['role'], number][] = [
            ['system', 1500], ['user', 1500], ['assistant', 10], ['user', 2000],
        ];
        const messages = turns.map(([role, length]) => ({ role, content: 'a'.repeat(length) }));
        for await (const _ of model.chat({ messages, kwargs: {} }, {}))
            ;
        const [prompt, options] = generate.mock.calls[0];
        // Each turn adds 5 tokens to its text: its opener (2), a line end, <|im_end|> and a line end
        const secondUser = 1500 + 1500 + 10 + 3 * 5;
        expect(options.keys).toMatchObject({ shared: 1505, marks: String(secondUser), tail: prompt.length - 512 });
    });
});

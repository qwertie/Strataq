import { afterEach, describe, expect, it, vi } from 'vitest';

import { ChatTemplate } from '../src/chat/template.ts';
import { Tokenizer } from '../src/chat/tokenizer.ts';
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
});

import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { expect, it } from 'vitest';

import { getEngine } from '../src/base/engines.ts';
import { getFamily, getNewModelConfig, type ModelConfigEntry } from '../src/base/model-configs.ts';
import { findModel, findPictureSetup, getEngineCommand, prepareModel } from '../src/engine/launch.ts';
import { LoadedModel } from '../src/server/model.ts';

it('recognizes an ONNX file without making a GGUF pack or starting the Qwen picture reader', async () => {
    const folder = await mkdtemp(path.join(tmpdir(), 'strataq-onnx-'));
    try {
        const file = path.join(folder, 'falcon.onnx');
        await writeFile(file, '');
        const entry = makeEntry(file);
        expect(await findModel(entry)).toEqual({ file, arch: 'onnx' });
        const { config } = await prepareModel(entry);
        expect(getFamily(config)).toBe('onnx');
        expect(getEngine(config).name).toBe('strata-onnx');
        expect(config.tokenizer).toBe(folder);
        expect(config.args).toEqual(['--model', file, '--max-context', '8192']);
        const folders = { downloads: folder, gpuLibraries: folder };
        const inherited = { ...config, exe: 'strata-onnx', gpu: '0,1', parallel: 2, mtp: false };
        const command = getEngineCommand({ ...entry, config: inherited }, folder, folders);
        expect(command.args).toEqual(config.args);
        expect(await findPictureSetup({ ...entry, config }, command, folders)).toHaveProperty('off');
        await expect(prepareModel({ ...entry, config: { ...config, arch: 'qwen4exp' } })).rejects.toThrow(/onnx/i);
    } finally {
        await rm(folder, { recursive: true });
    }
});

// Opt in with the pinned Falcon fixture and a built engine (docs/ONNX.md). No downloads in the test suite.
const model = process.env.STRATAQ_TEST_FALCON;
it.skipIf(!model)('chats twice with fresh Falcon state, then cancels a streaming request', async () => {
    const folder = await mkdtemp(path.join(tmpdir(), 'strataq-falcon-'));
    const entry = makeEntry(path.resolve(model!));
    entry.config.exe = process.env.STRATAQ_TEST_ONNX_EXE;
    try {
        const loaded = await LoadedModel.load(entry, folder, {
            checkout: path.resolve('..'), downloads: folder, gpuLibraries: folder,
        });
        try {
            const conversation = { messages: [{ role: 'user' as const, content: 'Hello' }], kwargs: {} };
            const prompt = loaded.tokenizer.encode(loaded.renderPrompt(conversation), true);
            // Reference token IDs from the demo's Hugging Face tokenizer.
            expect(prompt).toEqual([
                709, 227, 2101, 709, 12698, 228, 709, 227, 963, 10259, 709,
            ]);
            const text = 'Hello,世界! 123. Café🙂';
            const ids = loaded.tokenizer.encode(text, true);
            expect(ids).toEqual([12698, 535, 3282, 755, 26811, 745, 524, 731, 540, 541, 542, 537,
                852, 1492, 4845, 9327, 758, 735]);
            expect(loaded.tokenizer.decode(ids)).toBe(text);
            // Reference continuation from Transformers.js with Q4 and greedy decoding.
            for (let i = 0; i < 2; ++i) {
                const events = [];
                const options = { temperature: 0, maxTokens: 8, wantLogprobs: true };
                for await (const event of loaded.chat(conversation, options))
                    events.push(event);
                expect(events.at(-1)?.kind).toBe('done');
                const tokens = events.filter(e => e.kind === 'logprob');
                expect(tokens).toHaveLength(8);
                expect(tokens.every(t => Number.isFinite(t.logprob))).toBe(true);
                const reply = events.map(e => e.kind === 'content' ? e.text : '').join('');
                expect(reply).toBe('Hello! How can I assist you today');
            }

            const abort = new AbortController();
            let finish;
            for await (const e of loaded.engine.generate(prompt, { maxNew: 128, signal: abort.signal })) {
                if (e.type === 'token' && !abort.signal.aborted) {
                    const report = await loaded.engine.getMemory();
                    expect(report.memories.find(m => m.id === 'ram')?.uses.conversations).toBeGreaterThan(0);
                    abort.abort();
                }
                if (e.type === 'done')
                    finish = e.stats.finish;
            }
            expect(finish).toBe('cancel');
            expect(await loaded.engine.listConversations()).toEqual([]);
            expect((await loaded.engine.getMemory()).memories[0].uses.conversations).toBeUndefined();
            await expect(loaded.engine.generate([32768], { maxNew: 1 }).next()).rejects.toThrow(/vocabulary/);
            const sample = async () => {
                const tokens = [];
                const keys = { seed: 42, temperature: 0.7, top_p: 0.9, top_k: 16, min_p: 0.02 };
                for await (const e of loaded.engine.generate(prompt, { maxNew: 5, keys })) {
                    if (e.type === 'token')
                        tokens.push(e.id);
                }
                return tokens;
            };
            const first = await sample();
            expect(first.length).toBeGreaterThan(0);
            expect(await sample()).toEqual(first);
        } finally {
            await loaded.unload();
        }
    } finally {
        await rm(folder, { recursive: true });
    }
}, 120_000);

function makeEntry(file: string): ModelConfigEntry {
    return { name: 'falcon', file: path.join(path.dirname(file), 'falcon.json'),
        config: { ...getNewModelConfig('onnx'), model: path.basename(file) } };
}

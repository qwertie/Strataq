import { createHash } from 'node:crypto';
import { createReadStream, existsSync } from 'node:fs';
import { appendFile, mkdir, mkdtemp, open, readFile, readdir, realpath, rename, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterAll, describe, expect, it, vi } from 'vitest';

import { getNewModelConfigName } from '../src/base/model-configs.ts';
import { ProblemError } from '../src/base/problems.ts';
import { Tokenizer } from '../src/chat/tokenizer.ts';
import { findPackGguf, findPictureSetup, getEngineCommand, prepareModel } from '../src/engine/launch.ts';
import { findAddon } from '../src/packs/addons.ts';
import { findDrafterFile, findMistralDrafterFile, findPictureReaderWeights } from '../src/packs/companions.ts';
import { buildDeepSeekPack, findDeepSeekFiles } from '../src/packs/deepseek-pack.ts';
import { findDrafterTensors, makeDrafterGguf } from '../src/packs/drafter-gguf.ts';
import { buildDrafter, buildInFileDrafter, hasInFileDrafter } from '../src/packs/drafter-pack.ts';
import {
    decodeValues, getBitsPerWeight, getTensorBytesWithout, readFileRange, readGguf, readGgufModel, roundToBf16,
    widenBf16, writeGguf,
    type GgufFile,
} from '../src/packs/gguf.ts';
import { formatPythonFloat, formatPythonJson } from '../src/packs/python-format.ts';
import { findModelFile, getModelArgs, getPackFolder, preparePack, upgradeLegacyDrafter } from '../src/packs/packs.ts';
import { PREPARING_MODEL } from '../src/base/load-steps.ts';
import { buildQwen38Pack, checkTensorTypes } from '../src/packs/qwen38-pack.ts';

import { writeTokenizer } from '../src/packs/tokenizer-export.ts';

/** The checkout whose data files Strataq uses, if not the one the tests are in. */
const checkout = vi.hoisted((): { folder?: string } => ({}));
vi.mock('../src/engine/builds.ts', async importOriginal => {
    const original = await importOriginal<typeof import('../src/engine/builds.ts')>();
    return { ...original, get STRATAQ_FOLDER() {
        return checkout.folder ?? original.STRATAQ_FOLDER;
    } };
});
vi.mock('../src/packs/drafter-pack.ts', async importOriginal => {
    const original = await importOriginal<typeof import('../src/packs/drafter-pack.ts')>();
    return { ...original, buildDrafter: vi.fn(original.buildDrafter) };
});

// The real path, as preparePack names a pack by its model's real folder and a temporary folder may be a short name
// such as C:\Users\RUNNER~1 or a link
const scratch = await realpath(await mkdtemp(path.join(os.tmpdir(), 'strataq-packs-test-')));
afterAll(() => rm(scratch, { recursive: true, force: true }));

describe('formatPythonFloat and formatPythonJson', () => {
    it('print as Python does', () => {
        expect([16, 0.5, 1e-5, 0.0001, 9.999999974752427e-7, 1e16, 1234567890123456, -2.5, 0]
            .map(formatPythonFloat)).toEqual(['16.0', '0.5', '1e-05', '0.0001', '9.999999974752427e-07', '1e+16',
            '1234567890123456.0', '-2.5', '0.0']);
        expect(formatPythonJson(new Map([['1', 0], ['0', 1]]))).toBe('{"1": 0, "0": 1}');
        expect(formatPythonJson({ a: [1, 2], b: {}, c: 'é', e: 0 }, { indent: 1, floatKeys: ['e'] }))
            .toBe('{\n "a": [\n  1,\n  2\n ],\n "b": {},\n "c": "\\u00e9",\n "e": 0.0\n}');
    });
});

describe('decodeValues', () => {
    it('decodes Q5_K as ggml does', () => {
        // d 1, minimum 0.5; runs 0-3: scale 2, minimum 1; runs 4-7: scale 3, minimum 1; every low nibble 1 and high
        // nibble 2; the fifth bit set in run 0 only
        const block = Buffer.alloc(176);
        block.writeUInt16LE(0x3C00, 0);
        block.writeUInt16LE(0x3800, 2);
        block.fill(2, 4, 8).fill(1, 8, 12).fill(0x13, 12, 16).fill(1, 16, 48).fill(0x21, 48, 176);
        const values = decodeValues(block, 'Q5_K');
        expect(Array.from({ length: 8 }, (_, run) => values[run * 32 + 31]))
            .toEqual([33.5, 3.5, 1.5, 3.5, 2.5, 5.5, 2.5, 5.5]);
    });

    // The expected values are those of llama.cpp's gguf-py (gguf.quants.dequantize, a port of ggml's
    // dequantize_row_*) for the same bytes
    it.each([
        ['Q4_K', 144, [0, 2], '2181fcd2cb937dfefb2f51c49fc273a980f6ea82533abf82f3675475b68e2967',
            [7.4512939453125, -0.3468017578125, 5.9921875, 26.968017578125, 33.67919921875]],
        ['Q5_K', 176, [0, 2], 'a4f29c6b24909d9890ad8ccd18b33e45b348aaee948f06bb62e68d74da049cef',
            [109.217041015625, 26.437255859375, -5.6644287109375, 2.036865234375, 127.943359375]],
        ['Q6_K', 210, [208], '8702d8017d896aa72b394cd12f2aaafcb024d4b82226f03969a26f0a31e0481d',
            [-116.971435546875, 148.163818359375, -25.19384765625, 582.2578125, -48.38818359375]],
        ['IQ4_NL', 18, [0], '24f8153478c605b0de890906fb13680c3be4a5a0a77c9187dbfa03dabdfe8a16',
            [-4.8988037109375, -3.4991455078125, -1.99951171875, -4.39892578125, -12.996826171875]],
    ] as const)('decodes %s as ggml does', (type, blockBytes, scaleOffsets, sha256, samples) => {
        const values = decodeValues(makeQuantBlocks(blockBytes, scaleOffsets), type);
        expect([0, 1, 37, values.length / 2 + 2, values.length - 1].map(i => values[i])).toEqual(samples);
        expect(createHash('sha256').update(Buffer.from(values.buffer)).digest('hex')).toBe(sha256);
    });

    it('reads every F16 scale encoding in little-endian Q8_0 blocks', () => {
        const raw = Buffer.alloc(65536 * 34);
        for (let bits = 0; bits < 65536; bits++) {
            raw.writeUInt16LE(bits, bits * 34);
            raw.fill(1, bits * 34 + 2, (bits + 1) * 34);
        }
        const values = decodeValues(raw, 'Q8_0');
        for (let bits = 0; bits < 65536; bits++) {
            const sign = bits & 0x8000 ? -1 : 1, exponent = (bits >>> 10) & 31, fraction = bits & 1023;
            const expected = exponent === 31 ? (fraction ? NaN : sign * Infinity)
                : sign * (exponent ? (1024 + fraction) * 2 ** (exponent - 25) : fraction * 2 ** -24);
            if (!Object.is(values[bits * 32], expected))
                throw new Error(`F16 scale ${bits.toString(16)} decoded as ${values[bits * 32]}, expected ${expected}`);
        }
    });

    /** Makes two blocks of `blockBytes` pseudo-random bytes (seeded with `blockBytes`), whose F16 scales at
     *  `scaleOffsets` are set to numbers from 0.1 to 0.8, so that every value is finite. */
    function makeQuantBlocks(blockBytes: number, scaleOffsets: readonly number[]) {
        const raw = Buffer.alloc(2 * blockBytes);
        for (let i = 0, x = blockBytes; i < raw.length; i++) {
            x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
            raw[i] = x >>> 24;
        }
        for (let b = 0; b < 2; b++) {
            scaleOffsets.forEach((at, k) => raw.writeUInt16LE(0x2E66 + 0x0400 * b + 0x0100 * k, b * blockBytes + at));
        }
        return raw;
    }
});

describe('BF16 bulk conversions', () => {
    it('widens every BF16 bit pattern exactly, including NaN payloads and signed zero', () => {
        const storage = Uint16Array.from({ length: 65538 }, (_, i) => i - 1);
        const halves = storage.subarray(1, -1);
        const expected = Uint32Array.from(halves, h => h << 16);
        expect(new Uint32Array(widenBf16(halves).buffer)).toEqual(expected);
    });

    it('keeps the previous rounding bits at ties, carry boundaries and nonfinite values', () => {
        // Every high half, with low halves on either side of rounding and carry boundaries, also covers
        // subnormals, signed zero, infinities and both signs of signaling and quiet NaNs.
        const lows = [0, 1, 0x7FFE, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF];
        const bits = new Uint32Array(65536 * lows.length + 2);
        for (let high = 0; high < 65536; high++) {
            for (let j = 0; j < lows.length; j++)
                bits[1 + high * lows.length + j] = (high << 16) | lows[j];
        }
        const view = bits.subarray(1, -1);
        const expected = Uint16Array.from(view, b => (b + 0x7FFF + ((b >>> 16) & 1)) >>> 16);
        expect(roundToBf16(new Float32Array(view.buffer, view.byteOffset, view.length))).toEqual(expected);
    });
});

describe('getTensorBytesWithout', () => {
    it("counts a pack's weights without the table the engine reads from the SSD, padding included", async () => {
        const out = path.join(scratch, 'weights.gguf');
        const tensor = (name: string, count: number) =>
            ({ name, typeName: 'F32', shape: [count], getData: async () => Buffer.alloc(count * 4) });
        await writeGguf(out, {}, [tensor('a', 3), tensor('per_layer_token_embd.weight', 16), tensor('b', 8)]);
        const gguf = await readGguf(out);
        // a: 12 bytes and 20 of padding; the table: 64; b: 32, up to the file's end
        expect(getTensorBytesWithout(gguf, new Set(['per_layer_token_embd.weight']))).toBe(32 + 32);
        expect(getTensorBytesWithout(gguf, new Set(['b']))).toBe(32 + 64);
        expect(getTensorBytesWithout(gguf, new Set())).toBe(gguf.size - gguf.dataStart);
    });
});

describe('findDeepSeekFiles', () => {
    it("takes the last file for the Engram table even when its split numbers are another pack's", async () => {
        const folder = await mkdtemp(path.join(scratch, 'ds-twin-'));
        const [first, last] = [1, 2].map(n => path.join(folder, `d-0000${n}-of-00002.gguf`));
        await writeFile(first, makeGguf([['general.architecture', 'deepseek41'], ['split.no', 0],
            ['split.count', 2], ['deepseek41.engram.token_map', [0]]], [f32Tensor('a', [32], () => 0)]));
        // (a hard link to the Engram table of a pack of 7 files)
        await writeFile(last, makeGguf([['split.no', 6], ['split.count', 7]],
            [f32Tensor('per_layer_token_embd.weight', [32], () => 0)]));
        expect(await findDeepSeekFiles(first)).toMatchObject({ shards: [first], engram: last });
    });
});

describe('getBitsPerWeight', () => {
    it('averages over the weights of every file, without lookup tables and metadata tensors', async () => {
        const tensor = (name: string, count: number, typeName = 'F32') => ({ name, typeName, shape: [count],
            getData: async () => Buffer.alloc(count * (typeName === 'F32' ? 4 : 1)) });
        const [first, second] = ['bits-1.gguf', 'bits-2.gguf'].map(name => path.join(scratch, name));
        await writeGguf(first, {}, [tensor('a', 8), tensor('per_layer_token_embd.weight', 64),
            tensor('blk.0.engram_kv.weight', 64), tensor('map', 32, 'I8')]);
        await writeGguf(second, {}, [tensor('b', 24)]);
        // a: 32 bytes; b: 96 bytes; 32 weights of 4 bytes each
        expect(getBitsPerWeight(await Promise.all([first, second].map(readGguf)))).toBe(32);
        expect(getBitsPerWeight([await readGguf(second)].map(f => ({ ...f, tensors: [] })))).toBeUndefined();
    });
    it('counts 16-bit matrices as the 8-bit ones the engine makes of them, when asked to', async () => {
        const file = path.join(scratch, 'bits-3.gguf');
        await writeGguf(file, {}, ['token_embd.weight', 'output.weight'].map(name => ({ name, typeName: 'BF16',
            shape: [32], getData: async () => Buffer.alloc(64) })));
        const files = [await readGguf(file)];
        expect(getBitsPerWeight(files)).toBe(16);
        expect(getBitsPerWeight(files, true)).toBe((16 + 8.5) / 2);   // (the embedding stays as it is)
    });
});

describe('writeTokenizer', () => {
    const metadata = {
        'general.architecture': 'qwen4exp', 'tokenizer.ggml.model': 'gpt2', 'tokenizer.ggml.pre': 'qwen35',
        'tokenizer.ggml.tokens': ['a', 'b', 'ab', '<|im_end|>', '1', '0'], 'tokenizer.ggml.merges': ['a b'],
        'tokenizer.ggml.token_type': [1, 1, 1, 3, 1, 1], 'tokenizer.ggml.eos_token_id': 3,
        'tokenizer.chat_template': '{{ messages }}\n',
    };

    it('writes a Qwen tokenizer that the server reads', async () => {
        const folder = path.join(scratch, 'qwen-tokenizer');
        await writeTokenizer(metadata, folder);
        const read = (name: string) => readFile(path.join(folder, name), 'utf8');
        // (token order kept, though "1" and "0" look like numbers)
        expect(await read('vocab.json')).toBe('{"a": 0, "b": 1, "ab": 2, "<|im_end|>": 3, "1": 4, "0": 5}');
        expect(await read('merges.txt')).toBe('a b');
        expect(await read('token_type.json')).toBe('[1, 1, 1, 3, 1, 1]');
        expect(JSON.parse(await read('tokenizer.json'))).toMatchObject({ pre: 'qwen35', vocab_size: 6, n_merges: 1,
            special_ids: { 'tokenizer.ggml.eos_token_id': 3 } });
        expect(await read('chat_template.jinja')).toBe('{{ messages }}\n');
        const tok = await Tokenizer.load(folder);
        expect(tok.encode('ab<|im_end|>', true)).toEqual([2, 3]);
    });

    it("writes DeepSeek's settings, and refuses a model without a chat template", async () => {
        const folder = path.join(scratch, 'deepseek-tokenizer');
        await writeTokenizer({ ...metadata, 'general.architecture': 'deepseek41' }, folder);
        expect(await readFile(path.join(folder, 'tokenizer.json'), 'utf8'))
            .toBe('{\n "pre": "deepseek3",\n "special_ids": {\n  "bos": 0,\n  "eos": 3,\n  "pad": 2\n }\n}');
        await expect(writeTokenizer({ ...metadata, 'general.architecture': 'deepseek41',
            'tokenizer.chat_template': '' }, folder)).rejects.toThrow(/chat template/);
    });

    it("writes Mistral's settings, and refuses another rule for splitting text", async () => {
        const folder = path.join(scratch, 'mistral-tokenizer');
        const mistral = { ...metadata, 'general.architecture': 'nemochonk', 'tokenizer.ggml.pre': 'tekken-num3' };
        await writeTokenizer(mistral, folder);
        expect(JSON.parse(await readFile(path.join(folder, 'tokenizer.json'), 'utf8')))
            .toEqual({ pre: 'tekken-num3', special_ids: { bos: 0, eos: 3, pad: 2 } });
        expect((await Tokenizer.load(folder)).encode('ab<|im_end|>', true)).toEqual([2, 3]);
        await expect(writeTokenizer({ ...mistral, 'tokenizer.ggml.pre': 'tekken' }, folder)).rejects.toThrow(/tekken/);
    });

    it("writes Glimmer's settings", async () => {
        const folder = path.join(scratch, 'glimmer-tokenizer');
        const glimmer = { ...metadata, 'general.architecture': 'muse-glimmer', 'tokenizer.ggml.pre': 'inkling2' };
        await writeTokenizer(glimmer, folder);
        expect(JSON.parse(await readFile(path.join(folder, 'tokenizer.json'), 'utf8')).pre).toBe('inkling2');
        await expect(writeTokenizer({ ...glimmer, 'tokenizer.ggml.pre': 'llama4' }, folder)).rejects.toThrow(/llama4/);
    });
});

describe('model configurations', () => {
    it('find the model in a folder beside its picture reader, drafter and Engram files', async () => {
        const folder = path.join(scratch, 'find-model');
        await mkdir(folder);
        for (const name of ['M-00001-of-00002.gguf', 'M-00002-of-00002.gguf', 'mmproj-M.gguf', 'dspark-M.gguf',
            'M-Engram-IQ4_NL.gguf'])
            await writeFile(path.join(folder, name), '');
        expect(await findModelFile(folder)).toBe(path.join(folder, 'M-00001-of-00002.gguf'));
        await writeFile(path.join(folder, 'Other.gguf'), '');
        await expect(findModelFile(folder)).rejects.toThrow(/several models/);
        expect(await findModelFile(path.join(folder, 'Other.gguf'))).toBe(path.join(folder, 'Other.gguf'));
        expect(getNewModelConfigName(path.join(folder, 'M-00001-of-00002.gguf'), ['M'])).toBe('M-2');
    });

    it("give Qwen3.8's engine the expert ranking, where to save it and the drafter found, unless the model "
        + 'configuration chooses others', () => {
        const prepared = { arch: 'qwen4exp', pack: 'P', drafter: 'P/mtp', expertProfile: 'E.bin' };
        const save = path.join('P', 'expert-profile.bin');
        const q = 'strata-qwen4';
        expect(getModelArgs('M.gguf', prepared, [], q)).toEqual(['--pack', 'P', '--model', 'M.gguf',
            '--expert-profile', 'E.bin', '--expert-profile-save', save, '--expert-cache', 'auto', '--mtp', 'P/mtp']);
        expect(getModelArgs('M.gguf', prepared, ['--expert-profile', 'mine.bin', '--expert-profile-save', 'mine.bin',
            '--expert-cache', '0', '--mtp', 'other'], q)).toEqual(['--pack', 'P', '--model', 'M.gguf']);
        expect(getModelArgs('M.gguf', { arch: 'qwen4exp', pack: 'P' }, [], q)).toEqual(['--pack', 'P', '--model',
            'M.gguf', '--expert-profile-save', save, '--expert-cache', 'auto']);
        expect(getModelArgs('M.gguf', { arch: 'deepseek41', pack: 'P' }, [], 'strata-ds41')).toEqual(['--pack', 'P']);
        expect(getModelArgs('M.gguf', { arch: 'nemochonk', pack: 'P' }, [], 'strata-nemochonk'))
            .toEqual(['--model', 'M.gguf']);
        expect(getModelArgs('M.gguf', { arch: 'nemochonk', pack: 'P', drafter: 'mtp.gguf' }, [], 'strata-nemochonk'))
            .toEqual(['--model', 'M.gguf', '--mtp', 'mtp.gguf']);
        expect(getModelArgs('M.gguf', { arch: 'muse-glimmer', pack: 'P' }, [], 'strata-glimmer'))
            .toEqual(['--model', 'M.gguf']);
    });

    it("find Mistral's drafter beside the model, but not another model's", async () => {
        const folder = path.join(scratch, 'mistral-drafter'), model = path.join(folder, 'M.gguf');
        await mkdir(folder);
        const header = (experts: number): GgufKv => [['general.architecture', 'nemochonk'],
            ['nemochonk.embedding_length', 32], ['nemochonk.expert_count', experts]];
        const layer = [f32Tensor('blk.4.nextn.eh_proj.weight', [32], () => 0)];
        await writeFile(model, makeGguf(header(8), [f32Tensor('blk.0.attn_norm.weight', [32], () => 0)]));
        await writeFile(path.join(folder, 'mtp-Other.gguf'), makeGguf(header(4), layer));
        expect(await findMistralDrafterFile(model)).toBeUndefined();
        await writeFile(path.join(folder, 'mtp-Z.gguf'), makeGguf(header(8), layer));
        expect(await findMistralDrafterFile(model)).toBe(path.join(folder, 'mtp-Z.gguf'));
        expect(await findAddon(model, 'nemochonk', 'drafter')).toBe(path.join(folder, 'mtp-Z.gguf'));
        expect(await findAddon(model, 'nemochonk', 'pictures')).toBeUndefined();
        await writeFile(path.join(folder, 'mmproj-BF16.gguf'), makeGguf([['general.architecture', 'clip'],
            ['clip.has_vision_encoder', true], ['clip.vision.projection_dim', 32]], []));
        expect(await findAddon(model, 'nemochonk', 'pictures')).toBe(path.join(folder, 'mmproj-BF16.gguf'));
    });

    it("find a Qwen3.8 drafter beside the model by its header, whatever its name", async () => {
        const folder = path.join(scratch, 'drafter-beside');
        await mkdir(folder);
        await writeFile(path.join(folder, 'M-00001-of-00002.gguf'),
            makeGguf([['general.architecture', 'qwen4exp']], []));
        await writeFile(path.join(scratch, 'parent-drafter.gguf'),
            makeGguf([['general.architecture', 'qwen4exp-mtp']], []));
        await writeFile(path.join(folder, 'notes.gguf'), 'not a GGUF file');
        expect(await findDrafterFile(path.join(folder, 'M-00001-of-00002.gguf'))).toBeUndefined();
        // A shared folder beside the model's serves every pack of the model; a drafter beside the model comes first
        await mkdir(path.join(scratch, 'm-shared'));
        await writeFile(path.join(scratch, 'm-shared', 'shared-drafter.gguf'),
            makeGguf([['general.architecture', 'qwen4exp-mtp']], []));
        expect(await findDrafterFile(path.join(folder, 'M-00001-of-00002.gguf')))
            .toBe(path.join(scratch, 'm-shared', 'shared-drafter.gguf'));
        // (other tests' models are in folders beside it too)
        await rm(path.join(scratch, 'm-shared'), { recursive: true });
        await writeFile(path.join(folder, 'my-drafter.gguf'),
            makeGguf([['general.architecture', 'qwen4exp-mtp']], []));
        expect(await findDrafterFile(path.join(folder, 'M-00001-of-00002.gguf')))
            .toBe(path.join(folder, 'my-drafter.gguf'));
        // The model configuration editor's add-ons say where they were found
        const single = path.join(folder, 'Single.gguf');
        await writeFile(single, makeGguf([['general.architecture', 'qwen4exp']], []));
        expect(await findAddon(single, 'qwen4exp', 'drafter')).toBe(path.join(folder, 'my-drafter.gguf'));
        expect(await findAddon(single, 'qwen4exp', 'pictures')).toBeUndefined();
        await rm(single);
        await rm(path.join(folder, 'notes.gguf'));
        expect(await findModelFile(folder)).toBe(path.join(folder, 'M-00001-of-00002.gguf'));
    });

    it('refuses drafter experts with the right byte count but the wrong dimensions', async () => {
        const file = path.join(scratch, 'wrong-drafter-shape.gguf');
        await writeFile(file, makeGguf([['general.architecture', 'qwen4exp-mtp']], [
            { name: 'mtp.layers.0.mlp.experts.gate_up_proj', type: 42, shape: [1280, 2560, 512],
                data: Buffer.alloc(0) },
            { name: 'mtp.layers.0.mlp.experts.down_proj', type: 42, shape: [640, 2560, 512],
                data: Buffer.alloc(0) },
        ]));
        await expect(buildDrafter(file, path.join(scratch, 'wrong-drafter-pack'))).rejects.toThrow(/shape/);
    });

    it('detects legacy S2 drafter folders, searches nearby for a source, and gives an actionable error', async () => {
        const root = path.join(scratch, 'legacy-s2');
        const rt = path.join(root, 'mtp', 'rt');
        await mkdir(rt, { recursive: true });
        await writeFile(path.join(rt, 'experts.bin'), Buffer.alloc(16));
        await writeFile(path.join(rt, 'dense.bin'), Buffer.alloc(16));
        // Without a source nearby, gives an actionable error listing search folders
        await expect(upgradeLegacyDrafter(rt, undefined, () => {})).rejects.toThrow(/retired legacy S2 format/);
        // prepareModel ignores a legacy --mtp folder when drafting is disabled
        const cfgFile = path.join(root, 'cfg.json');
        const off = await prepareModel({ name: 'off', file: cfgFile,
            config: { mtp: false, args: ['--mtp', rt] } });
        expect(off.config.args).toEqual(['--mtp', rt]);
        const lookaheadZero = await prepareModel({ name: 'la0', file: cfgFile,
            config: { args: ['--mtp', rt, '--lookahead', '0'] } });
        expect(lookaheadZero.config.args).toEqual(['--mtp', rt, '--lookahead', '0']);
        const envLookaheadZero = await prepareModel({ name: 'env-la0', file: cfgFile,
            config: { env: { STRATA_LOOKAHEAD: '0' }, args: ['--mtp', rt] } });
        expect(envLookaheadZero.config.args).toEqual(['--mtp', rt]);
        await expect(prepareModel({ name: 'cli-overrides-env', file: cfgFile,
            config: { env: { STRATA_LOOKAHEAD: '0' }, args: ['--mtp', rt, '--lookahead', '2'] } }))
            .rejects.toThrow(/retired legacy S2 format/);
        // Placing a drafter GGUF in the parent folder (where upstream Strata left mtp-q2_0.gguf) is discovered
        await writeFile(path.join(root, 'mtp', 'mtp-q2_0.gguf'),
            makeGguf([['general.architecture', 'qwen4exp-mtp']], []));
        await expect(upgradeLegacyDrafter(rt, undefined, () => {})).rejects.toThrow(/mtp-q2_0\.gguf.*not Q2_0/);
        // A native drafter folder (with experts.txt) is returned unchanged
        await writeFile(path.join(rt, 'experts.txt'), 'format native\n');
        expect(await upgradeLegacyDrafter(rt, undefined, () => {})).toBe(rt);
    });

    it("find the full-precision drafter's tensors in safetensors files, and name the missing ones", async () => {
        const folder = path.join(scratch, 'safetensors-drafter');
        await mkdir(folder);
        await writeFile(path.join(folder, 'model-00001-of-00002.safetensors'),
            makeSafetensors(['model.embed_tokens.weight']));
        expect(await findDrafterTensors(folder)).toBeUndefined();
        await writeFile(path.join(folder, 'model-00002-of-00002.safetensors'),
            makeSafetensors(['model.norm.weight', 'mtp.fc_hidden.weight']));
        await expect(findDrafterTensors(folder)).rejects.toThrow(/lack the drafter's mtp\.fc_embedding\.weight/);
    });

    it('refuses truncated and duplicate full-precision drafter tensors', async () => {
        const folder = path.join(scratch, 'bad-safetensors-drafter');
        await mkdir(folder);
        const file = path.join(folder, 'one.safetensors');
        const data = makeSafetensors(['mtp.fc_hidden.weight']);
        await writeFile(file, data.subarray(0, -1));
        await expect(findDrafterTensors(folder)).rejects.toThrow(/invalid shape or data range/);
        await writeFile(file, data);
        await writeFile(path.join(folder, 'two.safetensors'), data);
        await expect(findDrafterTensors(folder)).rejects.toThrow(/repeat the drafter's mtp\.fc_hidden\.weight/);
    });

    it('converts BF16 dense weights, norms and Q2_0 expert blocks into aligned GGUF tensors', async () => {
        const file = path.join(scratch, 'bf16-values.bin');
        const values = Buffer.alloc(128);
        for (let i = 0; i < 64; i++)
            values.writeUInt16LE([0xbf80, 0, 0x3f80, 0x4000][i % 4], i * 2);
        await writeFile(file, values);
        const out = path.join(scratch, 'converted-drafter.gguf');
        await makeDrafterGguf([
            { name: 'mtp.norm.weight', file, offset: 0, shape: [4] },
            { name: 'mtp.fc_hidden.weight', file, offset: 0, shape: [2, 2] },
            { name: 'mtp.layers.0.mlp.experts.down_proj', file, offset: 0, shape: [1, 1, 64] },
        ], out, () => {});
        const gguf = await readGguf(out);
        expect(gguf.metadata['general.architecture']).toBe('qwen4exp-mtp');
        expect(gguf.tensors.map(t => [t.typeName, t.shape, t.offset % 32]))
            .toEqual([['F32', [4], 0], ['BF16', [2, 2], 0], ['Q2_0', [64, 1, 1], 0]]);
        const data = await Promise.all(gguf.tensors.map(t => readFileRange(out, t.offset, t.bytes!)));
        expect([...new Float32Array(data[0].buffer)]).toEqual([-1, 0, 1, 2]);
        expect(data[1]).toEqual(values.subarray(0, 8));
        expect(data[2]).toEqual(Buffer.from([0, 0x3c, ...Array<number>(16).fill(0xe4)]));
    });

    it('removes partial GGUF output and preserves an existing file when a tensor has the wrong size', async () => {
        const out = path.join(scratch, 'failed-drafter.gguf');
        await writeFile(out, 'existing');
        await expect(writeGguf(out, {}, [{ name: 'bad', typeName: 'BF16', shape: [2],
            getData: async () => Buffer.alloc(2) }])).rejects.toThrow(/has 2 bytes, not 4/);
        expect(await readFile(out, 'utf8')).toBe('existing');
        expect(existsSync(out + '.part')).toBe(false);
    });

    it("makes a Qwen3.6 pack once and passes its files to strata-qwen4, also if strata-q36 is named, without "
        + 'saving them', async () => {
        const folder = path.join(scratch, 'qwen36');
        await mkdir(folder);
        const file = path.join(folder, 'Q36.gguf');
        // One trunk layer and an MTP block (blk.1), which the pack leaves out
        const layer = (n: number) => [f32Tensor(`blk.${n}.ffn_gate_inp.weight`, [32, 2], i => i),
            f32Tensor(`blk.${n}.attn_norm.weight`, [32], i => i),
            ...['gate', 'up', 'down'].map(role => q8Tensor(`blk.${n}.ffn_${role}_exps.weight`, [32, 2, 2], n))];
        await writeFile(file, makeGguf([['general.architecture', 'qwen35moe'], ['qwen35moe.block_count', 2],
            ['qwen35moe.nextn_predict_layers', 1], ['tokenizer.ggml.model', 'gpt2'],
            ['tokenizer.ggml.pre', 'qwen35'], ['tokenizer.ggml.tokens', ['a', 'b', 'ab']],
            ['tokenizer.ggml.merges', ['a b']], ['tokenizer.chat_template', '{{ messages }}']],
        [...layer(0), ...layer(1)]));
        const entry = { name: 'q', file: path.join(scratch, 'strata-q.json'),
            config: { model: folder, args: ['--max-context', '4096'] } };
        const steps: string[] = [];
        const prepared = await prepareModel(entry, line => steps.push(line));
        const pack = getPackFolder(file);
        expect(prepared.config).toMatchObject({ arch: 'qwen35moe', tokenizer: path.join(pack, 'tokenizer'),
            args: ['--pack', pack, '--model', file, '--expert-profile-save', path.join(pack, 'expert-profile.bin'),
                '--expert-cache', 'auto', '--max-context', '4096'] });
        expect(entry.config).toEqual({ model: folder, args: ['--max-context', '4096'] });
        expect((await Tokenizer.load(prepared.config.tokenizer!)).encode('ab', true)).toEqual([2]);
        const index = (await readFile(path.join(pack, 'index.txt'), 'utf8')).trimEnd().split('\n').slice(2);
        expect(index.map(l => l.split(' ')[0]).sort())
            .toEqual(['blk.0.attn_norm.weight', 'blk.0.ffn_gate_inp.weight']);
        expect(steps.length).toBeGreaterThan(0);
        steps.length = 0;
        await prepareModel(entry, line => steps.push(line));
        expect(steps).toEqual([]);
        expect((await prepareModel(prepared)).config.args).toEqual(prepared.config.args);
        const relative = { ...entry, config: { ...entry.config, cwd: 'qwen36', model: 'Q36.gguf' } };
        expect((await prepareModel(relative)).config.args).toEqual(prepared.config.args);
        const own = { ...entry, config: { ...entry.config, exe: 'strata-q36.exe', arch: 'qwen35moe' } };
        expect((await prepareModel(own)).config.args).toEqual(prepared.config.args);
        await rm(path.join(pack, 'tokenizer', 'vocab.json'));
        await Promise.all([prepareModel(entry, line => steps.push(line)),
            prepareModel(relative, line => steps.push(line))]);
        expect(steps.filter(line => line.startsWith('index.txt'))).toHaveLength(1);
        expect((await Tokenizer.load(prepared.config.tokenizer!)).encode('ab', true)).toEqual([2]);
    });

    it("finds a Qwen picture reader by its row width, unless the model configuration turns pictures off",
        async () => {
            const folder = path.join(scratch, 'pictures', 'IQ3_S');
            await mkdir(folder, { recursive: true });
            const model = path.join(folder, 'Q38.gguf');
            await writeFile(model, makeGguf([['general.architecture', 'qwen4exp'], ['qwen4exp.embedding_length', 64]],
                []));
            const reader = (name: string, width: number) => writeFile(path.join(scratch, 'pictures', name),
                makeGguf([['general.architecture', 'clip'], ['clip.has_vision_encoder', true],
                    ['clip.vision.projection_dim', width]], []));
            const entry = { name: 'q', file: path.join(scratch, 'strata-q.json'), config: {
                exe: 'engine/strata-qwen4', args: ['--model', model], vision: { exe: 'engine/strata-vision-hip',
                    cpu_exe: 'engine/strata-vision', gpu: true } } };
            const engines = { downloads: path.join(scratch, 'downloads'),
                gpuLibraries: path.join(scratch, 'gpu-libraries') };
            const engine = getEngineCommand(entry, scratch, engines);
            expect(await findPictureSetup(entry, engine, engines)).toEqual({ off: expect.stringMatching(/mmproj/) });
            await reader('mmproj-A-other.gguf', 32);
            await reader('mmproj-B-Q38.gguf', 64);
            const mmproj = path.join(scratch, 'pictures', 'mmproj-B-Q38.gguf');
            expect(await findPictureReaderWeights(model)).toBe(mmproj);
            expect(await findPictureSetup(entry, engine, engines)).toEqual({ readers: [
                { exe: path.join(scratch, 'engine', 'strata-vision-hip'), gpu: true, env: engine.env,
                    args: ['--mmproj', mmproj, '--model', model, '--gpu', '--max-tokens', '1024'] },
                { exe: path.join(scratch, 'engine', 'strata-vision'), gpu: false, env: engine.env,
                    args: ['--mmproj', mmproj, '--model', model, '--max-tokens', '300'] }] });
            const off = { ...entry, config: { ...entry.config, args: ['--vision', 'off'] } };
            expect(await findPictureSetup(off, engine, engines))
                .toEqual({ off: expect.stringMatching(/--vision off/) });
            const deepSeek = { ...entry, config: { arch: 'deepseek41', args: ['--pack', 'P'] } };
            expect(await findPictureSetup(deepSeek, engine, engines)).toEqual({ pack: path.join(scratch, 'P') });
        });

    it('resolves a legacy DeepSeek model directory from the engine working folder', async () => {
        const folder = await mkdtemp(path.join(scratch, 'migration-'));
        await mkdir(path.join(folder, 'pack'));
        await mkdir(path.join(folder, 'models'));
        const model = path.join(folder, 'models', 'M.gguf');
        await writeFile(model, '');
        await writeFile(path.join(folder, 'pack', 'ds4.txt'), 'model_dir models\n');
        await writeFile(path.join(folder, 'pack', 'tensors.txt'), 'file 0 M.gguf\n');
        expect(await findPackGguf({ name: 'm', file: path.join(scratch, 'strata-m.json'),
            config: { cwd: folder, args: ['--pack', 'pack'] } })).toBe(model);
    });
});

describe('buildQwen38Pack (a made-up model)', () => {
    it('rebuilds when a later shard changes, a generated tensor file is truncated or the pack is deleted', async () => {
        const folder = await mkdtemp(path.join(scratch, 'q38-cache-'));
        const file = await writeModel(folder);
        const steps: string[] = [];
        const { pack } = await preparePack(file, () => {});
        await preparePack(file, line => steps.push(line));
        expect(steps).toEqual([]);
        await appendFile(path.join(folder, 'm-00002-of-00002.gguf'), Buffer.alloc(32));
        await preparePack(file, line => steps.push(line));
        expect(steps.some(line => line.startsWith('Preparing'))).toBe(true);
        steps.length = 0;
        await writeFile(path.join(pack, 'dense.bin'), '');
        await preparePack(file, line => steps.push(line));
        expect(steps.some(line => line.startsWith('Preparing'))).toBe(true);
        expect((await readFile(path.join(pack, 'dense.bin'))).length).toBeGreaterThan(0);
        steps.length = 0;
        await rm(path.dirname(pack), { recursive: true });
        await preparePack(file, line => steps.push(line));
        expect(steps.some(line => line.startsWith('Preparing'))).toBe(true);
        expect(existsSync(path.join(pack, 'dense.bin'))).toBe(true);
    });

    it("finds the learned expert ranking, else Strataq's, for a model of its layer and expert counts only",
        async () => {
        const sizes = (layers: number, experts: number): GgufKv =>
            [['qwen4exp.block_count', layers], ['qwen4exp.expert_count', experts]];
        const flashNextFile = await writeModel(await mkdtemp(path.join(scratch, 'q38-')), GGML.F32, sizes(48, 512));
        const flashNext = await preparePack(flashNextFile, () => {});
        expect(flashNext.expertProfile).toMatch(/data[\\/]expert-profile\.bin$/);
        // ISTA-DASLab's Coder, whose files are named like the original's, has a ranking of its own
        const coderFile = await writeModel(await mkdtemp(path.join(scratch, 'q38-')), GGML.F32, sizes(48, 256));
        expect((await preparePack(coderFile, () => {})).expertProfile).toMatch(/data[\\/]expert-profile-coder\.bin$/);
        const qwen4File = await writeModel(await mkdtemp(path.join(scratch, 'q4-')), GGML.F32, sizes(40, 256));
        expect((await preparePack(qwen4File, () => {})).expertProfile).toMatch(/data[\\/]expert-profile-qwen4\.bin$/);
        // (not for Qwen3.6-35B-A3B, which has as many layers and experts)
        const qwen36File = path.join(await mkdtemp(path.join(scratch, 'q36-')), 'q36.gguf');
        await writeFile(qwen36File, makeGguf([['general.architecture', 'qwen35moe'], ['qwen35moe.block_count', 40],
            ['qwen35moe.expert_count', 256], ['tokenizer.ggml.model', 'gpt2'], ['tokenizer.ggml.pre', 'qwen35'],
            ['tokenizer.ggml.tokens', ['a', 'b']], ['tokenizer.ggml.merges', []]],
        [f32Tensor('blk.0.ffn_gate_inp.weight', [32, 2], i => i),
            ...['gate', 'up', 'down'].map(role => q8Tensor(`blk.0.ffn_${role}_exps.weight`, [32, 2, 2], 0))]));
        expect((await preparePack(qwen36File, () => {})).expertProfile).toBeUndefined();
        const otherFile = await writeModel(await mkdtemp(path.join(scratch, 'q38-')), GGML.F32, sizes(40, 128));
        const other = await preparePack(otherFile, () => {});
        expect(other.expertProfile).toBeUndefined();

        // the ranking the engine learned in the pack comes first, if it is for the model's counts
        await writeFile(path.join(flashNext.pack, 'expert-profile.bin'), makeProfileHeader(40, 128));
        expect((await preparePack(flashNextFile, () => {})).expertProfile).toMatch(/data[\\/]expert-profile\.bin$/);
        const learned = path.join(other.pack, 'expert-profile.bin');
        const invalid = makeProfileHeader(40, 128);
        invalid.write('oops');
        await writeFile(learned, invalid);
        expect((await preparePack(otherFile, () => {})).expertProfile).toBeUndefined();
        invalid.write('STRP');
        invalid.writeUInt32LE(2, 4);
        await writeFile(learned, invalid);
        expect((await preparePack(otherFile, () => {})).expertProfile).toBeUndefined();
        await writeFile(learned, makeProfileHeader(40, 128));
        expect((await preparePack(otherFile, () => {})).expertProfile).toBe(learned);
        // and survives the pack being made again
        await appendFile(path.join(path.dirname(otherFile), 'm-00002-of-00002.gguf'), Buffer.alloc(32));
        const steps: string[] = [];
        expect((await preparePack(otherFile, line => steps.push(line))).expertProfile).toBe(learned);
        expect(steps.some(line => line.startsWith('Preparing'))).toBe(true);
        expect(await readFile(learned)).toEqual(makeProfileHeader(40, 128));
        // even if the process that made it ended after moving the old pack aside (no process can have this number)
        await rename(other.pack, `${other.pack}.old-4294967295`);
        await appendFile(path.join(path.dirname(otherFile), 'm-00002-of-00002.gguf'), Buffer.alloc(32));
        await preparePack(otherFile, () => {});
        expect(await readFile(learned)).toEqual(makeProfileHeader(40, 128));
        expect(await readdir(path.dirname(other.pack))).toEqual([path.basename(other.pack)]);
        // A learned profile can grow independently of the generated pack files.
        await appendFile(learned, Buffer.alloc(32));
        steps.length = 0;
        await preparePack(otherFile, line => steps.push(line));
        expect(steps).toEqual([]);
        const manifest = JSON.parse(await readFile(path.join(other.pack, 'strataq-source.json'), 'utf8')) as {
            outputs: { file: string }[];
        };
        expect(manifest.outputs.some(output => output.file === 'dense.bin')).toBe(true);
        expect(manifest.outputs.some(output => output.file.includes('expert-profile'))).toBe(false);
    });

    it("is shared by Strataq's checkouts, unless their drafting vocabularies differ", async () => {
        const file = await writeModel(await mkdtemp(path.join(scratch, 'q38-shared-')));
        await writeFile(path.join(path.dirname(file), 'drafter.gguf'),
            makeGguf([['general.architecture', 'qwen4exp-mtp']], []));
        // (a real drafter is too large for a test)
        vi.mocked(buildDrafter).mockImplementation(async (_, out) => {
            await mkdir(out);
            await writeFile(path.join(out, 'dense.bin'), 'x');
        });
        const steps: string[] = [];
        const prepareFrom = async (name: string, vocab: string) => {
            steps.length = 0;
            checkout.folder = path.join(scratch, name);
            await mkdir(path.join(checkout.folder, 'data'), { recursive: true });
            await writeFile(path.join(checkout.folder, 'data', 'draft_vocab.bin'), vocab);
            await preparePack(file, line => steps.push(line));
        };
        try {
            await prepareFrom('checkout-1', 'vocab');
            expect(steps.some(line => line.startsWith('Preparing'))).toBe(true);
            expect(buildDrafter).toHaveBeenCalled();
            await prepareFrom('checkout-2', 'vocab');
            expect(steps).toEqual([]);
            await prepareFrom('checkout-2', 'other');
            expect(steps.some(line => line.startsWith('Preparing'))).toBe(true);
        } finally {
            checkout.folder = undefined;
            vi.mocked(buildDrafter).mockReset();
        }
    });

    it('keeps the old pack when making the new one fails or a file in the old one is open', async () => {
        const folder = await mkdtemp(path.join(scratch, 'q38-keep-'));
        const file = await writeModel(folder);
        const { pack } = await preparePack(file, () => {});
        const dense = await readFile(path.join(pack, 'dense.bin'));
        // Left by a process that has ended, whose number no process can have
        await mkdir(`${pack}.new-4294967295`);
        await appendFile(path.join(folder, 'm-00002-of-00002.gguf'), Buffer.alloc(32));
        await expect(preparePack(file, () => {
            throw new Error('stopped');
        })).rejects.toThrow('stopped');
        expect(await readFile(path.join(pack, 'dense.bin'))).toEqual(dense);

        const reader = await open(path.join(pack, 'dense.bin'));
        try {
            const update = preparePack(file, () => {});
            if (process.platform === 'win32')   // elsewhere an open file can be replaced
                await expect(update).rejects.toThrow(/another Strataq has the model loaded/);
            else
                await update;
        } finally {
            await reader.close();
        }
        expect(await readFile(path.join(pack, 'dense.bin'))).toEqual(dense);
        await preparePack(file, () => {});
        expect(await readdir(path.dirname(pack))).toEqual([path.basename(pack)]);
    });

    /** Gets the start of an expert ranking file for `layers` layers of `experts` experts: "STRP", then the version,
     *  the layer count and the expert count as 32-bit integers. */
    function makeProfileHeader(layers: number, experts: number) {
        const header = Buffer.alloc(16);
        header.write('STRP');
        [1, layers, experts].forEach((value, i) => header.writeUInt32LE(value, 4 + 4 * i));
        return header;
    }

    /** A Qwen3.8-like model of two layers in two files: layer 1's down experts are in the second file. `metadata` is
     *  added to the first file's. */
    async function writeModel(folder: string, ssmBetaType = GGML.F32, metadata: GgufKv = []) {
        const tokenizer: GgufKv = [['tokenizer.ggml.model', 'gpt2'], ['tokenizer.ggml.tokens', ['a', 'b']],
            ['tokenizer.ggml.merges', ['a b']], ['tokenizer.ggml.token_type', [1, 1]],
            ['tokenizer.chat_template', 'x']];
        const experts = (layer: number, role: string) =>
            q8Tensor(`blk.${layer}.ffn_${role}_exps.weight`, [32, 2, 2], layer * 10 + role.length);
        const shard1: TestTensor[] = [
            q8Tensor('token_embd.weight', [32, 4], 1),
            f32Tensor('output_norm.weight', [32], i => i / 3),
            // routers: BF16 values stored as F32, converted exactly
            f32Tensor('blk.0.ffn_gate_inp.weight', [32, 2], i => i - 20),
            f32Tensor('blk.1.ffn_gate_inp.weight', [32, 2], i => i / 4),
            { name: 'blk.0.attn_q_norm.weight', type: GGML.F16, shape: [32],
                data: Buffer.from(new Float16Array(32).map((_, i) => i / 8).buffer) },
            f32Tensor('blk.0.ssm_alpha.weight', [32], i => 1 + i / 1000),
            ssmBetaType === GGML.F32 ? f32Tensor('blk.0.ssm_beta.weight', [32], i => i)
                : { name: 'blk.0.ssm_beta.weight', type: ssmBetaType, shape: [32], data: Buffer.alloc(18) },
            q8Tensor('blk.0.hc_attn_down.weight', [32, 1], 7),
            f32Tensor('blk.1.ple_conv1d.weight', [32], i => i / 7),
            experts(0, 'gate'), experts(0, 'up'), experts(0, 'down'), experts(1, 'gate'), experts(1, 'up'),
        ];
        const split = (no: number): GgufKv => [['split.no', no], ['split.count', 2], ['split.tensors.count', 15]];
        await writeFile(path.join(folder, 'm-00001-of-00002.gguf'),
            makeGguf([['general.architecture', 'qwen4exp'], ...tokenizer, ...split(0), ...metadata], shard1));
        await writeFile(path.join(folder, 'm-00002-of-00002.gguf'), makeGguf(split(1), [experts(1, 'down')]));
        return path.join(folder, 'm-00001-of-00002.gguf');
    }

    it('writes the index, the expert table, the converted tensors and the tokenizer', async () => {
        const folder = await mkdtemp(path.join(scratch, 'q38-'));
        const out = path.join(folder, 'pack');
        await buildQwen38Pack(await writeModel(folder), out, () => {});
        expect((await readdir(out)).sort()).toEqual(['compat-bf16.json', 'conversions.json', 'dense.bin',
            'index.txt', 'native_experts.txt', 'tokenizer']);
        const first = await readGguf(path.join(folder, 'm-00001-of-00002.gguf'));
        const second = await readGguf(path.join(folder, 'm-00002-of-00002.gguf'));
        const offset = (g: typeof first, name: string) => g.tensors.find(t => t.name === name)!.offset;
        const [table, ...lines] = (await readFile(path.join(out, 'native_experts.txt'), 'utf8')).trimEnd().split('\n');
        expect(table).toMatch(/^# strata native experts v4: .*\(n_expert 2, total 816;/);
        // Q8_0 is ggml type 8; a blob is gate + up + down of one expert (2 rows of one 34-byte block each)
        expect(lines).toEqual([
            `0 8 8 0 204 ${['gate', 'up', 'down'].map(r => offset(first, `blk.0.ffn_${r}_exps.weight`)).join(' ')}`,
            `1 8 8 408 204 ${offset(first, 'blk.1.ffn_gate_exps.weight')} `
                + `${offset(first, 'blk.1.ffn_up_exps.weight')} ${offset(second, 'blk.1.ffn_down_exps.weight')} `
                + ',,m-00002-of-00002.gguf',
        ]);
        const index = (await readFile(path.join(out, 'index.txt'), 'utf8')).trimEnd().split('\n');
        expect(index[0]).toMatch(/^# strata pack index v3 -- generated by .* from m-00001-of-00002\.gguf$/);
        const rows = new Map(index.slice(2).map(l => [l.split(' ')[0], l.split(' ').slice(1, 12).join(' ')]));
        expect(Object.fromEntries(rows)).toEqual({
            'token_embd.weight': '0 0 0 0 0 0 32 4 8 0 32',
            'output_norm.weight': '0 2 0 128 0 128 32 0 0 0 1',
            'blk.0.ffn_gate_inp.weight': '0 4 128 128 128 128 32 2 0 0 1',
            'blk.1.ffn_gate_inp.weight': '0 4 256 128 256 128 32 2 0 0 1',
            'blk.0.attn_q_norm.weight': '0 2 384 128 384 128 32 0 0 0 1',
            'blk.0.ssm_alpha.weight': '0 4 512 64 512 64 32 0 0 0 1',
            'blk.0.ssm_beta.weight': '0 4 576 64 576 64 32 0 0 0 1',
            'blk.0.hc_attn_down.weight': '0 4 640 64 640 64 32 1 0 0 1',
            'blk.1.ple_conv1d.weight': '0 3 704 128 704 64 32 0 0 0 1',
        });
        expect(index[1]).toBe(`# align 64 pool 768 tensors ${rows.size}`);
        const dense = await readFile(path.join(out, 'dense.bin'));
        const bf16 = (at: number) => new Float32Array(new Uint32Array([dense.readUInt16LE(at) << 16]).buffer)[0];
        expect([128, 130, 132].map(bf16)).toEqual([-20, -19, -18]);
        const conversions = JSON.parse(await readFile(path.join(out, 'conversions.json'), 'utf8'));
        expect(conversions.compat_bf16).toBe(true);
        expect(conversions.source_shards.map((s: { name: string }) => s.name))
            .toEqual(['m-00001-of-00002.gguf', 'm-00002-of-00002.gguf']);
        expect(conversions.tensors.map((r: Record<string, unknown>) => [r.name, r.dst_type, r.exact, r.method]))
            .toEqual([
                ['blk.0.ffn_gate_inp.weight', 'BF16', true, "f32->bf16: the values are BF16's (low 16 bits zero)"],
                ['blk.1.ffn_gate_inp.weight', 'BF16', true, "f32->bf16: the values are BF16's (low 16 bits zero)"],
                ['blk.0.attn_q_norm.weight', 'F32', true, 'f16->f32 widening'],
                ['blk.0.ssm_alpha.weight', 'BF16', false, 'f32->bf16 round-to-nearest-even (--compat-bf16)'],
                ['blk.0.ssm_beta.weight', 'BF16', true, "f32->bf16: the values are BF16's (low 16 bits zero)"],
                ['blk.0.hc_attn_down.weight', 'BF16', false,
                    'dequantize->bf16 round-to-nearest-even (--compat-bf16)'],
                ['blk.1.ple_conv1d.weight', 'F16', false,
                    'f32->f16 by the loader (index kind 3, round-to-nearest-even)'],
            ]);
        expect((await Tokenizer.load(path.join(out, 'tokenizer'))).encode('a')).toEqual([0]);
    });

    it("reads Qwen4's merged tensors as their parts, and leaves its MTP block out of the pack", async () => {
        const folder = await mkdtemp(path.join(scratch, 'q4-'));
        const file = path.join(folder, 'q4.gguf');
        const experts = (layer: number) => ['gate', 'up', 'down'].map(role =>
            q8Tensor(`blk.${layer}.ffn_${role}_exps.weight`, [32, 2, 2], layer));
        // Second parts: 2 gate rows (ssm.inner_size), 1 alpha row (ssm.time_step_rank), 1 inject row
        const merged = [q8Tensor('blk.0.attn_qkv_gate.weight', [32, 5], 1),
            q8Tensor('blk.0.ssm_beta_alpha.weight', [32, 2], 2),
            q8Tensor('blk.0.hc_attn_down_inject.weight', [32, 3], 3)];
        await writeFile(file, makeGguf([['general.architecture', 'qwen4exp'], ['qwen4exp.block_count', 2],
            ['qwen4exp.nextn_predict_layers', 1], ['qwen4exp.ssm.inner_size', 2], ['qwen4exp.ssm.time_step_rank', 1],
            ['qwen4exp.hyper_connection.count', 1], ['tokenizer.ggml.model', 'gpt2'],
            ['tokenizer.ggml.pre', 'qwen4'], ['tokenizer.ggml.tokens', ['a', 'b']], ['tokenizer.ggml.merges', ['a b']]],
        [...merged, f32Tensor('blk.0.ffn_gate_inp.weight', [32, 2], i => i), ...experts(0),
            f32Tensor('blk.1.ffn_gate_inp.weight', [32, 2], i => i), q8Tensor('blk.1.hc_ffn_down_inject.weight',
                [32, 3], 4), ...experts(1)]));
        const [model, header] = await Promise.all([readGgufModel(file), readGguf(file)]);
        const at = (name: string) => header.tensors.find(t => t.name === name)!.offset;
        const parts = (names: string[]) => names.map(n => model.tensors.get(n)!)
            .map(t => [t.name, t.typeName, t.shape, t.offset, t.bytes]);
        expect(parts(['blk.0.attn_qkv.weight', 'blk.0.attn_gate.weight', 'blk.0.ssm_beta.weight',
            'blk.0.ssm_alpha.weight', 'blk.0.hc_attn_down.weight', 'blk.0.hc_attn_inject.weight'])).toEqual([
            ['blk.0.attn_qkv.weight', 'Q8_0', [32, 3], at('blk.0.attn_qkv_gate.weight'), 102],
            ['blk.0.attn_gate.weight', 'Q8_0', [32, 2], at('blk.0.attn_qkv_gate.weight') + 102, 68],
            ['blk.0.ssm_beta.weight', 'Q8_0', [32, 1], at('blk.0.ssm_beta_alpha.weight'), 34],
            ['blk.0.ssm_alpha.weight', 'Q8_0', [32, 1], at('blk.0.ssm_beta_alpha.weight') + 34, 34],
            ['blk.0.hc_attn_down.weight', 'Q8_0', [32, 2], at('blk.0.hc_attn_down_inject.weight'), 68],
            ['blk.0.hc_attn_inject.weight', 'Q8_0', [32, 1], at('blk.0.hc_attn_down_inject.weight') + 68, 34]]);
        expect(model.tensors.has('blk.0.attn_qkv_gate.weight')).toBe(false);
        expect(parts(['blk.1.hc_ffn_down.weight', 'blk.1.hc_ffn_inject.weight'])).toEqual([
            ['blk.1.hc_ffn_down.weight', 'Q8_0', [32, 2], at('blk.1.hc_ffn_down_inject.weight'), 68],
            ['blk.1.hc_ffn_inject.weight', 'Q8_0', [32, 1], at('blk.1.hc_ffn_down_inject.weight') + 68, 34]]);

        const out = path.join(folder, 'pack');
        await buildQwen38Pack(file, out, () => {});
        const [, ...layers] = (await readFile(path.join(out, 'native_experts.txt'), 'utf8')).trimEnd().split('\n');
        expect(layers.map(l => l.split(' ')[0])).toEqual(['0']);
        const index = (await readFile(path.join(out, 'index.txt'), 'utf8')).trimEnd().split('\n').slice(2);
        expect(index.map(l => l.split(' ')[0]).sort()).toEqual(['blk.0.attn_gate.weight', 'blk.0.attn_qkv.weight',
            'blk.0.ffn_gate_inp.weight', 'blk.0.hc_attn_down.weight', 'blk.0.hc_attn_inject.weight',
            'blk.0.ssm_alpha.weight', 'blk.0.ssm_beta.weight']);
        // Each converted part is made from its own rows of the merged tensor
        const conversions = JSON.parse(await readFile(path.join(out, 'conversions.json'), 'utf8'));
        const alpha = conversions.tensors.find((r: { name: string }) => r.name === 'blk.0.ssm_alpha.weight');
        expect(alpha.source_sha256).toBe(createHash('sha256').update(merged[1].data.subarray(34)).digest('hex'));
        expect((await Tokenizer.load(path.join(out, 'tokenizer'))).encode('ba')).toEqual([1, 0]);
    });

    it("widens Qwen3.6's plain-residual norms to the F32 the engine reads", async () => {
        const folder = await mkdtemp(path.join(scratch, 'q36-'));
        const file = path.join(folder, 'q36.gguf');
        const f16Tensor = (name: string) => ({ name, type: GGML.F16, shape: [32],
            data: Buffer.from(new Float16Array(32).map((_, i) => i / 8).buffer) });
        const experts = ['gate', 'up', 'down'].map(role => q8Tensor(`blk.0.ffn_${role}_exps.weight`, [32, 2, 2], 1));
        await writeFile(file, makeGguf([['general.architecture', 'qwen35moe'], ['qwen35moe.block_count', 1],
            ['tokenizer.ggml.model', 'gpt2'], ['tokenizer.ggml.tokens', ['a', 'b']], ['tokenizer.ggml.merges', ['a b']]],
        [f16Tensor('output_norm.weight'), f16Tensor('blk.0.attn_norm.weight'),
            f16Tensor('blk.0.post_attention_norm.weight'), f32Tensor('blk.0.ffn_gate_inp.weight', [32, 2], i => i),
            ...experts]));
        const out = path.join(folder, 'pack');
        await buildQwen38Pack(file, out, () => {});
        const conversions = JSON.parse(await readFile(path.join(out, 'conversions.json'), 'utf8'));
        expect(conversions.tensors.filter((r: { name: string }) => r.name.includes('norm'))
            .map((r: Record<string, unknown>) => [r.name, r.dst_type, r.exact])).toEqual([
            ['output_norm.weight', 'F32', true], ['blk.0.attn_norm.weight', 'F32', true],
            ['blk.0.post_attention_norm.weight', 'F32', true]]);
    });

    it("makes Qwen4's drafter from the MTP block in its GGUF", async () => {
        const folder = await mkdtemp(path.join(scratch, 'q4-mtp-'));
        const file = path.join(folder, 'q4.gguf'), out = path.join(folder, 'mtp');
        const { dense, experts } = makeMtpBlock(1, HC_MTP_BLOCK), norm = dense[1];
        const blocks = (n: number): GgufKv => [['general.architecture', 'qwen4exp'], ['qwen4exp.block_count', 2],
            ['qwen4exp.nextn_predict_layers', n]];
        await writeFile(file, makeGguf(blocks(1), [...dense, ...experts]));
        expect(await hasInFileDrafter(file)).toBe(true);
        await buildInFileDrafter(file, out, () => {});

        expect(await readFile(path.join(out, 'experts.txt'), 'utf8'))
            .toBe('format native\ngu_type 8\nd_type 8\nn_expert 2\nn_embd 32\nn_ff 2\nblob_bytes 204\n');
        // each expert's gate, up and down rows (2 Q8_0 rows of 34 bytes each)
        const expert = (e: number) => experts.map(t => t.data.subarray(e * 68, (e + 1) * 68));
        expect(await readFile(path.join(out, 'experts.bin'))).toEqual(Buffer.concat([...expert(0), ...expert(1)]));
        const lines = (await readFile(path.join(out, 'dense.txt'), 'utf8')).trimEnd().split('\n')
            .map(l => l.split(' '));
        expect(lines).toHaveLength(26);
        expect(Object.fromEntries(lines.map(([name, kind, rows, cols]) => [name, `${kind} ${rows} ${cols}`])))
            .toMatchObject({ 'fc_embedding.weight': 'q8_0 2 32', 'fc_hidden.weight': 'q8_0 2 32',
                'pre_fc_norm_embedding.weight': 'f32 1 32', 'self_attn.o_proj.weight': 'q8_0 2 32',
                'attn_hyper_connection.block_inject_weight.weight': 'bf16 2 32',
                'mlp.shared_expert_gate.weight': 'bf16 1 32' });
        const bin = await readFile(path.join(out, 'dense.bin'));
        const read = (name: string, type: string) => {
            const [, , , , offset, bytes] = lines.find(l => l[0] === name)!;
            return [...decodeValues(bin.subarray(Number(offset), Number(offset) + Number(bytes)), type)];
        };
        // eh_proj's rows are [embedding columns | hidden columns]; Q8_0 rounds each to within 0.5 here
        for (const [name, first] of [['fc_embedding.weight', 0], ['fc_hidden.weight', 32]] as const)
            expect(read(name, 'Q8_0').every((v, i) => Math.abs(v - ((i >> 5) * 64 + first + i % 32)) < 0.5)).toBe(true);
        expect(read('pre_fc_norm_embedding.weight', 'F32')).toEqual([...new Float32Array(norm.data.buffer)]);

        for (const [index, shape] of [[1, [32, 4, 1]], [2, [1, 64, 2]]] as const) {
            const invalid = experts.map((t, i) => i === index ? { ...t, shape: [...shape] } : t);
            await writeFile(file, makeGguf(blocks(1), [...dense, ...invalid]));
            expect(await hasInFileDrafter(file)).toBe(false);
        }
        const invalidProjection = f32Tensor('blk.1.nextn.eh_proj.weight', [62, 2], i => i);
        await writeFile(file, makeGguf(blocks(1), [invalidProjection, ...dense.slice(1), ...experts]));
        expect(await hasInFileDrafter(file)).toBe(false);

        await writeFile(file, makeGguf(blocks(0), [...dense, ...experts]));
        expect(await hasInFileDrafter(file)).toBe(false);
    });

    it("makes Qwen3.6's drafter from its plain MTP block, and passes it to strata-qwen4", async () => {
        const folder = await mkdtemp(path.join(scratch, 'q36-mtp-'));
        const file = path.join(folder, 'q36.gguf');
        const { dense, experts } = makeMtpBlock(1, PLAIN_MTP_BLOCK);
        await writeFile(file, makeGguf([['general.architecture', 'qwen35moe'], ['qwen35moe.block_count', 2],
            ['qwen35moe.nextn_predict_layers', 1], ['tokenizer.ggml.model', 'gpt2'], ['tokenizer.ggml.pre', 'qwen35'],
            ['tokenizer.ggml.tokens', ['a', 'b']], ['tokenizer.ggml.merges', []]],
        [f32Tensor('blk.0.ffn_gate_inp.weight', [32, 2], i => i),
            ...['gate', 'up', 'down'].map(role => q8Tensor(`blk.0.ffn_${role}_exps.weight`, [32, 2, 2], 0)),
            ...dense, ...experts]));
        const prepared = await preparePack(file, () => {});
        const out = path.join(prepared.pack, 'mtp');
        expect(prepared.drafter).toBe(out);
        expect(getModelArgs(file, prepared, [], 'strata-qwen4')).toContain(out);

        const names = (await readFile(path.join(out, 'dense.txt'), 'utf8')).trimEnd().split('\n')
            .map(l => l.split(' ').slice(0, 2).join(' '));
        expect(names).toHaveLength(18);
        expect(names).toEqual(expect.arrayContaining(['fc_embedding.weight q8_0', 'fc_hidden.weight q8_0',
            'input_layernorm.weight f32', 'post_attention_layernorm.weight f32', 'norm.weight f32']));
        expect(names.some(n => n.includes('hyper_connection'))).toBe(false);
        // a block that lacks one of the plain norms makes no drafter
        await writeFile(file, makeGguf([['general.architecture', 'qwen35moe'], ['qwen35moe.block_count', 2],
            ['qwen35moe.nextn_predict_layers', 1]], dense.filter(t => !t.name.includes('shared_head')).concat(experts)));
        expect(await hasInFileDrafter(file)).toBe(false);
    });

    it('refuses a merged tensor whose parts the metadata does not give', async () => {
        const file = path.join(await mkdtemp(path.join(scratch, 'q4-')), 'q4.gguf');
        await writeFile(file, makeGguf([['general.architecture', 'qwen4exp']],
            [q8Tensor('blk.0.ssm_beta_alpha.weight', [32, 2], 2)]));
        await expect(readGgufModel(file)).rejects.toThrow(/cannot be split .* qwen4exp\.ssm\.time_step_rank/);
    });

    it('converts a tensor the engine reads as a float from a quantized type that decodeValues decodes', async () => {
        const folder = await mkdtemp(path.join(scratch, 'q38-'));
        const out = path.join(folder, 'pack');
        const steps: string[] = [];
        const clock = vi.spyOn(Date, 'now').mockReturnValue(5000);
        try {
            await buildQwen38Pack(await writeModel(folder, GGML.IQ4_NL), out, line => steps.push(line));
        } finally {
            clock.mockRestore();
        }
        const conversions = JSON.parse(await readFile(path.join(out, 'conversions.json'), 'utf8'));
        expect(conversions.tensors.find((r: Record<string, unknown>) => r.name === 'blk.0.ssm_beta.weight'))
            .toMatchObject({ src_type: 'IQ4_NL', dst_type: 'BF16' });
        // At a fixed time only the first tensor and completion should produce progress.
        expect(steps.filter(line => line.startsWith(PREPARING_MODEL))).toHaveLength(2);
        expect(steps.filter(line => line.startsWith(PREPARING_MODEL)).at(-1))
            .toBe('Preparing the model for the engine (first load only): 0.0 of 0.0 GB');
    });

    it('refuses, before making a pack, a model whose engine cannot run the types of its experts', async () => {
        const folder = await mkdtemp(path.join(scratch, 'q36-types-'));
        const file = path.join(folder, 'm.gguf');
        // Qwen3.6's engine takes Q8_0 gate/up but no MXFP8 down (STRATA_D_FMTS); MXFP8 blocks are 32 values in 33 bytes
        await writeFile(file, makeGguf([['general.architecture', 'qwen35moe'], ['qwen35moe.block_count', 1]], [
            q8Tensor('blk.0.ffn_gate_exps.weight', [256, 2, 2], 1),
            q8Tensor('blk.0.ffn_up_exps.weight', [256, 2, 2], 2),
            { name: 'blk.0.ffn_down_exps.weight', type: GGML.MXFP8, shape: [256, 2, 2], data: Buffer.alloc(4 * 8 * 33) },
        ]));
        const error = await preparePack(file, () => {}).catch((e: unknown) => e);
        expect(error).toBeInstanceOf(ProblemError);
        expect(error).toMatchObject({ unsupportedTypes: ['MXFP8'], message: expect.stringContaining('as MXFP8,') });
        expect(existsSync(getPackFolder(file))).toBe(false);
    });

    it('refuses, before writing, a tensor it would have to dequantize from another type', async () => {
        const folder = await mkdtemp(path.join(scratch, 'q38-'));
        const out = path.join(folder, 'pack');
        await expect(buildQwen38Pack(await writeModel(folder, GGML.Q4_0), out, () => {}))
            .rejects.toThrow(/\(blk\.\*\.ssm_beta\.weight\) is Q4_0; the engine reads it as BF16/);
        expect(existsSync(path.join(out, 'index.txt'))).toBe(false);
    });

    it('names the tensors it cannot convert by type and name pattern, and says what to do', () => {
        const file: GgufFile = { path: 'm.gguf', size: 0, metadata: { 'general.architecture': 'qwen4exp' },
            floatKeys: new Set(), tensors: [], dataStart: 0 };
        const tensors = [...[0, 1].flatMap(layer => [`blk.${layer}.hc_attn_up.weight`, `blk.${layer}.hc_ffn_up.weight`]
            .map(name => [name, 'Q4_0'])), ['blk.0.attn_q_norm.weight', 'IQ2_XXS'], ['blk.0.attn_q.weight', 'Q4_0']]
            .map(([name, typeName]) => ({ name, typeName, typeId: 0, shape: [256], offset: 0, bytes: 0, file }));
        expect(() => checkTensorTypes({ files: [file], tensors: new Map(tensors.map(t => [t.name, t])) }))
            .toThrow('Strataq checked this model file and cannot prepare it for its engine: some of its tensors are '
                + 'stored in a type that Strataq cannot convert to the form the engine reads them in.\n'
                + '- 4 tensors (blk.*.hc_attn_up.weight, blk.*.hc_ffn_up.weight) are Q4_0; the engine reads them as '
                + 'BF16.\n'
                + '- 1 tensor (blk.*.attn_q_norm.weight) is IQ2_XXS; the engine reads it as F32.\n'
                + 'Strataq converts F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL tensors. Choose another pack '
                + '(quantization) of this model on the Get models page.');
    });
});

/** Packs the Python tools made on the developer's computer, and the files they were made from. */
const REAL = {
    qwen38Model: 'C:/AI-models/Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf',
    qwen38Pack: 'C:/AI-models/Strata-data/packs/iq3_s',
    deepSeekModel: 'C:/AI-models/DeepSeek-V4.1-Flash/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf',
    deepSeekPack: 'C:/AI-models/Strata-data/packs/deepseek-v4.1-flash-ist-das-2.00bpw',
    qwen36Model: 'C:/AI-models/Strata-data/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf',
};
const TOKENIZER_FILES = ['vocab.json', 'merges.txt', 'token_type.json', 'tokenizer.json', 'chat_template.jinja']
    .map(n => `tokenizer/${n}`);

describe('packs as the Python tools made them', () => {
    it.skipIf(!existsSync(REAL.qwen38Pack) || !existsSync(REAL.qwen38Model))('Qwen3.8 IQ3_S', async () => {
        const out = path.join(scratch, 'iq3_s');
        await buildQwen38Pack(REAL.qwen38Model, out, () => {});
        expect(await hashFile(path.join(out, 'dense.bin')))
            .toBe(await hashFile(path.join(REAL.qwen38Pack, 'dense.bin')));
        await expectSameText(out, REAL.qwen38Pack, ['index.txt', 'native_experts.txt', 'conversions.json',
            ...TOKENIZER_FILES]);
    }, 300_000);

    const hasDeepSeek = existsSync(REAL.deepSeekPack) && existsSync(REAL.deepSeekModel);
    it.skipIf(!hasDeepSeek)('DeepSeek ISTA-DAS 2.00', async () => {
        const out = path.join(scratch, 'deepseek');
        await buildDeepSeekPack(await findDeepSeekFiles(REAL.deepSeekModel), out, () => {});
        expect(await hashFile(path.join(out, 'engram.bin')))
            .toBe(await hashFile(path.join(REAL.deepSeekPack, 'engram.bin')));
        await expectSameText(out, REAL.deepSeekPack, ['ds4.txt', 'tensors.txt', ...TOKENIZER_FILES]);
    }, 300_000);

    it.skipIf(!existsSync(REAL.qwen36Model))("Qwen3.6's tokenizer", async () => {
        const folder = path.join(scratch, 'qwen36-tokenizer');
        await writeTokenizer((await readGguf(REAL.qwen36Model)).metadata, folder);
        const tok = await Tokenizer.load(folder);
        expect(tok.encode('<|im_start|>user\nHello, world!<|im_end|>', true))
            .toEqual([248045, 846, 198, 9419, 11, 1814, 0, 248046]);
    }, 60_000);
});

/** Expects each of `names` to hold the same text in `folder` as in the Python-made `reference`, apart from line
 *  ends (Python wrote CRLF on Windows) and the tool's name. */
async function expectSameText(folder: string, reference: string, names: string[]) {
    for (const name of names) {
        const ours = await readFile(path.join(folder, name), 'utf8');
        const theirs = (await readFile(path.join(reference, name), 'utf8')).replaceAll('\r\n', '\n')
            .replaceAll('tools/iq_pack.py', 'app/src/packs/qwen38-pack.ts');
        expect(ours === theirs, name).toBe(true);
    }
}

/** Gets the SHA-256 of a file, read a piece at a time. */
async function hashFile(file: string) {
    const hash = createHash('sha256');
    for await (const piece of createReadStream(file))
        hash.update(piece);
    return hash.digest('hex');
}

/** Metadata of a test GGUF file, in order. */
type GgufKv = [string, string | number | boolean | string[] | number[]][];

/** A tensor of a test GGUF file. */
interface TestTensor {
    name: string;
    type: number;
    /** Dimensions, innermost first. */
    shape: number[];
    data: Buffer;
}

/** The ggml type ids the tests use. */
const GGML = { F32: 0, F16: 1, Q4_0: 2, Q8_0: 8, IQ4_NL: 20, MXFP8: 43 };

/** Makes an F32 tensor whose value `i` is `value(i)`. */
function f32Tensor(name: string, shape: number[], value: (i: number) => number): TestTensor {
    const count = shape.reduce((a, b) => a * b, 1);
    const values = Float32Array.from({ length: count }, (_, i) => value(i));
    return { name, type: GGML.F32, shape, data: Buffer.from(values.buffer) };
}

/** Makes a Q8_0 tensor of blocks with scale 1/3 (as F16) and values counting from `seed`. */
function q8Tensor(name: string, shape: number[], seed: number): TestTensor {
    const blocks = shape.reduce((a, b) => a * b, 1) / 32;
    const data = Buffer.alloc(blocks * 34);
    for (let b = 0; b < blocks; b++) {
        data.writeUInt16LE(0x3555, b * 34);
        for (let i = 0; i < 32; i++)
            data.writeInt8(((seed + b * 32 + i) % 200) - 100, b * 34 + 2 + i);
    }
    return { name, type: GGML.Q8_0, shape, data };
}

/** The norms and matrices of an MTP block's residual, without `blk.N.`: Qwen4's hyper-connections or Qwen3.6's plain
 *  norms. */
const HC_MTP_BLOCK = { norms: ['nextn.hc_head_norm', 'hc_attn_norm', 'hc_ffn_norm'],
    matrices: ['nextn.hc_head_down', 'nextn.hc_head_up', 'hc_attn_down', 'hc_attn_up', 'hc_attn_inject', 'hc_ffn_down',
        'hc_ffn_up', 'hc_ffn_inject'] };
const PLAIN_MTP_BLOCK = { norms: ['attn_norm', 'post_attention_norm', 'nextn.shared_head_norm'], matrices: [] };

/** Makes the tensors of an MTP block blk.`n` whose residual has the tensors `residual` names (hidden width 32): its
 *  dense tensors, nextn.eh_proj and nextn.enorm first, and its gate, up and down experts (2 experts of width 2). */
function makeMtpBlock(n: number, residual: { norms: string[]; matrices: string[] }) {
    const experts = ['gate', 'up', 'down'].map((role, i) =>
        q8Tensor(`blk.${n}.ffn_${role}_exps.weight`, i === 2 ? [2, 32, 2] : [32, 2, 2], i));
    const dense = [
        f32Tensor(`blk.${n}.nextn.eh_proj.weight`, [64, 2], i => i),
        f32Tensor(`blk.${n}.nextn.enorm.weight`, [32], i => 1 + i / 8),
        ...['nextn.hnorm', ...residual.norms, 'attn_q_norm', 'attn_k_norm']
            .map(name => f32Tensor(`blk.${n}.${name}.weight`, [32], () => 1)),
        ...[...residual.matrices, 'attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate_shexp', 'ffn_up_shexp',
            'ffn_down_shexp'].map((name, i) => q8Tensor(`blk.${n}.${name}.weight`, [32, 2], i)),
        f32Tensor(`blk.${n}.ffn_gate_inp.weight`, [32, 2], i => i),
        f32Tensor(`blk.${n}.ffn_gate_inp_shexp.weight`, [32], i => i)];
    return { dense, experts };
}

/** Makes a safetensors file whose BF16 tensors `names` each hold two zeros. */
function makeSafetensors(names: string[]): Buffer {
    const header = Buffer.from(JSON.stringify(Object.fromEntries(names.map((name, i) =>
        [name, { dtype: 'BF16', shape: [2], data_offsets: [4 * i, 4 * i + 4] }]))));
    const size = Buffer.alloc(8);
    size.writeBigUInt64LE(BigInt(header.length));
    return Buffer.concat([size, header, Buffer.alloc(4 * names.length)]);
}

/** Makes a GGUF (version 3) file: integers are stored as u32 (arrays of them as i32), with tensor data aligned to
 *  32 bytes. */
function makeGguf(metadata: GgufKv, tensors: TestTensor[]): Buffer {
    const parts: Buffer[] = [];
    const u32 = (n: number) => { const b = Buffer.alloc(4); b.writeUInt32LE(n); parts.push(b); };
    const u64 = (n: number) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(n)); parts.push(b); };
    const str = (s: string) => { u64(Buffer.byteLength(s)); parts.push(Buffer.from(s)); };
    parts.push(Buffer.from('GGUF'));
    u32(3);
    u64(tensors.length);
    u64(metadata.length);
    for (const [key, value] of metadata) {
        str(key);
        if (typeof value === 'string') {
            u32(8);
            str(value);
        } else if (typeof value === 'number') {
            u32(4);
            u32(value);
        } else if (typeof value === 'boolean') {
            u32(7);
            parts.push(Buffer.from([value ? 1 : 0]));
        } else {
            u32(9);
            const strings = value.some(v => typeof v === 'string');
            u32(strings ? 8 : 5);
            u64(value.length);
            for (const v of value) {
                if (typeof v === 'string')
                    str(v);
                else
                    u32(v);
            }
        }
    }
    let offset = 0;
    for (const t of tensors) {
        str(t.name);
        u32(t.shape.length);
        t.shape.forEach(u64);
        u32(t.type);
        u64(offset);
        offset += Math.ceil(t.data.length / 32) * 32;
    }
    const header = Buffer.concat(parts);
    const data = tensors.map(t => Buffer.concat([t.data, Buffer.alloc(-t.data.length & 31)]));
    return Buffer.concat([header, Buffer.alloc(-header.length & 31), ...data]);
}

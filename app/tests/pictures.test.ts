import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import sharp from 'sharp';
import { afterAll, describe, expect, it } from 'vitest';

import { fromAnthropic, fromOpenAI, fromResponses, type Conversation } from '../src/chat/messages.ts';
import {
    encodePrompt, expandPictureTokens, fitDeepSeekSize, formatDeepSeekPictureFile, getDeepSeekSpanLength,
    getPictureFormat, getReaderPicture, getRgbPicture, readPicture,
} from '../src/chat/pictures.ts';
import { PictureReader, type PictureReaderCommand } from '../src/engine/picture-reader.ts';
import { startPictures } from '../src/server/pictures.ts';

const scratch = await mkdtemp(path.join(os.tmpdir(), 'strataq-pictures-test-'));
afterAll(() => rm(scratch, { recursive: true, force: true }));

/** DeepSeek V4.1's tower as its packs describe it. */
const SHAPE = { patch: 14, merge: 3, maxTokens: 1024, minPixels: 0 };

/** Makes a PNG of one colour, with an alpha channel if `alpha` is given. */
function makePng(width: number, height: number, [r, g, b]: number[], alpha?: number) {
    return sharp({ create: { width, height, channels: alpha === undefined ? 3 : 4,
        background: { r, g, b, alpha: alpha ?? 1 } } }).png().toBuffer();
}

describe('picture files', () => {
    it('are known by their first bytes, and SVG is not read', async () => {
        const png = await makePng(8, 8, [1, 2, 3]);
        for (const format of ['jpeg', 'png', 'gif', 'webp', 'tiff', 'avif'] as const)
            expect(getPictureFormat(await sharp(png).toFormat(format).toBuffer())).toBe(format);
        expect(getPictureFormat(Buffer.from('BM\0\0\0\0'))).toBe('bmp');
        expect(getPictureFormat(Buffer.from('<svg xmlns="http://www.w3.org/2000/svg"/>'))).toBeUndefined();
        await expect(getReaderPicture(Buffer.from('<svg/>'))).rejects.toThrow(RangeError);
    });

    it('reach the picture reader as they are, or converted to PNG', async () => {
        const png = await makePng(30, 20, [200, 10, 10]);
        expect(await getReaderPicture(png)).toBe(png);
        const jpeg = await sharp(png).jpeg().toBuffer();
        expect(await getReaderPicture(jpeg)).toBe(jpeg);
        const webp = await getReaderPicture(await sharp(png).webp().toBuffer());
        expect(getPictureFormat(webp)).toBe('png');
        // A phone's portrait photo: stored 30 x 20, its EXIF data says to turn it a quarter
        const turned = await getReaderPicture(await sharp(png).jpeg().withMetadata({ orientation: 6 }).toBuffer());
        expect(getPictureFormat(turned)).toBe('png');
        expect(await sharp(turned).metadata()).toMatchObject({ width: 20, height: 30 });
    });

    it('are read from data: URLs and local files, but not from network paths', async () => {
        const png = await makePng(4, 4, [0, 0, 0]);
        expect(await readPicture(`data:image/png;base64,${png.toString('base64')}`)).toEqual(png);
        await expect(readPicture('data:image/png,abc')).rejects.toThrow(/base64/);
        const file = path.join(scratch, 'four.png');
        await writeFile(file, png);
        expect(await readPicture(file)).toEqual(png);
        expect(await readPicture(pathToFileURL(file).href)).toEqual(png);
        for (const source of ['\\\\host\\share\\x.png', '//host/share/x.png'])
            await expect(readPicture(source)).rejects.toThrow(/network paths/);
        await expect(readPicture('relative/x.png')).rejects.toThrow(/full path/);
        await expect(readPicture(path.join(scratch, 'missing.png'))).rejects.toThrow(/no picture file/);
    });
});

describe("DeepSeek V4.1's pictures", () => {
    it('take the number of image tokens the engine counts', () => {
        expect(getDeepSeekSpanLength(672, 672, SHAPE)).toBe(16 * 17 + 2);
        expect(getDeepSeekSpanLength(42, 42, SHAPE)).toBe(1 * 2 + 2);
        expect(getDeepSeekSpanLength(14, 14, SHAPE)).toBe(1 * 2 + 2);   // a partly covered cell counts as one
    });

    it('are sized in whole cells within the token limit', () => {
        for (const [w, h] of [[100, 100], [672, 672], [4000, 3000], [3000, 4000], [1920, 1080], [50, 3000]]) {
            const [nw, nh] = fitDeepSeekSize(w, h, SHAPE);
            expect([nw % 42, nh % 42]).toEqual([0, 0]);
            expect(getDeepSeekSpanLength(nw, nh, SHAPE)).toBeLessThanOrEqual(1024);
            expect(Math.min(nw, nh)).toBeGreaterThanOrEqual(42);
        }
        const [w, h] = fitDeepSeekSize(200, 200, { ...SHAPE, minPixels: 295936 });
        expect(w * h).toBeGreaterThanOrEqual(295936 * 0.8);
        const big = getDeepSeekSpanLength(...fitDeepSeekSize(8000, 6000, SHAPE), SHAPE);
        expect(big).toBeLessThanOrEqual(1024);
        expect(big).toBeGreaterThan(800);
    });

    it('are decoded upright, with transparency over white, to three colours a pixel', async () => {
        const clear = await getRgbPicture(await makePng(100, 61, [0, 0, 0], 0),
            (w, h) => fitDeepSeekSize(w, h, SHAPE));
        expect([clear.width % 42, clear.height % 42]).toEqual([0, 0]);
        expect([...clear.rgb.subarray(0, 3)]).toEqual([255, 255, 255]);
        expect(clear.rgb.length).toBe(clear.width * clear.height * 3);
        const grey = await getRgbPicture(await sharp(await makePng(5, 4, [90, 90, 90])).greyscale().png().toBuffer(),
            (w, h) => [w, h]);
        expect(grey.rgb.length).toBe(5 * 4 * 3);
        await expect(getRgbPicture(Buffer.from('BM\0\0\0\0'), (w, h) => [w, h])).rejects.toThrow(/BMP/);
    });

    it('fill the prompt and the DSI1 file in order', async () => {
        const imageToken = 900;
        const pack = path.join(scratch, 'ds-pack');
        await mkdir(pack);
        await writeFile(path.join(pack, 'ds4.txt'), ['hidden_size 5120', 'vision.num_hidden_layers 24',
            'vision.patch_size 14', 'vision.downsample_ratio 3', 'vision.max_image_tokens 1024',
            `image_token_id ${imageToken}`].join('\n'));
        const pictures = await startPictures({ pack }, { findId: () => undefined }, '');
        const a = await pictures.prepare(await makePng(42, 42, [0, 255, 0]));
        const b = await pictures.prepare(await makePng(84, 42, [0, 0, 255]));
        const request = await pictures.build([1, imageToken, 2, 3, imageToken, 4], [a, b]);
        expect(request.ids).toEqual([1, ...Array(4).fill(imageToken), 2, 3, ...Array(5).fill(imageToken), 4]);
        const file = await readFile(request.file);
        expect(file.subarray(0, 4).toString()).toBe('DSI1');
        expect(file.readInt32LE(4)).toBe(2);
        expect([Number(file.readBigInt64LE(8)), file.readInt32LE(16), file.readInt32LE(20)]).toEqual([1, 42, 42]);
        expect([...file.subarray(24, 27)]).toEqual([0, 255, 0]);
        const second = 24 + 42 * 42 * 3;
        expect([Number(file.readBigInt64LE(second)), file.readInt32LE(second + 8)]).toEqual([7, 84]);
        expect(file.length).toBe(second + 16 + 84 * 42 * 3);
        await expect(pictures.build([1, 2], [a])).rejects.toThrow(/do not match/);
        await pictures.stop();
        await writeFile(path.join(pack, 'ds4.txt'), 'hidden_size 5120\n');
        await expect(startPictures({ pack }, { findId: () => undefined }, ''))
            .rejects.toThrow(/no vision tower/);
    });

    it('make a DSI1 file the engine reads', () => {
        const rgb = Buffer.from([1, 2, 3, 4, 5, 6]);
        const file = formatDeepSeekPictureFile([{ start: 5, width: 1, height: 2, rgb }]);
        expect([...file]).toEqual([...Buffer.from('DSI1'), 1, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0,
            1, 2, 3, 4, 5, 6]);
    });
});

describe('expandPictureTokens', () => {
    it('repeats each placeholder, with `end` after each run if given', () => {
        expect(expandPictureTokens([1, 11, 12, 11, 2], 11, [3, 1]))
            .toEqual({ ids: [1, 11, 11, 11, 12, 11, 2], starts: [1, 5] });
        expect(expandPictureTokens([3, 10, 4], 10, [2], 13)).toEqual({ ids: [3, 10, 10, 13, 4], starts: [1] });
        expect(() => expandPictureTokens([11, 11], 11, [1])).toThrow(/do not match/);
        expect(() => expandPictureTokens([11], 11, [1, 1])).toThrow(/do not match/);
    });
});

describe('encodePrompt', () => {
    /** A stand-in tokenizer: [IMG] is token 10 where special tokens are read, and any other character its code. */
    const encode = (text: string, special = false) => text.split(special ? /(\[IMG\])/ : /(?!)/)
        .flatMap(part => (special && part === '[IMG]' ? [10] : [...part].map(c => c.codePointAt(0)!)));
    const render = (c: Conversation) => c.messages.map(m => (typeof m.content === 'string' ? m.content
        : m.content.map(p => (p.type === 'text' ? p.text : '[IMG]')).join(''))
        + JSON.stringify(m.tool_calls ?? '') + JSON.stringify(c.tools ?? '')).join('|');

    it("keeps a placeholder that a message, a tool call or a tool quotes as text, but not a picture's", () => {
        const conversation: Conversation = { kwargs: {}, tools: [{ name: 't', description: 'Finds [IMG]' }], messages: [
            { role: 'user', content: [{ type: 'text', text: 'What is [IMG]?' }, { type: 'image', source: 'x' }] },
            { role: 'assistant', content: '', tool_calls: [{ function: { name: 't', arguments: { q: '[IMG]' } } }] },
            { role: 'tool', content: '[img] [IMG]' }] };
        const { text, tokens } = encodePrompt(conversation, '[IMG]', render, encode);
        expect(text).toBe(render(conversation));
        expect(tokens.filter(t => t === 10)).toHaveLength(1);
        expect(tokens.indexOf(10)).toBe('What is [IMG]?'.length);
        const literal = encode('[IMG]').join();
        expect(tokens.join().split(literal)).toHaveLength(1 + 6);   // (the message, the call, the result and 3 tools)
    });

    it('keeps the code points that Unicode reserves for programs, which stand for quotes meanwhile', () => {
        const conversation: Conversation = { kwargs: {}, messages: [{ role: 'user', content: 'a \uFDD0 \uFDD1 b' }] };
        expect(encodePrompt(conversation, '[IMG]', render, encode))
            .toEqual({ text: render(conversation), tokens: encode(render(conversation)) });
    });

    it('changes nothing for a family that reads no pictures', () => {
        const conversation: Conversation = { kwargs: {}, messages: [{ role: 'user', content: 'Is [IMG] kept?' }] };
        expect(encodePrompt(conversation, undefined, render, encode).tokens).toContain(10);
    });
});

describe('PictureReader (a stand-in program)', () => {
    /** A stand-in for strata-vision: says READY 8 (or, given "nogpu", that it found no GPU), writes a record of one
     *  row per byte of each picture, refuses a picture that starts with "bad", ends at one that starts with "die",
     *  and logs each picture it reads. */
    const fake = path.join(scratch, 'fake-reader.mjs');
    const command = (mode: string, gpu: boolean): PictureReaderCommand =>
        ({ exe: process.execPath, args: [fake, mode], env: process.env, gpu });

    it('starts the first reader that starts, reads each picture once, and refuses what it cannot read', async () => {
        await writeFile(fake, FAKE_READER);
        const folder = await mkdtemp(path.join(scratch, 'reader-'));
        const notes: string[] = [];
        const log = path.join(scratch, 'reader.log');
        const reader = await PictureReader.start([command('nogpu', true), command('ok', false)], folder, log,
            line => notes.push(line));
        expect([reader.width, reader.command.gpu]).toEqual([8, false]);
        expect(notes).toEqual([expect.stringMatching(/GPU picture reader .* did not start: .*no GPU/)]);
        const first = await reader.encode(Buffer.from('picture one'));
        expect(first).toMatchObject({ tokens: 11, key: expect.stringMatching(/^[0-9a-f]{16}$/) });
        expect(first.record.length).toBe(20 + 11 * 8 * 4);
        expect(first.record.readInt32LE(4)).toBe(11);
        expect(await reader.encode(Buffer.from('picture one'))).toEqual(first);
        await expect(reader.encode(Buffer.from('bad picture'))).rejects.toThrow(/cannot read the image/);
        await expect(reader.encode(Buffer.from('die now'))).rejects.toThrow(/ended/);
        expect((await reader.encode(Buffer.from('two'))).tokens).toBe(3);
        await reader.stop();
        await expect(reader.encode(Buffer.from('after stop'))).rejects.toThrow(/stopped/);
        expect((await readFile(log, 'utf8')).match(/^read /gm)).toHaveLength(4);
        await expect(PictureReader.start([command('nogpu', true)], folder)).rejects.toThrow(/no GPU/);
    });

    it('falls back after a program cannot be spawned', async () => {
        await writeFile(fake, FAKE_READER);
        const folder = await mkdtemp(path.join(scratch, 'spawn-'));
        const missing = { ...command('ok', true), exe: path.join(scratch, 'missing-reader') };
        const reader = await PictureReader.start([missing, command('ok', false)], folder);
        expect(reader.command.gpu).toBe(false);
        await reader.stop();
    });

    it('can start again after all readers failed to start', async () => {
        const program = path.join(scratch, 'retry-reader.mjs');
        const cmd = { ...command('ok', false), args: [program, 'ok'] };
        const ids: Record<string, number> = { '<|image_pad|>': 11 };
        const pictures = await startPictures({ readers: [cmd] },
            { findId: t => ids[t] }, path.join(scratch, 'retry.log'));
        try {
            const png = await makePng(3, 3, [1, 1, 1]);
            await expect(pictures.prepare(png)).rejects.toThrow(/ended/);
            await writeFile(program, FAKE_READER);
            expect((await pictures.prepare(png)).tokens).toBe(png.length);
        } finally {
            await pictures.stop();
        }
    });

    it("gives the Qwen engine a picture's rows at its placeholder", async () => {
        await writeFile(fake, FAKE_READER);
        const ids: Record<string, number> = { '<|image_pad|>': 11 };
        const pictures = await startPictures({ readers: [command('ok', false)] },
            { findId: t => ids[t] }, path.join(scratch, 'q.log'));
        const png = await makePng(3, 3, [1, 1, 1]);
        const picture = await pictures.prepare(png);
        expect(picture.tokens).toBe(png.length);
        const request = await pictures.build([1, 10, 11, 12], [picture]);
        expect(request.ids).toEqual([1, 10, ...Array(png.length).fill(11), 12]);
        expect(request.keys.img_keys).toMatch(/^[0-9a-f]{16}$/);
        expect((await readFile(request.file)).readInt32LE(4)).toBe(png.length);
        await pictures.stop();
    });

    it("gives Mistral's engine a picture's rows at [IMG], with [IMG_END] after them", async () => {
        await writeFile(fake, FAKE_READER);
        const ids: Record<string, number> = { '[IMG]': 10, '[IMG_END]': 13 };
        const pictures = await startPictures({ readers: [command('ok', false)] },
            { findId: t => ids[t] }, path.join(scratch, 'm.log'));
        const [a, b] = [await pictures.prepare(await makePng(3, 3, [1, 1, 1])),
            await pictures.prepare(await makePng(9, 9, [1, 2, 3]))];
        const request = await pictures.build([1, 3, 10, 50, 10, 4], [a, b]);
        expect(request.ids).toEqual([1, 3, ...Array(a.tokens).fill(10), 13, 50, ...Array(b.tokens).fill(10), 13, 4]);
        expect(request.keys.img_keys.split(',')).toHaveLength(2);
        await pictures.stop();
        await expect(startPictures({ readers: [command('ok', false)] },
            { findId: () => undefined }, '')).rejects.toThrow(/no picture tokens/);
    });
});

describe('API requests with pictures', () => {
    const PNG = 'data:image/png;base64,AAAA';

    it('become image parts in every dialect', () => {
        expect(fromOpenAI({ messages: [{ role: 'user', content: [{ type: 'text', text: 'What is it?' },
            { type: 'image_url', image_url: { url: PNG } }, { type: 'image_url', image_url: 'https://x/y.png' }] }] },
        'qwen').messages[0].content).toEqual([{ type: 'text', text: 'What is it?' }, { type: 'image', source: PNG },
            { type: 'image', source: 'https://x/y.png' }]);
        expect(fromAnthropic({ max_tokens: 9, messages: [{ role: 'user', content: [
            { type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'AAAA' } },
            { type: 'image', source: { type: 'url', url: 'https://x/y.png' } }] }] }, 'qwen').messages[0].content)
            .toEqual([{ type: 'image', source: PNG }, { type: 'image', source: 'https://x/y.png' }]);
        expect(fromResponses({ input: [{ type: 'message', role: 'user', content: [
            { type: 'input_image', image_url: PNG }] }] }, 'qwen').conversation.messages[0].content)
            .toEqual([{ type: 'image', source: PNG }]);
    });
});

/** The stand-in picture reader's source (see the PictureReader tests). */
const FAKE_READER = `
import { readFileSync, writeFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
if (process.argv[2] === 'nogpu') {
    console.log('ERR this picture reader found no GPU');
    process.exit(3);
}
console.log('READY 8');
createInterface({ input: process.stdin }).on('line', line => {
    if (line === 'QUIT')
        process.exit(0);
    const [, input, output] = line.split(' ');
    const data = readFileSync(input);
    console.error('read ' + input);
    if (data.toString().startsWith('die'))
        process.exit(1);
    if (data.toString().startsWith('bad'))
        return console.log('ERR cannot read the image ' + input);
    const head = Buffer.from(Int32Array.of(0x31455653, data.length, data.length, 1, 8).buffer);
    writeFileSync(output, Buffer.concat([head, Buffer.alloc(data.length * 8 * 4)]));
    console.log('OK ' + data.length + ' ' + data.length + ' 1 5');
});
`;

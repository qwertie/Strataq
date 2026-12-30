/**
 *  Reading the pictures of a loaded model's chat requests. Qwen and Mistral models get each picture's rows from the
 *  picture reader (engine/picture-reader.ts); DeepSeek V4.1's engine reads the pixels itself with its own vision
 *  tower, so the server only decodes and resizes them. Either way the pictures reach the engine in the file that
 *  the `generate` command names (`pictures=`, docs/contracts/protocol.md), which is deleted after the request.
 */
import { randomUUID } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

import {
    expandPictureTokens, fitDeepSeekSize, formatDeepSeekPictureFile, getDeepSeekSpanLength, getReaderPicture,
    getRgbPicture, PICTURE_PLACEHOLDERS, type DeepSeekPictureShape, type RgbPicture,
} from '../chat/pictures.ts';
import { type Tokenizer } from '../chat/tokenizer.ts';
import { type PictureSetup } from '../engine/launch.ts';
import { PictureReader, type EncodedPicture, type PictureReaderCommand } from '../engine/picture-reader.ts';

/** What reads a loaded model's pictures; `P` is a picture made ready for a request's picture file. */
export interface PictureInput<P extends { tokens: number } = { tokens: number }> {
    /** Makes a picture (the bytes of its file) ready for the engine. Throws a RangeError for one it cannot read. */
    prepare(bytes: Buffer): Promise<P>;
    /** Gets the prompt's tokens with room for each of `pictures` (in prompt order) at its placeholder, writes the
     *  request's picture file and gets what the request sends the engine. */
    build(ids: readonly number[], pictures: readonly P[]): Promise<PictureRequest>;
    /** Stops what reads the pictures and deletes its files. */
    stop(): Promise<void>;
}

/** What a request with pictures sends the engine. */
export interface PictureRequest {
    /** The prompt's tokens, with each picture's run of tokens. */
    ids: number[];
    /** The picture file that the `generate` command names, which the caller deletes after the request. */
    file: string;
    /** Request options for the engine, e.g. `img_keys`. */
    keys: Record<string, string>;
}

/** Starts reading a loaded model's pictures as `setup` says, with the model's tokenizer; a picture reader appends
 *  its log to `logFile`. Throws, saying why, if the model cannot read pictures. */
export async function startPictures(setup: PictureSetup, tokenizer: Pick<Tokenizer, 'findId'>, logFile: string)
    : Promise<PictureInput> {
    if ('off' in setup)
        throw new Error(setup.off);
    if ('readers' in setup) {
        const tokens = findPictureTokens(tokenizer);
        return new ReaderPictures(setup.readers, await makeWorkFolder(), logFile, tokens);
    }
    const keys = new Map((await readFile(path.join(setup.pack, 'ds4.txt'), 'utf8')).split(/\r?\n/)
        .map(line => line.split(' ', 2) as [string, string]));
    const number = (key: string, fallback: number) => Number(keys.get(key) ?? fallback);
    if (!(number('vision.num_hidden_layers', 0) > 0) || !keys.has('image_token_id'))
        throw new Error('The model has no vision tower: the file of its picture reader (mmproj-....gguf) is not '
            + 'beside it.');
    return new DeepSeekPictures(await makeWorkFolder(), number('image_token_id', 0), {
        patch: number('vision.patch_size', 14), merge: number('vision.downsample_ratio', 3),
        maxTokens: number('vision.max_image_tokens', 1024), minPixels: number('vision.min_pixels', 0),
    });
}

/** The tokens that stand for a picture in the prompts of a model that uses the picture reader. */
interface PictureTokens {
    /** The placeholder that the chat template writes, which the prompt has once for each of the picture's rows. */
    pad: number;
    /** The token after a picture's run, if the chat template leaves it out. */
    end?: number;
}

/** Finds Qwen's or Mistral's picture tokens. Mistral's reader puts the embedding of [IMG_BREAK] after each line of a
 *  picture itself, so the prompt has [IMG] there too. */
function findPictureTokens(tokenizer: Pick<Tokenizer, 'findId'>): PictureTokens {
    const [qwen, mistral, end] = [PICTURE_PLACEHOLDERS.qwen!, PICTURE_PLACEHOLDERS.nemochonk!, '[IMG_END]']
        .map(t => tokenizer.findId(t));
    if (qwen !== undefined)
        return { pad: qwen };
    if (mistral !== undefined && end !== undefined)
        return { pad: mistral, end };
    throw new Error('The tokenizer has no picture tokens (<|image_pad|>, or [IMG] and [IMG_END]).');
}

/** Reads a Qwen or Mistral model's pictures with the picture reader, which starts with the first picture (so that a
 *  model that is sent none has no reader in memory) and then keeps running. */
class ReaderPictures implements PictureInput<EncodedPicture> {
    private reader?: Promise<PictureReader>;
    /** True once `stop` was called: a picture still being decoded then does not start the reader. */
    private stopped = false;

    constructor(
        private readonly commands: PictureReaderCommand[],
        private readonly folder: string,
        private readonly logFile: string,
        private readonly tokens: PictureTokens,
    ) {}

    async prepare(bytes: Buffer) {
        const picture = await getReaderPicture(bytes);
        if (this.stopped)
            throw new Error('The picture reader is stopped.');
        this.reader ??= PictureReader.start(this.commands, this.folder, this.logFile,
            line => console.warn(`[strataq] ${line}`)).catch(error => {
                this.reader = undefined;
                throw error;
            });
        return (await this.reader).encode(picture);
    }

    async build(ids: readonly number[], pictures: readonly EncodedPicture[]) {
        const { pad, end } = this.tokens;
        return {
            ids: expandPictureTokens(ids, pad, pictures.map(p => p.tokens), end).ids,
            file: await writeRequestFile(this.folder, '.sve', pictures.map(p => p.record)),
            keys: { img_keys: pictures.map(p => p.key).join(',') },
        };
    }

    async stop() {
        this.stopped = true;
        await this.reader?.then(r => r.stop(), () => {});
        await rm(this.folder, { recursive: true, force: true });
    }
}

/** Decodes and resizes a DeepSeek V4.1 model's pictures for its engine's vision tower. */
class DeepSeekPictures implements PictureInput<RgbPicture & { tokens: number }> {
    constructor(
        private readonly folder: string,
        /** The image token: every position of a picture's run in the prompt holds it. */
        private readonly imageToken: number,
        private readonly shape: DeepSeekPictureShape,
    ) {}

    async prepare(bytes: Buffer) {
        const picture = await getRgbPicture(bytes, (width, height) => fitDeepSeekSize(width, height, this.shape));
        return { ...picture, tokens: getDeepSeekSpanLength(picture.width, picture.height, this.shape) };
    }

    async build(ids: readonly number[], pictures: readonly (RgbPicture & { tokens: number })[]) {
        const { ids: out, starts } = expandPictureTokens(ids, this.imageToken, pictures.map(p => p.tokens));
        const file = formatDeepSeekPictureFile(pictures.map((p, i) => ({ ...p, start: starts[i] })));
        return { ids: out, file: await writeRequestFile(this.folder, '.dsi', [file]), keys: {} };
    }

    async stop() {
        await rm(this.folder, { recursive: true, force: true });
    }
}

/** Makes a folder for a model's picture files whose path has no spaces, since the engine and the picture reader
 *  read file names from lines split at spaces: in the temporary folder, else in the current folder or at the root
 *  of the temporary folder's drive. */
async function makeWorkFolder(): Promise<string> {
    for (const parent of [os.tmpdir(), process.cwd(), path.parse(os.tmpdir()).root]) {
        const folder = await mkdtemp(path.join(parent, 'strataq-pictures-')).catch(() => undefined);
        if (folder && !folder.includes(' '))
            return folder;
        if (folder)
            await rm(folder, { recursive: true, force: true });
    }
    throw new Error('There is no folder for picture files whose path has no spaces.');
}

/** Writes one request's picture file into `folder`, from `parts` one after another, and gets its path. */
async function writeRequestFile(folder: string, extension: string, parts: readonly Buffer[]): Promise<string> {
    const file = path.join(folder, `request-${randomUUID()}${extension}`);
    await writeFile(file, parts);
    return file;
}

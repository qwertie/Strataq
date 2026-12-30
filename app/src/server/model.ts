import { rm } from 'node:fs/promises';
import path from 'node:path';

import { type SamplingRequest } from '../base/dialects.ts';
import { type DoneStats } from '../base/engine-types.ts';
import { STARTING_ENGINE } from '../base/load-steps.ts';
import { type ToolActivity } from '../base/mcp-types.ts';
import { getFamily, setArg, type ModelFamily, type ModelConfigEntry } from '../base/model-configs.ts';
import { type ChatMessage, type ContentPart, type Conversation } from '../chat/messages.ts';
import { getToolSyntax, OutputParser, type OutputEvent, type ToolSyntax } from '../chat/output-parser.ts';
import { encodePrompt, PICTURE_PLACEHOLDERS, readPicture } from '../chat/pictures.ts';
import { findTurnOpeners, getRestorePointKeys, type TurnOpeners } from '../chat/restore-points.ts';
import { ChatTemplate } from '../chat/template.ts';
import { Detokenizer, Tokenizer } from '../chat/tokenizer.ts';
import { type EngineFolders } from '../engine/builds.ts';
import { Engine } from '../engine/engine.ts';
import { findPictureSetup, getEngineCommand, getTokenizerFolder, prepareModel } from '../engine/launch.ts';
import { startPictures, type PictureInput, type PictureRequest } from './pictures.ts';

/** Sampling and limits of one chat request, after defaults are applied. */
export interface ChatOptions extends SamplingRequest {
    /** Most tokens to generate; default: as many as fit in the context. */
    maxTokens?: number;
    /** Number of most likely alternatives to report with each token's log probability (0: none). */
    topLogprobs?: number;
    wantLogprobs?: boolean;
    signal?: AbortSignal;
}

/** An event of a chat generation: the prompt as the model reads it (first), the parsed output, prompt-reading
 *  progress, a token's log probability, the end with its statistics, or (only from chatWithTools, which may read
 *  several prompts) a step of running a tool. */
export type ChatEvent =
    | OutputEvent
    | { kind: 'tool'; activity: ToolActivity }
    | { kind: 'prompt'; text: string; tokens: number }
    | { kind: 'progress'; read: number; total: number; reused: number }
    | { kind: 'logprob'; token: string; logprob: number; top: { token: string; logprob: number }[] }
    | { kind: 'done'; stats: DoneStats; finish: 'stop' | 'length' | 'tool_calls' | 'cancel'; promptTokens: number };

/** A model that is loaded: its engine process, tokenizer, chat template and what reads its pictures. */
export class LoadedModel {
    readonly family: ModelFamily;
    /** Gets why the model cannot read pictures; undefined if it can. */
    readonly picturesOff?: string;
    private readonly pictures?: PictureInput;
    private readonly syntax: ToolSyntax;
    /** Ids of the end-of-turn tokens, which end the answer and are not shown. */
    private readonly stopIds: Set<number>;
    /** Identifies user and system turns when placing restore-point hints in the prompt. */
    private readonly turnOpeners: TurnOpeners;

    private constructor(
        /** Gets the model configuration the model was loaded from. */
        readonly entry: ModelConfigEntry,
        readonly engine: Engine,
        readonly tokenizer: Tokenizer,
        readonly template: ChatTemplate,
        pictures: PictureInput | string,
    ) {
        if (typeof pictures === 'string')
            this.picturesOff = pictures;
        else
            this.pictures = pictures;
        this.family = getFamily(entry.config);
        this.syntax = this.family === 'deepseek41' ? 'dsml' : getToolSyntax(template.source);
        this.stopIds = new Set(END_TEXTS[this.family].map(t => tokenizer.findId(t)).filter(id => id !== undefined));
        this.turnOpeners = findTurnOpeners(tokenizer, this.family);
    }

    /** Starts the engine of `entry` (found among `engines` unless the model configuration names it; its logs go in
     *  `logsFolder`) and loads its tokenizer and chat template, making the model's pack first if needed, and gets
     *  ready to read pictures if the model can. `log` gets a line for each step, which the Models page shows. Ends
     *  with the signal's reason if that aborts, but not before the model's pack is made. */
    static async load(entry: ModelConfigEntry, logsFolder: string, engines: EngineFolders,
        log?: (line: string) => void, signal?: AbortSignal): Promise<LoadedModel> {
        const prepared = await prepareModel(entry, log);
        signal?.throwIfAborted();
        const folder = getTokenizerFolder(prepared);
        const tokenizer = await Tokenizer.load(folder);
        const family = getFamily(prepared.config);
        const template = ChatTemplate.load(folder, family);
        const command = getEngineCommand(prepared, logsFolder, engines);
        const setup = await findPictureSetup(prepared, command, engines);
        // The Qwen engines' --vision is a switch, which a model configuration's "--vision off" must not reach;
        // Mistral's and Glimmer's have none
        if (family !== 'deepseek41')
            command.args = setArg(command.args, '--vision', family === 'qwen' && 'readers' in setup);
        log?.(STARTING_ENGINE);

        const engine = await Engine.start(command, { readyTimeoutS: entry.config.engine_ready_s, signal,
            onDoing: doing => log?.(doing ?? STARTING_ENGINE) });
        const pictures = await startPictures(setup, tokenizer, path.join(logsFolder, `${entry.name}-pictures.log`))
            .catch((e: Error) => e.message);
        return new LoadedModel({ ...entry, config: { ...entry.config, arch: prepared.config.arch } },
            engine, tokenizer, template, pictures);
    }

    /** Gets the name the APIs answer to. */
    get modelName(): string {
        return this.entry.config.model_name ?? this.entry.name;
    }

    /** Renders a conversation into the prompt the model reads, and gets its tokens. */
    makePrompt(conversation: Conversation): { text: string; tokens: number[] } {
        return encodePrompt(conversation, PICTURE_PLACEHOLDERS[this.family],
            c => this.template.render(c.messages, c.tools, true, c.kwargs),
            (text, parseSpecial) => this.tokenizer.encode(text, parseSpecial));
    }

    /** Counts the prompt tokens of a conversation without generating. Each picture counts as one token here, not
     *  as the run of tokens it takes when chat reads it. */
    countTokens(conversation: Conversation): number {
        return this.makePrompt(conversation).tokens.length;
    }

    /** Generates the model's answer to a conversation, yielding it as parsed events. Throws a `RangeError`
     *  (a client error) if the prompt does not fit in the context. */
    async *chat(conversation: Conversation, options: ChatOptions): AsyncGenerator<ChatEvent> {
        if (options.maxTokens != null && (!Number.isInteger(options.maxTokens) || options.maxTokens < 1))
            throw new RangeError('The output token limit must be a positive whole number.');
        const { messages, pictures } = await this.readPictures(conversation.messages, options.signal);
        const { text, tokens } = this.makePrompt({ ...conversation, messages });
        const request = pictures.length ? await this.pictures!.build(tokens, pictures) : undefined;
        try {
            yield* this.generate(text, request?.ids ?? tokens, conversation.tools, options, request);
        } finally {
            if (request)
                await rm(request.file, { force: true });
        }
    }

    /** Does the work of chat once the prompt `text` is tokenized into `tokens`, with each picture's run of tokens
     *  in `pictures`' file. */
    private async *generate(text: string, tokens: number[], tools: Conversation['tools'], options: ChatOptions,
        pictures?: PictureRequest): AsyncGenerator<ChatEvent> {
        const room = this.engine.maxContext - tokens.length - CONTEXT_SLACK;
        if (room < 1)
            throw new RangeError(`The prompt (${tokens.length} tokens) does not fit in the model's context `
                + `(${this.engine.maxContext} tokens).`);
        yield { kind: 'prompt', text, tokens: tokens.length };
        const thinking = /<think>\s*$/.test(text);
        const parser = new OutputParser(thinking, tools, this.syntax);
        const detokenizer = new Detokenizer(this.tokenizer);
        const stops = new StopMatcher(typeof options.stop === 'string' ? [options.stop] : options.stop ?? []);
        let sawToolCall = false, stoppedByText = false, lastToken = 0;
        const abort = new AbortController();
        const events = this.engine.generate(tokens, {
            maxNew: Math.min(options.maxTokens ?? room, room),
            keys: { ...getSamplingKeys({ ...this.getDefaultSampling(thinking), ...options }),
                ...getRestorePointKeys(tokens, this.turnOpeners), ...pictures?.keys },
            pictureFile: pictures?.file,
            signal: options.signal ? AbortSignal.any([options.signal, abort.signal]) : abort.signal,
        });
        for await (const e of events) {
            if (e.type === 'token') {
                lastToken = e.id;
                if (this.stopIds.has(e.id) || stoppedByText)
                    continue;
                for (const out of parser.feed(detokenizer.push(e.id)))
                    yield* emit(out);
            } else if (e.type === 'logprob') {
                // The engine's ids, as text: shown in the API monitor and returned to clients that ask
                const piece = (id: number) => this.tokenizer.decode([id]);
                yield { kind: 'logprob', token: piece(lastToken), logprob: e.logprob,
                    top: e.top.map(([id, logprob]) => ({ token: piece(id), logprob })) };
            } else if (e.type === 'progress') {
                yield { kind: 'progress', read: e.read, total: e.total, reused: e.reused };
            } else if (e.type === 'done') {
                for (const out of parser.feed(detokenizer.flush()).concat(parser.finish()))
                    yield* emit(out);
                for (const out of stops.flush())
                    yield out;
                const finish = sawToolCall ? 'tool_calls' : stoppedByText ? 'stop'
                    : e.stats.finish === 'nonfinite' ? 'stop' : e.stats.finish;
                yield { kind: 'done', stats: e.stats, finish, promptTokens: tokens.length };
            }
        }

        function* emit(out: OutputEvent): Generator<ChatEvent> {
            if (stoppedByText)
                return;
            if (out.kind === 'tool_call') {
                sawToolCall = true;
                yield out;
            } else if (out.kind === 'reasoning') {
                yield out;
            } else {
                const { events: kept, stopped } = stops.feed(out.text);
                yield* kept;
                if (stopped) {
                    stoppedByText = true;
                    abort.abort();
                }
            }
        }
    }

    /** Reads the pictures in `messages`, in order, and makes them ready for the engine. A picture that a tool
     *  returned and that cannot be read becomes a note in its place, since clients send the whole conversation
     *  again with each turn, and one such picture would refuse every later request; any other refuses this one. */
    private async readPictures(messages: readonly ChatMessage[], signal?: AbortSignal) {
        const pictures: { tokens: number }[] = [];
        const out: ChatMessage[] = [];
        for (const m of messages) {
            const content = m.content;
            if (typeof content === 'string') {
                out.push(m);
                continue;
            }
            const parts: ContentPart[] = [];
            for (const part of content) {
                if (part.type !== 'image') {
                    parts.push(part);
                    continue;
                }
                try {
                    if (!this.pictures)
                        throw new RangeError(`This model cannot read pictures: ${this.picturesOff}`);
                    pictures.push(await this.pictures.prepare(await readPicture(part.source, signal)));
                    parts.push(part);
                } catch (e) {
                    if (m.role !== 'tool' || !(e instanceof RangeError))
                        throw e;
                    parts.push({ type: 'text', text: `[picture left out: ${e.message}]` });
                }
            }
            out.push({ ...m, content: parts });
        }
        return { messages: out, pictures };
    }

    /** Stops the engine and what reads its pictures. */
    async unload() {
        await Promise.all([this.engine.stop(), this.pictures?.stop()]);
    }

    /** Gets the sampling the model card recommends, overridden by the model configuration's `sampling`. */
    getDefaultSampling(thinking: boolean): SamplingRequest {
        const card = this.family === 'deepseek41' ? { temperature: 1.0, top_p: 1.0 }
            : this.family === 'nemochonk' ? { temperature: 1.0, top_p: 1.0, min_p: 0.005 }
            : this.family === 'glimmer' ? { temperature: 1.0, top_p: 0.95, top_k: 64 }
            : thinking ? { temperature: 1.0, top_p: 0.95, top_k: 20 }
            : { temperature: 0.7, top_p: 0.8, top_k: 20, presence_penalty: 1.5 };
        return { ...card, ...this.entry.config.sampling };
    }
}

/** The texts of the tokens that end an answer. */
const END_TEXTS: Readonly<Record<ModelFamily, readonly string[]>> = {
    qwen: ['<|im_end|>', '<|endoftext|>'], deepseek41: ['<｜end▁of▁sentence｜>'], nemochonk: ['</s>'],
    glimmer: ['<|eot|>', '<|end_of_text|>'],
};

/** Tokens kept free at the end of the context (the engine needs a few for its own bookkeeping). */
const CONTEXT_SLACK = 8;

/** The engine's request options that getSamplingKeys may send for sampling and penalties; the benchmark script
 *  (app/scripts/benchmark/battery.ts) lets a test set them. */
export const ENGINE_SAMPLING_KEYS: readonly string[] = ['temperature', 'top_p', 'top_k', 'min_p', 'seed',
    'penalty_repeat', 'penalty_freq', 'penalty_present', 'penalty_last_n'];

/** Gets the engine's request options for sampling settings; only values that differ from the engine's
 *  defaults are sent. */
export function getSamplingKeys(s: ChatOptions): Record<string, string | number> {
    const keys: Record<string, string | number> = {};
    if (s.temperature && s.temperature > 0) {
        keys.temperature = s.temperature;
        if (s.top_p != null && s.top_p < 1)
            keys.top_p = s.top_p;
        keys.top_k = !s.top_k || s.top_k > 64 ? 64 : s.top_k;
        if (s.min_p)
            keys.min_p = s.min_p;
        if (s.seed && s.seed > 0)
            keys.seed = s.seed;
    }
    if (s.repetition_penalty && s.repetition_penalty !== 1)
        keys.penalty_repeat = s.repetition_penalty;
    if (s.frequency_penalty)
        keys.penalty_freq = s.frequency_penalty;
    if (s.presence_penalty)
        keys.penalty_present = s.presence_penalty;
    if (keys.penalty_repeat || keys.penalty_freq || keys.penalty_present)
        keys.penalty_last_n = 64;
    if (s.wantLogprobs)
        keys.logprobs = Math.max(1, s.topLogprobs ?? 1);
    return keys;
}

/** Ends answer text at the first of the client's stop strings, holding back the end of the text that could
 *  be the start of one. */
class StopMatcher {
    private held = '';
    private readonly stops: string[];

    constructor(stops: string[]) {
        this.stops = stops.filter(s => s.length);
    }

    /** Gets the content events for `text`, and whether a stop string ended the answer. */
    feed(text: string): { events: OutputEvent[]; stopped: boolean } {
        if (!this.stops.length)
            return { events: [{ kind: 'content', text }], stopped: false };
        const all = this.held + text;
        const hits = this.stops.map(s => all.indexOf(s)).filter(i => i >= 0);
        if (hits.length) {
            this.held = '';
            const cut = all.slice(0, Math.min(...hits));
            return { events: cut ? [{ kind: 'content', text: cut }] : [], stopped: true };
        }
        const keep = Math.min(all.length, Math.max(...this.stops.map(s => s.length)) - 1);
        this.held = all.slice(all.length - keep);
        const out = all.slice(0, all.length - keep);
        return { events: out ? [{ kind: 'content', text: out }] : [], stopped: false };
    }

    flush(): OutputEvent[] {
        const out = this.held;
        this.held = '';
        return out ? [{ kind: 'content', text: out }] : [];
    }
}

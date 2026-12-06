import { type SamplingRequest } from '../base/dialects.ts';
import { type DoneStats } from '../base/engine-types.ts';
import { getFamily, type ModelFamily, type PresetEntry } from '../base/presets.ts';
import { type Conversation } from '../chat/messages.ts';
import { getToolSyntax, OutputParser, type OutputEvent, type ToolSyntax } from '../chat/output-parser.ts';
import { ChatTemplate } from '../chat/template.ts';
import { Detokenizer, Tokenizer } from '../chat/tokenizer.ts';
import { Engine } from '../engine/engine.ts';
import { getEngineCommand, getTokenizerFolder, prepareModel } from '../engine/launch.ts';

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
 *  progress, a token's log probability, or the end with its statistics. */
export type ChatEvent =
    | OutputEvent
    | { kind: 'prompt'; text: string; tokens: number }
    | { kind: 'progress'; read: number; total: number }
    | { kind: 'logprob'; token: string; logprob: number; top: { token: string; logprob: number }[] }
    | { kind: 'done'; stats: DoneStats; finish: 'stop' | 'length' | 'tool_calls' | 'cancel'; promptTokens: number };

/** A model that is loaded: its engine process, tokenizer and chat template. */
export class LoadedModel {
    /** Gets the preset the model was loaded from. */
    readonly entry: PresetEntry;
    readonly engine: Engine;
    readonly tokenizer: Tokenizer;
    readonly template: ChatTemplate;
    readonly family: ModelFamily;
    private readonly syntax: ToolSyntax;
    /** Ids of the end-of-turn tokens, which end the answer and are not shown. */
    private readonly stopIds: Set<number>;

    private constructor(entry: PresetEntry, engine: Engine, tokenizer: Tokenizer, template: ChatTemplate) {
        this.entry = entry;
        this.engine = engine;
        this.tokenizer = tokenizer;
        this.template = template;
        this.family = getFamily(entry.preset);
        this.syntax = this.family === 'deepseek41' ? 'dsml' : getToolSyntax(template.source);
        const endTexts = this.family === 'deepseek41'
            ? ['<｜end▁of▁sentence｜>']
            : ['<|im_end|>', '<|endoftext|>'];
        this.stopIds = new Set(endTexts.map(t => tokenizer.findId(t)).filter(id => id !== undefined));
    }

    /** Starts the engine of `entry` and loads its tokenizer and chat template, making the model's pack first if
     *  needed (`log` gets a line for each step of that). */
    static async load(entry: PresetEntry, logsFolder: string, log?: (line: string) => void): Promise<LoadedModel> {
        const prepared = await prepareModel(entry, log);
        const folder = getTokenizerFolder(prepared);
        const tokenizer = await Tokenizer.load(folder);
        const template = ChatTemplate.load(folder, getFamily(prepared.preset));
        const engine = await Engine.start(getEngineCommand(prepared, logsFolder), entry.preset.engine_ready_s);
        return new LoadedModel({ ...entry, preset: { ...entry.preset, arch: prepared.preset.arch } },
            engine, tokenizer, template);
    }

    /** Gets the name the APIs answer to. */
    get modelName(): string {
        return this.entry.preset.model_name ?? this.entry.name;
    }

    /** Renders a conversation into the prompt text the model reads. */
    renderPrompt(conversation: Conversation): string {
        return this.template.render(conversation.messages, conversation.tools, true, conversation.kwargs);
    }

    /** Counts the prompt tokens of a conversation without generating. */
    countTokens(conversation: Conversation): number {
        return this.tokenizer.encode(this.renderPrompt(conversation), true).length;
    }

    /** Generates the model's answer to a conversation, yielding it as parsed events. Throws a `RangeError`
     *  (a client error) if the prompt does not fit in the context. */
    async *chat(conversation: Conversation, options: ChatOptions): AsyncGenerator<ChatEvent> {
        if (options.maxTokens != null && (!Number.isInteger(options.maxTokens) || options.maxTokens < 1))
            throw new RangeError('The output token limit must be a positive whole number.');
        const text = this.renderPrompt(conversation);
        const tokens = this.tokenizer.encode(text, true);
        const room = this.engine.maxContext - tokens.length - CONTEXT_SLACK;
        if (room < 1)
            throw new RangeError(`The prompt (${tokens.length} tokens) does not fit in the model's context `
                + `(${this.engine.maxContext} tokens).`);
        yield { kind: 'prompt', text, tokens: tokens.length };
        const thinking = /<think>\s*$/.test(text);
        const parser = new OutputParser(thinking, conversation.tools, this.syntax);
        const detokenizer = new Detokenizer(this.tokenizer);
        const stops = new StopMatcher(typeof options.stop === 'string' ? [options.stop] : options.stop ?? []);
        let sawToolCall = false, stoppedByText = false, lastToken = 0;
        const abort = new AbortController();
        const events = this.engine.generate(tokens, {
            maxNew: Math.min(options.maxTokens ?? room, room),
            keys: getSamplingKeys({ ...this.getDefaultSampling(thinking), ...options }),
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
                yield { kind: 'progress', read: e.read, total: e.total };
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

    /** Stops the engine. */
    async unload() {
        await this.engine.stop();
    }

    /** Gets the sampling the model card recommends, overridden by the preset's `sampling`. */
    getDefaultSampling(thinking: boolean): SamplingRequest {
        const card = this.family === 'deepseek41' ? { temperature: 1.0, top_p: 1.0 }
            : thinking ? { temperature: 1.0, top_p: 0.95, top_k: 20 }
            : { temperature: 0.7, top_p: 0.8, top_k: 20, presence_penalty: 1.5 };
        return { ...card, ...this.entry.preset.sampling };
    }
}

/** Tokens kept free at the end of the context (the engine needs a few for its own bookkeeping). */
const CONTEXT_SLACK = 8;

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

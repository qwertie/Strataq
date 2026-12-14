import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import path from 'node:path';

/**
 *  Byte-level BPE tokenizer that reads a pack's `tokenizer/` folder: `vocab.json` (token → id), `merges.txt`
 *  (one "left right" pair per line, best first), `token_type.json` (GGUF token types) and `tokenizer.json`
 *  (Strata's small settings file naming the pre-tokenizer, not Hugging Face's format).
 *
 *  It is a port of the reference implementation that the engine's packs were checked against, and must give
 *  the same ids: a tokenizer that splits text differently still produces plausible ids, so mistakes show only
 *  as worse answers. `tests/tokenizer.test.ts` compares it with ids the reference produced.
 */
export class Tokenizer {
    /** Gets the id of each token string. */
    readonly ids = new Map<string, number>();
    /** Gets the id of each special token: type 3 (control, e.g. `<|im_end|>`) and 4 (user-defined, e.g.
     *  `<think>`). Their text is matched literally instead of being split into pieces. */
    readonly specialIds = new Map<string, number>();
    private readonly ranks = new Map<string, number>();
    private readonly split: (text: string) => string[];
    /** Whether a piece that is a token of its own is that token, without merging its symbols (llama.cpp's
     *  `ignore_merges`), which can give other ids than the merges. */
    private readonly ignoreMerges: boolean;
    /** Matches the type-4 tokens, which are recognized even in text that may not contain control tokens. */
    private readonly alwaysRe?: RegExp;
    /** Matches all special tokens. */
    private readonly specialRe?: RegExp;
    private readonly pieceCache = new Map<string, number[]>();
    private readonly bytesCache = new Map<number, Uint8Array>();

    /** Gets each token's text, by id. */
    readonly tokens: string[];
    /** Gets each token's GGUF type, by id; see `specialIds`. */
    readonly tokenTypes: number[];
    /** Gets the ids of special roles from the GGUF, e.g. `{ eos: 1 }` or
     *  `{ 'tokenizer.ggml.eos_token_id': 248046 }`. */
    readonly roleIds: Record<string, number>;

    /** @param pre the pre-tokenizer: `qwen35` (or empty), `qwen4` or a name starting with `deepseek`. */
    constructor(tokens: string[], merges: string[], tokenTypes: number[] = [], pre = 'qwen35',
        roleIds: Record<string, number> = {}, split?: (text: string) => string[]) {
        this.tokens = tokens;
        this.tokenTypes = tokenTypes;
        this.roleIds = roleIds;
        tokens.forEach((t, i) => this.ids.set(t, i));
        merges.forEach((m, i) => {
            if (m !== '')
                this.ranks.set(m, i);
        });
        const kind = getPreTokenizerKind(pre);
        this.ignoreMerges = pre === 'qwen4';
        if (split) {
            this.split = split;
        } else if (kind === 'deepseek3') {
            const patterns = DEEPSEEK3_PATTERNS.map(p => new RegExp(p, 'gu'));
            this.split = text => splitInSequence(patterns, text);
        } else if (kind === 'qwen35') {
            const re = new RegExp(QWEN35_PATTERN, 'gu');
            this.split = text => text.match(re) ?? [];
        } else {
            // Not a fallback: another pre-tokenizer splits text differently, which would silently change prompts
            throw new Error(`This model splits text with a rule Strataq doesn't have yet (${pre}), so it isn't `
                + 'loaded: running it with the wrong rule would change what it reads.');
        }
        tokenTypes.forEach((type, i) => {
            if (type === 3 || type === 4)
                this.specialIds.set(tokens[i], i);
        });
        this.alwaysRe = makeAlternation(
            [...this.specialIds.keys()].filter(t => tokenTypes[this.specialIds.get(t)!] === 4));
        this.specialRe = makeAlternation([...this.specialIds.keys()]);
    }

    /** Loads the tokenizer in a pack's `tokenizer/` folder. */
    static async load(folder: string): Promise<Tokenizer> {
        const read = (name: string) => readFile(path.join(folder, name), 'utf8');
        const [vocabJson, merges, typesJson, settingsJson] = await Promise.all([
            read('vocab.json'), read('merges.txt'), read('token_type.json'),
            read('tokenizer.json').catch(() => '{}')]);
        const vocab = JSON.parse(vocabJson) as Record<string, number>;
        const tokens: string[] = [];
        for (const [token, id] of Object.entries(vocab))
            tokens[id] = token;
        const settings = JSON.parse(settingsJson) as { pre?: string; special_ids?: Record<string, number> };
        // Packs written on Windows have CRLF line ends
        return new Tokenizer(tokens, merges.split(/\r?\n/), JSON.parse(typesJson), settings.pre || 'qwen35',
            settings.special_ids);
    }

    /** Falcon-H1 Tiny uses byte BPE too. Only accept the known tokenizer before using its split expression
     *  and the decoder's fixed end-of-turn IDs. See docs/ONNX.md for the export. */
    static async loadFalcon(folder: string): Promise<Tokenizer> {
        const json = await readFile(path.join(folder, 'tokenizer.json'), 'utf8');
        const digest = createHash('sha256').update(json).digest('hex');
        if (digest !== '074bdd04a3492e078e7317dd9035fcbba46a541729fae1dd7700de5ab9b74fdf')
            throw new Error('Expected the Falcon-H1 Tiny 90M tokenizer from docs/ONNX.md.');
        const data: {
            model: { vocab: Record<string, number>; merges: string[][] };
            added_tokens: { id: number; special: boolean }[];
            pre_tokenizer: { pretokenizers: { pattern: { Regex: string } }[] };
        } = JSON.parse(json);
        const tokens: string[] = [], types: number[] = [];
        for (const [token, id] of Object.entries(data.model.vocab))
            tokens[id] = token;
        for (const { id, special } of data.added_tokens)
            types[id] = special ? 3 : 4;
        // Contiguous punctuation, then the model's word pattern. It already isolates each digit.
        const words = new RegExp(data.pre_tokenizer.pretokenizers[1].pattern.Regex, 'gu');
        const patterns = [/[!-/:-@\[-`{-~\p{P}]+/gu, words];
        return new Tokenizer(tokens, data.model.merges.map(pair => pair.join(' ')), types, 'falcon_h1', {},
            text => splitInSequence(patterns, text));
    }

    /** Tokenizes `text`. Type-4 special tokens such as `<think>` are always matched as single tokens; type-3
     *  control tokens such as `<|im_end|>` only if `parseSpecial` is true (as for a rendered chat prompt). */
    encode(text: string, parseSpecial = false): number[] {
        const re = parseSpecial ? this.specialRe : this.alwaysRe;
        if (!re)
            return this.encodePlain(text);
        const out: number[] = [];
        let pos = 0;
        for (const m of text.matchAll(re)) {
            if (m.index > pos)
                out.push(...this.encodePlain(text.slice(pos, m.index)));
            out.push(this.specialIds.get(m[0])!);
            pos = m.index + m[0].length;
        }
        if (pos < text.length)
            out.push(...this.encodePlain(text.slice(pos)));
        return out;
    }

    /** Gets the raw bytes of one token. A multi-byte character can be split across tokens, so decode streams
     *  with a `TextDecoder` in streaming mode (see `Detokenizer`). */
    getTokenBytes(id: number): Uint8Array {
        let bytes = this.bytesCache.get(id);
        if (!bytes) {
            const token = this.tokens[id];
            if (token == null)
                throw new RangeError(`token id ${id} is outside the vocabulary (${this.tokens.length})`);
            // A special token's string is its literal text; DeepSeek's hold characters outside the byte alphabet
            const type = this.tokenTypes[id];
            bytes = type === 3 || type === 4 ? UTF8.encode(token)
                : Uint8Array.from(token, ch => UNICODE_TO_BYTE.get(ch) ?? 0x3F);
            this.bytesCache.set(id, bytes);
        }
        return bytes;
    }

    decode(ids: readonly number[]): string {
        const d = new Detokenizer(this);
        return ids.map(id => d.push(id)).join('') + d.flush();
    }

    /** Gets the id of a token given as text, if the text is a single token. */
    findId(text: string): number | undefined {
        return this.specialIds.get(text) ?? this.ids.get(text);
    }

    private encodePlain(text: string): number[] {
        const out: number[] = [];
        for (const piece of this.split(text)) {
            let ids = this.pieceCache.get(piece);
            if (!ids) {
                const mapped = Array.from(UTF8.encode(piece), b => BYTE_TO_UNICODE[b]).join('');
                const whole = this.ignoreMerges ? this.ids.get(mapped) : undefined;
                ids = whole !== undefined ? [whole] : this.bpe(mapped).map(t => {
                    const id = this.ids.get(t);
                    if (id === undefined)
                        throw new Error(`BPE produced a token outside the vocabulary: ${JSON.stringify(t)}`);
                    return id;
                });
                if (this.pieceCache.size < PIECE_CACHE_MAX)
                    this.pieceCache.set(piece, ids);
            }
            out.push(...ids);
        }
        return out;
    }

    /** Merges the symbols of `word` (already byte-mapped), lowest rank first and leftmost among equal ranks.
     *  Uses a heap over a linked list, so a long piece (a minified blob, a CJK run) costs O(n log n). */
    private bpe(word: string): string[] {
        const parts: (string | null)[] = Array.from(word);
        const n = parts.length;
        if (n < 2)
            return parts as string[];
        const next = parts.map((_, i) => (i + 1 < n ? i + 1 : -1));
        const prev = parts.map((_, i) => i - 1);
        const heap = new MinHeap();
        for (let i = 0; i + 1 < n; i++)
            this.pushPair(heap, parts, i, i + 1);
        while (heap.size) {
            const { i, left, right } = heap.pop();
            const j = next[i];
            if (parts[i] !== left || j < 0 || parts[j] !== right)
                continue; // stale: one of its symbols has merged since
            parts[i] = left + right;
            parts[j] = null;
            const k = next[j];
            next[i] = k;
            if (k >= 0) {
                prev[k] = i;
                this.pushPair(heap, parts, i, k);
            }
            if (prev[i] >= 0)
                this.pushPair(heap, parts, prev[i], i);
        }
        return parts.filter(p => p !== null);
    }

    private pushPair(heap: MinHeap, parts: (string | null)[], i: number, j: number) {
        const left = parts[i]!, right = parts[j]!;
        const rank = this.ranks.get(`${left} ${right}`);
        if (rank !== undefined)
            heap.push({ rank, i, left, right });
    }
}

/** Turns generated token ids into text one at a time, holding back the bytes of a character that is split
 *  across tokens until its last byte arrives. */
export class Detokenizer {
    private readonly decoder = new TextDecoder('utf-8');
    private readonly tokenizer: Tokenizer;

    constructor(tokenizer: Tokenizer) {
        this.tokenizer = tokenizer;
    }

    /** Gets the text that `id` completes (possibly empty). */
    push(id: number): string {
        return this.decoder.decode(this.tokenizer.getTokenBytes(id), { stream: true });
    }

    /** Gets any held-back bytes as text (incomplete characters become U+FFFD). */
    flush(): string {
        return this.decoder.decode();
    }
}

/** The `qwen35` pre-tokenizer pattern, transcribed from llama.cpp (LLAMA_VOCAB_PRE_TYPE_QWEN35). `\p{M}` matters:
 *  without it a combining mark is swallowed into the following punctuation run. Python's `\s` is spelled
 *  `\p{White_Space}` because JavaScript's `\s` also matches U+FEFF. */
const QWEN35_PATTERN = String.raw`(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])`
    + String.raw`|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`
    + String.raw`|\p{N}`
    + String.raw`| ?[^\p{White_Space}\p{L}\p{M}\p{N}]+[\r\n]*`
    + String.raw`|\p{White_Space}*[\r\n]+`
    + String.raw`|\p{White_Space}+(?!\P{White_Space})`
    + String.raw`|\p{White_Space}+`;

/** The `deepseek3` pre-tokenizer (llama.cpp LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM): a sequence of patterns, each
 *  splitting the pieces the previous one left, so that digit runs and CJK runs are cut out first. */
const DEEPSEEK3_PATTERNS = [
    String.raw`\p{N}{1,3}`,
    '[一-龥぀-ゟ゠-ヿ]+',
    // (a backtick cannot appear in String.raw, hence the '`')
    String.raw`[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_` + '`' + String.raw`{|}~][A-Za-z]+`
        + String.raw`|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\p{White_Space}*[\r\n]+`
        + String.raw`|\p{White_Space}+(?!\P{White_Space})`
        + String.raw`|\p{White_Space}+`,
];

/** Number of pre-tokenizer pieces whose ids are remembered (an agent resends its whole history every turn). */
const PIECE_CACHE_MAX = 200_000;

const UTF8 = new TextEncoder();

/** The GPT-2 byte encoder: maps each byte to a printable character, reversibly. Bytes 33-126, 161-172 and
 *  174-255 map to themselves; the other 68 are shifted to 256 and up, in byte order. */
const BYTE_TO_UNICODE: string[] = (() => {
    const result: string[] = [];
    let shifted = 0;
    for (let b = 0; b < 256; b++) {
        const printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        result[b] = String.fromCharCode(printable ? b : 256 + shifted++);
    }
    return result;
})();
const UNICODE_TO_BYTE = new Map(BYTE_TO_UNICODE.map((ch, b) => [ch, b]));

/** Gets which splitting rule a pack's `pre` names, or undefined for one this file does not know. llama.cpp splits
 *  `qwen4` (Qwen4-35B-A3B's) by the `qwen35` rule, with `ignore_merges`. */
function getPreTokenizerKind(pre: string): 'qwen35' | 'deepseek3' | undefined {
    if (pre === '' || pre === 'qwen35' || pre === 'qwen4')
        return 'qwen35';
    return pre.startsWith('deepseek') ? 'deepseek3' : undefined;
}

/** Splits `text` with each pattern in turn, keeping the unmatched spans between matches as pieces of their own
 *  (llama.cpp's unicode_regex_split). */
function splitInSequence(patterns: RegExp[], text: string): string[] {
    let pieces = [text];
    for (const re of patterns) {
        const next: string[] = [];
        for (const piece of pieces) {
            let pos = 0;
            for (const m of piece.matchAll(re)) {
                if (m.index > pos)
                    next.push(piece.slice(pos, m.index));
                next.push(m[0]);
                pos = m.index + m[0].length;
            }
            if (pos < piece.length)
                next.push(piece.slice(pos));
        }
        pieces = next;
    }
    return pieces;
}

/** Gets a regex matching any of `literals`, longest first so that a token is not matched by a prefix of it. */
function makeAlternation(literals: string[]): RegExp | undefined {
    if (!literals.length)
        return undefined;
    const sorted = [...literals].sort((a, b) => b.length - a.length);
    return new RegExp(sorted.map(s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|'), 'g');
}

interface Pair { rank: number; i: number; left: string; right: string }

/** A binary heap of symbol pairs ordered by rank, then by position. */
class MinHeap {
    private readonly items: Pair[] = [];

    get size() { return this.items.length; }

    push(item: Pair) {
        const a = this.items;
        a.push(item);
        for (let i = a.length - 1; i > 0;) {
            const parent = (i - 1) >> 1;
            if (!isLess(a[i], a[parent]))
                break;
            [a[i], a[parent]] = [a[parent], a[i]];
            i = parent;
        }
    }

    pop(): Pair {
        const a = this.items, top = a[0], last = a.pop()!;
        if (a.length) {
            a[0] = last;
            for (let i = 0; ;) {
                const l = 2 * i + 1, r = l + 1;
                let m = i;
                if (l < a.length && isLess(a[l], a[m]))
                    m = l;
                if (r < a.length && isLess(a[r], a[m]))
                    m = r;
                if (m === i)
                    break;
                [a[i], a[m]] = [a[m], a[i]];
                i = m;
            }
        }
        return top;
    }
}

function isLess(a: Pair, b: Pair) {
    return a.rank < b.rank || (a.rank === b.rank && a.i < b.i);
}

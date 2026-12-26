/**
 *  Writes a model's tokenizer from its GGUF metadata into a pack's `tokenizer/` folder, which the server reads
 *  (chat/tokenizer.ts) so that it never opens the model's weight files for it. A port of the deleted Python tools:
 *  terminal/tools/strata_tokenizer.py's `extract` for the Qwen models and the `write_tokenizer` of
 *  terminal/tools/dsv41/pack_gguf.py for DeepSeek; the files are byte for byte theirs, except that lines end in LF
 *  on every system (Python wrote CRLF on Windows).  Mistral's and Glimmer's files are like
 *  DeepSeek's.
 */
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';

import type { GgufValue } from './gguf.ts';
import { formatPythonJson } from './python-format.ts';

/** Writes the tokenizer of the model whose GGUF metadata is `metadata` into `folder`: vocab.json (token → id),
 *  merges.txt, token_type.json, tokenizer.json (the pre-tokenizer and the special ids) and chat_template.jinja.
 *  Throws if the metadata holds no byte-level BPE tokenizer the server can run. */
export async function writeTokenizer(metadata: Record<string, GgufValue>, folder: string): Promise<void> {
    const arch = metadata['general.architecture'], isDeepSeek = arch === 'deepseek41';
    const rule = isDeepSeek ? 'deepseek3' : PLAIN_RULES[String(arch)], isQwen = !rule;
    const tokens = getStrings(metadata, 'tokenizer.ggml.tokens');
    const ids = new Map(tokens.map((t, i) => [t, i]));
    if (ids.size !== tokens.length)
        throw new Error(`The model's vocabulary has duplicate tokens: ${tokens.length} entries, ${ids.size} unique.`);
    const template = metadata['tokenizer.chat_template'];
    // (DeepSeek's old fallback template lost the tools and later system instructions, so there is none)
    if (!isQwen && !template)
        throw new Error('The model has no chat template (tokenizer.chat_template).');
    const merges = isDeepSeek ? getStrings(metadata, 'tokenizer.ggml.merges', [])
        : rankMerges(getStrings(metadata, 'tokenizer.ggml.merges'), ids);
    const types = metadata['tokenizer.ggml.token_type'];
    const settings = isQwen ? getQwenSettings(metadata, tokens.length, merges.length)
        : getPlainSettings(metadata, rule);
    const write = (name: string, text: string) => writeFile(path.join(folder, name), text);
    await mkdir(folder, { recursive: true });
    await Promise.all([
        write('vocab.json', formatPythonJson(ids, { ascii: false })),
        write('merges.txt', merges.join('\n')),
        write('token_type.json', formatPythonJson(Array.isArray(types) ? types : tokens.map(() => 1))),
        write('tokenizer.json', formatPythonJson(settings, { indent: 1, ascii: isDeepSeek })),
        ...(typeof template === 'string' && template ? [write('chat_template.jinja', template)] : []),
    ]);
}

/** The rule that splits the text of each architecture besides the Qwen and DeepSeek models. */
const PLAIN_RULES: Readonly<Record<string, string>> = { 'nemochonk': 'tekken-num3', 'muse-glimmer': 'inkling2' };

/** The `qwen35` pre-tokenizer's pattern as Python's `regex` module spells it. tokenizer.json carries it so that a
 *  reader need not derive it; chat/tokenizer.ts has its own JavaScript spelling. */
const QWEN35_PATTERN = String.raw`(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])`
    + String.raw`|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`;

/** Gets tokenizer.json's content for a Qwen model, checking that its tokenizer is one the server runs. */
function getQwenSettings(metadata: Record<string, GgufValue>, vocabSize: number, mergeCount: number) {
    const model = metadata['tokenizer.ggml.model'];
    if (model !== 'gpt2')
        throw new Error(`Expected a byte-level BPE tokenizer (model "gpt2"), but the model's is "${model}".`);
    const pre = String(metadata['tokenizer.ggml.pre'] ?? 'qwen35');
    if (!['', 'qwen35', 'qwen4'].includes(pre) && !pre.startsWith('deepseek'))
        throw new Error(`This model splits text with a rule Strataq doesn't have yet (${pre}).`);
    const specialIds = Object.fromEntries(Object.entries(metadata)
        .filter(([k]) => k.startsWith('tokenizer.ggml.') && k.endsWith('_token_id')).map(([k, v]) => [k, Number(v)]));
    return {
        model: 'gpt2', pre, vocab_size: vocabSize, n_merges: mergeCount, special_ids: specialIds,
        add_bos_token: false, pre_pattern: QWEN35_PATTERN,
        pre_pattern_source: '.ref/llama.cpp src/llama-vocab.cpp L396 (LLAMA_VOCAB_PRE_TYPE_QWEN35)',
    };
}

/** Gets tokenizer.json's content for a DeepSeek, Mistral or Glimmer model, whose text the rule `pre` splits. */
function getPlainSettings(metadata: Record<string, GgufValue>, pre: string) {
    const own = String(metadata['tokenizer.ggml.pre']);
    if (pre !== 'deepseek3' && own !== pre)
        throw new Error(`This model splits text with a rule Strataq doesn't have yet (${own}).`);
    const id = (role: string, otherwise: number) => Number(metadata[`tokenizer.ggml.${role}_token_id`] ?? otherwise);
    return { pre, special_ids: { bos: id('bos', 0), eos: id('eos', 1), pad: id('padding', 2) } };
}

/** Gets the merges in rank order, checking that each is a pair of tokens in the vocabulary `ids`. A merge listed
 *  twice keeps its first place among the pairs and the rank of its last listing, as the reference tokenizer
 *  ranked them. */
function rankMerges(merges: string[], ids: ReadonlyMap<string, number>): string[] {
    const ranks = new Map<string, number>();
    merges.forEach((m, i) => {
        const parts = m.split(' ');
        if (parts.length !== 2 || !ids.has(parts[0]) || !ids.has(parts[1]))
            throw new Error(`Merge ${i} of the model's tokenizer is not a pair of its tokens: ${JSON.stringify(m)}`);
        ranks.set(m, i);
    });
    return [...ranks].sort((a, b) => a[1] - b[1]).map(([m]) => m);
}

/** Gets a metadata value that is a list of strings; throws if it is missing and there is no `otherwise`. */
function getStrings(metadata: Record<string, GgufValue>, key: string, otherwise?: string[]): string[] {
    const value = metadata[key] ?? otherwise;
    if (!Array.isArray(value) || value.some(v => typeof v !== 'string'))
        throw new Error(`The model's GGUF has no ${key}, so it does not carry a tokenizer.`);
    return value as string[];
}

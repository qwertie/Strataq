import { type EngineSetting, type LiveValues } from './engine-types.ts';
import { formatBytesPrecisely } from './format.ts';
import { getConversationSizes, MODEL_NAMES, type ConversationSizes, type SizedModel } from './model-sizes.ts';
import { type ModelFamily } from './model-configs.ts';

/**
 *  An engine setting that a model configuration or the live settings panel can change: how it is shown, which engine
 *  flag sets it at start, and whether it can change while the model runs.
 */
export interface SettingInfo {
    /** Engine flag that sets it at start, e.g. `--max-context`. */
    flag: string;
    /** True if it can change while the model runs: `CHANGE_SETTINGS` takes it, and the engine reports it, by its
     *  name (getSettingName). */
    live?: boolean;
    label: string;
    /** What it does, shown in an InfoTip. A function gets the live values and the model's conversation sizes, if
     *  known, for help that quotes them. */
    help: string | ((s: LiveValues, sizes?: ConversationSizes) => string);
    /** A table shown below the help, for one model if one is chosen (otherwise for all). */
    helpTable?: (model?: SizedModel) => HelpTable;
    /** `switch`: a flag with the value on/off; `flag`: a flag that is present or absent; `file`, `folder`: a
     *  path; `int-list`: whole numbers separated by commas. */
    kind: 'int' | 'number' | 'switch' | 'flag' | 'file' | 'folder' | 'text' | 'words' | 'int-list';
    /** The choices of a `words` setting: the value and its label. */
    words?: readonly (readonly [string, string])[];
    /** The choice a `words` setting's flag given without a value means, if the engine takes it bare. */
    bare?: string;
    unit?: string;
    min?: number | ((s: LiveValues) => number | undefined);
    max?: number | ((s: LiveValues) => number | undefined);
    /** Shown outside the "More settings" part of the model configuration editor. */
    basic?: boolean;
    /** The default of an engine option that the engine's `--list-settings` does not give (EngineSetting.default). */
    default?: string;
    /** Another setting's flag whose value in the model configuration is this one's default. */
    defaultFrom?: string;
    /** Shown in the empty box instead of the default. */
    placeholder?: string;
    /** Families whose engine takes it; all if absent. */
    families?: ModelFamily[];
    /** True if changing it trades answer quality for speed; the UI shows such settings last, under "Performance
     *  hacks" (SettingGroups). */
    risky?: boolean;
}

/** A table of figures in a setting's help: its column headings and its rows of cells. */
export interface HelpTable {
    head: readonly string[];
    rows: readonly (readonly string[])[];
}

/** Explains the choices of the draft acceptance rule. */
const DRAFT_RULE_HELP = 'Which of the drafter\'s guessed words an answer keeps. At temperature 0 all options give the '
    + 'same answers. Exact keeps a guess only when it is the word the model would pick anyway, so answers are word '
    + 'for word the same as without guessing. Speculative sampling keeps more guesses; each word is exactly as likely '
    + 'as without guessing. Typical acceptance also keeps a guess the model finds likely enough. Lower temperature '
    + 'keeps a guess the model finds at least as likely as the word it picked. Top N% also keeps a guess among the '
    + 'model\'s likeliest words that together hold N% of its probability. Options marked * change the output '
    + 'distribution.';

/** Explains what the three expert skips have in common; the start of their help. */
const EXPERT_SKIP_HELP = 'In each layer the model picks several experts for each token. An expert that is not in the '
    + 'GPU may be left out (neither read nor computed) when these settings let every token of the step that picked it '
    + 'go without it; the others keep their original weights. This speeds up decoding when experts are missing from '
    + 'the GPU, and changes the answers. It does nothing while every expert is in the GPU, or while the GPU has free '
    + 'room for more: then the expert is used and brought into the GPU. A left-out expert still counts as used when '
    + 'the GPU chooses which experts to keep.';

/** Tokens of the example in the help of the SSD's room for paused conversations. */
const EXAMPLE_TOKENS = 500_000;

/** Every setting Strataq shows, basic ones first, then in the order of the editor's advanced part. */
export const SETTINGS: readonly SettingInfo[] = [
    {
        flag: '--pack', label: 'Model pack folder', kind: 'folder', basic: true,
        help: 'The folder made from the model for Strata: its converted weights, expert layout and tokenizer.',
    },
    {
        flag: '--native', label: 'Model file (GGUF)', kind: 'file', basic: true, families: ['qwen'],
        help: 'The model\'s first GGUF file (the one named …-00001-of-0000N.gguf).',
    },
    {
        flag: '--max-context', label: 'Per-conversation token limit (max)', kind: 'int', unit: 'tokens', basic: true,
        min: 256,
        help: 'The longest conversation allowed (in tokens, which are words or parts of words). This limit cannot '
            + 'be raised while the model is loaded because it requires a little fixed memory per token (see table); '
            + '"Per-conversation token limit (live)" can lower it while the model runs. '
            + 'However, the vast majority of conversation memory is not reserved until it is needed, so you can '
            + 'use a larger number here than you could on other engines that preallocate memory for the maximum '
            + 'conversation size.',
        helpTable: model => ({
            head: ['Model', 'Context storage', 'Fixed memory per 1000 tokens', 'Per 1000 tokens dynamic',
                'Per conversation'],
            rows: getConversationSizes(model).map(s => [
                MODEL_NAMES[s.model], s.kv ?? '(no choice)',
                formatBytesPrecisely(s.perMaxToken && s.perMaxToken * 1000),
                formatBytesPrecisely(s.perToken && s.perToken * 1000),
                formatBytesPrecisely(s.perConversation)]),
        }),
    },
    {
        flag: '--kv', label: 'Context storage quality', kind: 'words', families: ['qwen'], basic: true,
        default: 'fp16',
        words: [
            ['fp16', 'fp16 (exact)'], ['int8', 'int8 (half the memory)'], ['k8v4', 'k8v4'],
            ['q4_0', 'q4_0 (not recommended)'],
        ],
        help: 'How the attention keys and values of each conversation are stored. int8 takes half the memory of '
            + 'fp16; k8v4 keeps keys at int8 and values at 4 bits; q4_0 takes half the memory of int8 (not '
            + 'recommended).',
    },
    {
        flag: '--max-context-live', live: true, label: 'Per-conversation token limit (live)', kind: 'int',
        unit: 'tokens', min: 1, max: s => getNumber(s.context_capacity), defaultFrom: '--max-context',
        help: s => 'The longest a conversation may get. It can change while the model runs, up to "Per-conversation '
            + 'token limit (max)"' + (s.context_capacity ? ` (${fmt(s.context_capacity)} tokens)` : '') + ', which '
            + 'is also its default; a larger value acts as that. To go higher, raise the max and reload the model.',
    },
    {
        flag: '--ple-gguf', label: 'PLE table file', kind: 'file', families: ['qwen'],
        help: 'The model\'s second GGUF file, which holds its per-layer token table.',
    },
    {
        flag: '--mtp', label: 'Drafter (MTP) folder', kind: 'folder', families: ['qwen'],
        placeholder: 'found with the model',
        help: 'Folder of the multi-token-prediction layer, which guesses several tokens ahead to speed up answers. '
            + 'Normally left blank: Strataq then finds the drafter with the model (inside its GGUF file, or a '
            + 'drafter file in its folder or in a "-shared" folder beside it) and prepares it in the model\'s pack.',
    },
    {
        flag: '--gpu-mib', live: true, label: 'GPU pool size (MiB)', kind: 'int-list',
        help: 'Size of the main graphics memory allocation. Used for dense weights, experts, conversations, prompt '
            + 'processing and the drafter. With the model split over several GPUs, give one size per GPU, separated '
            + 'by commas. Drag a GPU bar\'s divider on the Monitor tab to change it while the model runs.',
    },
    {
        flag: '--ram-mib', live: true, label: 'RAM pool size (MiB)', kind: 'int', min: 0,
        help: 'System memory the engine\'s pool takes for experts that do not fit in the GPU and for paused '
            + 'conversations.',
    },
    {
        flag: '--vram-reserve-mib', live: true, label: 'Reserve free VRAM', kind: 'int', unit: 'MiB',
        min: 0,
        help: 'Graphics memory left free on each GPU for other programs and for the engine\'s buffers outside the '
            + 'pools. If the GPU pool size is too large to leave this reserve, you get a smaller pool than you asked '
            + 'for. A change applies when a pool next grows. A Qwen model\'s picture reader is a separate program that '
            + 'starts with the first picture and takes graphics memory outside the pool; if it cannot start on the '
            + 'GPU, it reads pictures on the CPU instead.',
    },
    {
        flag: '--concurrent', live: true, label: 'Conversations at once', kind: 'int', min: 1,
        max: s => minOf(s.slots, s.rows, s['vram-conversations']),
        help: s => 'Most conversations generating in one step. Each uses at least one row. '
            + (s.slots != null ? `The engine supports up to ${fmt(s.slots)}. ` : '')
            + 'Also limited by "Rows per step" and "Max conversations in VRAM".',
    },
    {
        flag: '--rows', live: true, label: 'Rows per step', kind: 'int', min: s => getNumber(s.concurrent) ?? 1, max: 8,
        help: 'Most tokens computed in each pass through the model. More rows can raise throughput but need more '
            + 'experts at once, so the more VRAM and RAM you have, the more rows you can afford.',
    },
    {
        flag: '--vram-conversations', live: true, label: 'Max conversations in VRAM', kind: 'int',
        min: 1,
        max: s => getNumber(s.slots),
        help: 'Limits active conversations and idle GPU caches together. Extra conversations wait, or are paused to '
            + 'RAM or SSD; higher-priority requests run first.',
    },
    {
        flag: '--tokens-max', live: true, label: 'Max conversation tokens (all)', kind: 'int', unit: 'tokens',
        min: s => getNumber(s['tokens-min']) ?? 0, defaultFrom: '--max-context',
        help: s => 'The GPU token budget shared by all conversations. '
            + (s.token_bytes ? `Each token takes about ${fmt(s.token_bytes)} bytes. ` : '')
            + 'If the largest two conversations do not fit, only one can run at a time.',
    },
    {
        flag: '--tokens-min', live: true, label: 'Min conversation tokens', kind: 'int', unit: 'tokens',
        min: 0,
        max: s => getNumber(s['tokens-max']),
        help: 'GPU memory always kept for conversations (shared by all), in tokens.',
    },
    {
        flag: '--conversation-idle-seconds', live: true,
        label: 'Idle conversation eviction age',
        kind: 'int', unit: 's', min: 0,
        help: 'Idle GPU conversations at least this old may move to RAM or SSD when experts or another conversation '
            + 'need the space. Age alone evicts nothing.',
    },
    {
        flag: '--decode-share-percent', live: true, label: 'Decoding while a prompt is read',
        kind: 'int', unit: '%', min: 0,
        help: 'While a prompt is read, answering conversations get this percentage of each reading turn\'s time. 0 '
            + 'makes them wait for the whole prompt. On a GPU of 12 GB or less, try 0.',
    },
    {
        flag: '--prompt-turn-ms', live: true, label: 'Prompt reading turn', kind: 'int', unit: 'ms',
        min: 0,
        help: 'The least time a prompt is read before answering conversations get their turn. 0 means one chunk.',
    },
    {
        flag: '--prefill-chunk', live: true, label: 'Max prompt chunk', kind: 'int', unit: 'tokens', min: 256,
        help: 'Most prompt tokens read in one pass through the model. Larger chunks read long prompts with fewer '
            + 'expert reads but borrow more of the pools\' memory. "auto" in a model configuration file lets the '
            + 'engine choose.',
    },
    {
        flag: '--lookahead', live: true, label: 'Max lookahead', kind: 'int', min: 0,
        max: s => (getNumber(s.rows) ?? 1) - 1,
        help: 'Most tokens the drafter guesses ahead for each conversation, within the rows that are free.',
    },
    {
        flag: '--drafter', live: true, label: 'Drafter', kind: 'words',
        words: [['off', 'Off'], ['on', 'On'], ['auto', 'Automatic']],
        help: 'Multi-token prediction: guesses tokens ahead using rows that conversations are not using, which can '
            + 'speed up answers. Automatic (the default) loads the drafter while a row is free for guesses and the '
            + 'GPU memory setting is more than 20% of the model\'s weights, and gives its memory to the experts '
            + 'otherwise. It decides before the first answer, then after 50 tokens of a change.',
    },
    {
        flag: '--draft-rule', live: true, label: 'Draft acceptance', kind: 'words', help: DRAFT_RULE_HELP,
        words: [['exact', 'Exact'], ['speculative', 'Speculative sampling'], ['typical', 'Typical acceptance *'],
            ['lower-temperature', 'Lower temperature *'], ['top-90', 'Top 90% *']],
    },
    {
        flag: '--draft-confidence-pct', live: true, label: 'Min draft confidence per token',
        kind: 'int', unit: '%', min: 0, max: 100,
        help: 'The drafter stops guessing before a guess it is less sure of than this. 0 turns the limit off.',
    },
    {
        flag: '--draft-cumulative-pct', live: true, label: 'Min draft confidence (all)', kind: 'int',
        unit: '%', min: 0, max: 100,
        help: 'The drafter stops before the guess that brings its confidence in all guesses together below this.',
    },
    {
        flag: '--suffix-draft', live: true, label: 'Suffix drafting', kind: 'int', min: 0,
        families: ['qwen'],
        help: 'Guess from an earlier repeat of the last N or more tokens of the conversation (0: off).',
    },
    {
        flag: '--lookup-chain', live: true, label: 'Lookup chain', kind: 'int', min: 0, families: ['qwen'],
        help: 'After the drafter\'s guesses, add up to this many guesses from earlier text that continue them '
            + '(0: off).',
    },
    {
        flag: '--ssd-pause-mib', live: true, label: 'Max SSD space for paused conversations (MiB)', kind: 'int',
        min: 0,
        help: (s, sizes) => {
            const perToken = getNumber(s.token_bytes) ?? sizes?.perToken;
            const perConversation = getNumber(s.conversation_bytes) ?? sizes?.perConversation ?? 0;
            const mib = perToken && Math.ceil((EXAMPLE_TOKENS * perToken * 1.001 + perConversation) / 2 ** 20);
            return 'Disk space conversations may be paused to when VRAM and RAM are full.' + (mib
                ? ` Example: ${fmt(mib)} MiB is enough to store ${fmt(EXAMPLE_TOKENS)} tokens (in one conversation).`
                : '');
        },
    },
    {
        flag: '--save-on-shutdown', live: true, label: 'Save conversations on shutdown', kind: 'switch',
        help: 'When the model stops, conversations are written to the SSD (most recent first, up to the SSD '
            + 'allowance) and the next start picks them up. Stopping takes a few seconds longer.',
    },
    {
        flag: '--copy-back', live: true, label: 'Experts the GPU evicts', kind: 'words',
        words: [['off', 'Dropped (read from the SSD again)'], ['on', 'Copied back to RAM'],
            ['auto', 'Copied back to RAM if faster']],
        help: 'What becomes of an expert the GPU gives up to make room.',
    },
    {
        flag: '--expert-half-life', live: true, label: 'Expert popularity half-life', kind: 'int',
        unit: 'steps', min: 0,
        help: 'How quickly the GPU forgets which experts were used: after this many steps a use counts half. 0 never '
            + 'forgets.',
    },
    {
        flag: '--adapt-overlap', live: true, label: 'Move experts while decoding', kind: 'switch',
        help: 'The GPU\'s memory keeps the experts used most and swaps in others as use changes. When this is on, '
            + 'those swaps are copied while the next words are worked out, instead of the work waiting for them. '
            + 'Answers stay the same.',
    },
    {
        flag: '--batch-groups', live: true, label: 'Batch groups', kind: 'int', min: 0,
        help: 'With the model split over several GPUs, conversations decoding together can split into groups so '
            + 'that the GPUs work on different groups at once. 1: off; 0: automatic.',
    },
    {
        flag: '--expert-skip-hack', live: true, label: 'Experts a token may skip', kind: 'int',
        min: s => -(getNumber(s.expert_skip_hack_max) ?? 9) - 1, max: s => getNumber(s.expert_skip_hack_max) ?? 9,
        risky: true,
        help: EXPERT_SKIP_HELP + ' This many of each token\'s lowest-ranked experts may be left out. With '
            + 'Qwen3.8-Flash-Next we recommend at most 3 (the top 7 of its 10 always used). At 3, the most likely '
            + 'next token matched a run without skipping 97.5-98.2% of the time (top-1 agreement; perplexity '
            + 'x1.005-1.011), measured with engine 0.1.42 on 28 chat prompts on an RTX 3060 12 GB (IQ3_XXS) and an '
            + 'RTX A4000 16 GB (Q2_0). A negative number -R keeps each token\'s top R experts instead (-7 is 3 '
            + 'here); --route-tail-skip R is its older form. 0: off.',
    },
    {
        flag: '--expert-drop-pct-hack', live: true, label: 'Skip experts under (% of weight)',
        kind: 'int', unit: '%', min: 0, max: 100, risky: true,
        help: EXPERT_SKIP_HELP + ' An expert may be left out when its share of the token\'s weight is below this '
            + 'percent. 0: off.',
    },
    {
        flag: '--disk-skip-hack', live: true, label: 'Experts a token may skip from the SSD',
        kind: 'int', min: 0, max: s => getNumber(s.expert_skip_hack_max) ?? 9, risky: true,
        help: EXPERT_SKIP_HELP + ' Like "Experts a token may skip", for the experts that would be read from the SSD '
            + 'because neither the GPU nor the RAM holds them: those reads are the slowest. 0: off.',
    },
    {
        flag: '--route-prior-pct', live: true, label: 'Bias toward loaded experts', kind: 'int',
        unit: '%',
        min: 0, max: 10000, risky: true,
        help: 'Experts already in the GPU count as this many percent more likely when experts are chosen. It can '
            + 'speed up a GPU that holds few experts (Qwen3.8-Flash-Next on an RTX 3060 12 GB, IQ3_XXS, 348%: decode '
            + '+15% on a story, +37% on code), but long agent sessions repeated themselves and solved fewer tasks in '
            + 'our checks. 0: off.',
    },
    {
        flag: '--step-profile', live: true, label: 'Log each step\'s timing', kind: 'switch',
        help: 'Writes the host times of each decode step to the model\'s log. The log grows quickly. The log is the '
            + 'model configuration\'s "Log file", or else <name>.log in Strataq\'s logs folder: the checkout\'s logs '
            + 'folder when Strataq runs from a checkout, otherwise the logs folder in its data folder.',
    },
    {
        flag: '--ds4-async-t', label: 'Largest window on the async path', kind: 'int', unit: 'rows', min: 1,
        families: ['deepseek41'],
        help: 'Decode windows of up to this many rows run on the asynchronous path; larger ones run synchronously. '
            + 'Default 8. On a Strix Halo (Ryzen AI Max+ 395, 128 GB) with the 2.00 bpw pack, 4 decoded 256-token '
            + 'code answers 31% faster (20.1-21.3 against 15.9-16.3 tok/s, greedy), measured with engine 0.1.51 on '
            + '2026-10-25. The answers are the same; only the scheduling changes.',
    },
    {
        flag: '--expert-profile', label: 'Expert profile file', kind: 'file', placeholder: 'chosen by Strataq',
        help: 'Fills the GPU with the experts this profile lists at start, instead of learning them from use. '
            + 'Default: for a Qwen model, the profile its engine learned from your use and saved in the model\'s '
            + 'pack (strataq-packs/<model>/expert-profile.bin), or before the first save, the profile for Qwen3.8 '
            + 'in Strataq\'s data folder if it fits the model; for DeepSeek, the profile in its pack, which Strataq '
            + 'copies there from its data/dsv41 folder.',
    },
    {
        flag: '--vision', label: 'Read pictures', kind: 'switch', default: 'on',
        help: 'Lets the model read pictures in messages; on unless set to off. A Qwen model needs the file of its '
            + 'picture reader (mmproj-....gguf) beside the model or in the folder above, and the picture reader '
            + 'program (strata-vision) built. DeepSeek reads pictures itself, with the same file beside it.',
    },
];

/** Gets how the model configuration editor shows a setting of the engine's own list that the catalog does not
 *  describe: by its name, with the engine's doc. A switch is written 1 or 0, as the engine reads it. */
export function getEngineSettingInfo(e: EngineSetting): SettingInfo {
    return { flag: `--${e.name}`, label: e.name, help: e.doc, kind: e.kind === 'switch' ? 'words' : e.kind,
        ...(e.kind === 'switch' ? { words: [['1', 'On'], ['0', 'Off']], bare: '1' } : {}) };
}

/** Tells whether the engine of model family `family` takes setting `s`. */
export function isForFamily(s: SettingInfo, family: ModelFamily): boolean {
    return !s.families || s.families.includes(family);
}

/** Gets the catalog entry for an engine flag. */
export function findSetting(flag: string): SettingInfo | undefined {
    return SETTINGS.find(s => s.flag === flag);
}

/** Gets the name of setting `s` in the engine's list (`max-context` for `--max-context`), by which the engine
 *  reports it and `CHANGE_SETTINGS` takes it. */
export function getSettingName(s: SettingInfo): string {
    return s.flag.slice(2);
}

/** Gets a setting's help text for the current live values and the model's conversation sizes. */
export function getHelp(setting: SettingInfo, values: LiveValues = {}, sizes?: ConversationSizes): string {
    return typeof setting.help === 'function' ? setting.help(values, sizes) : setting.help;
}

/** Gets a bound of a setting for the current live values. */
export function getBound(bound: SettingInfo['min'], values: LiveValues = {}): number | undefined {
    return typeof bound === 'function' ? bound(values) : bound;
}

/** Tells whether a setting's value is whole numbers separated by commas, as an `int-list` setting takes. */
export function isIntList(value: string | true): boolean {
    return value !== true && /^\d+(?:,\d+)*$/.test(value);
}

/** Gets a reported value if it is a number. */
export function getNumber(v: number | string | undefined): number | undefined {
    return typeof v === 'number' ? v : undefined;
}

function minOf(...values: (number | string | undefined)[]) {
    const numbers = values.filter(v => typeof v === 'number');
    return numbers.length ? Math.min(...numbers) : undefined;
}

function fmt(v: number | string | undefined) {
    return typeof v === 'number' ? v.toLocaleString('en-US') : String(v);
}

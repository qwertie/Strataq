import { type EngineSetting, type LiveValues } from './engine-types.ts';
import { formatBytesPrecisely } from './format.ts';
import { getConversationSizes, MODEL_NAMES, type ConversationSizes, type SizedModel } from './model-sizes.ts';
import { type ModelFamily } from './model-configs.ts';
import { t } from './translation.ts';

/**
 *  An engine setting that a model configuration or the live settings panel can change: how it is shown, which engine
 *  flag sets it at start, and whether it can change while the model runs.
 */
export interface SettingInfo {
    /** Engine flag that sets it at start, e.g. `--max-context`. */
    flag: string;
    /** True if it can change while the model runs: `set` takes it, and the engine reports it, by its
     *  name (getSettingName). */
    live?: boolean;
    label: string;
    /** What it does, shown in an InfoTip with its line breaks. A function gets the live values and the model's
     *  conversation sizes, if known, for help that quotes them. */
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
    /** For an `int-list` setting: the most each number may be, in order; the last serves the numbers beyond it. */
    maxEach?: (s: LiveValues) => readonly number[] | undefined;
    /** For an `int-list` setting: the least each number may be, as `maxEach` gives the most. */
    minEach?: (s: LiveValues) => readonly number[] | undefined;
    /** Name of the live measurement to compare with this setting, e.g. `ram_mib_actual`. The field marks a
     *  difference and shows the measurement in its help. */
    actual?: string;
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
const DRAFT_RULE_HELP = t('Which of the drafter\'s guessed words an answer keeps. At temperature 0 all options '
    + 'give the same answers. Exact keeps a guess only when it is the word the model would pick anyway, so answers '
    + 'are word for word the same as without guessing. Speculative sampling keeps more guesses; each word is '
    + 'exactly as likely as without guessing. Typical acceptance also keeps a guess the model finds likely enough. '
    + 'Lower temperature keeps a guess the model finds at least as likely as the word it picked. Top N% also keeps a guess among the '
    + 'model\'s likeliest words that together hold N% of its probability. Options marked * change the output '
    + 'distribution.', 'setting.draft-rule');

/** Explains what the three expert skips have in common; the end of their help (getExpertSkipHelp). */
const EXPERT_SKIP_HELP = t('How skipping experts works:\n'
    + '• In each layer the model picks several experts for each token. An expert that is not in the GPU may be left '
    + 'out (neither read nor computed) when these settings let every token of the step that picked it go without it. '
    + 'The experts that are used keep their original weights.\n'
    + '• This speeds up decoding while experts are missing from the GPU, and changes the answers.\n'
    + '• It does nothing while every expert is in the GPU, or while the GPU has free room for more: then the expert '
    + 'is used and brought into the GPU.\n'
    + '• A left-out expert still counts as used when the GPU chooses which experts to keep.', 'setting.expert-skips');

/** Tokens of the example in the help of the SSD's room for paused conversations. */
const EXAMPLE_TOKENS = 500_000;

/** The families whose engines take the settings that strata-nemochonk and strata-glimmer do not have (yet). */
const QWEN_AND_DEEPSEEK: ModelFamily[] = ['qwen', 'deepseek41'];
/** The families whose models read pictures. */
const WITH_PICTURES: ModelFamily[] = ['qwen', 'deepseek41', 'nemochonk'];
/** The families whose models have experts. */
const WITH_EXPERTS: ModelFamily[] = ['qwen', 'deepseek41', 'nemochonk'];
/** The families whose engines have a drafter. */
const WITH_DRAFTER = WITH_EXPERTS;

/** Every setting Strataq shows, in the order the model configuration editor (`basic` ones at the top, the rest under
 *  "More settings") and the Tuning page show them. */
export const SETTINGS: readonly SettingInfo[] = [
    {
        flag: '--pack', label: t('Model pack folder'), kind: 'folder', basic: true,
        help: t('The folder made from the model for Strata: its converted weights, expert layout and tokenizer.',
            'setting.pack'),
    },
    {
        flag: '--native', label: t('Model file (GGUF)'), kind: 'file', basic: true, families: ['qwen'],
        help: t('The model\'s first GGUF file (the one named …-00001-of-0000N.gguf).', 'setting.native'),
    },
    {
        flag: '--max-context', label: t('Per-conversation token limit (max)'), kind: 'int', unit: t('tokens'),
        basic: true, min: 256,
        help: t('The longest conversation allowed (in tokens, which are words or parts of words). This limit cannot '
            + 'be raised while the model is loaded because it requires a little fixed memory per token (see table); '
            + '"Per-conversation token limit (live)" can lower it while the model runs. '
            + 'However, the vast majority of conversation memory is not reserved until it is needed, so you can '
            + 'use a larger number here than you could on other engines that preallocate memory for the maximum '
            + 'conversation size.', 'setting.max-context'),
        helpTable: model => ({
            head: [t('Model'), t('Context storage'), t('Fixed memory per 1000 tokens'), t('Per 1000 tokens dynamic'),
                t('Per conversation')],
            rows: getConversationSizes(model).map(s => [
                MODEL_NAMES[s.model], s.kv ?? t('(no choice)'),
                formatBytesPrecisely(s.perMaxToken && s.perMaxToken * 1000),
                formatBytesPrecisely(s.perToken && s.perToken * 1000),
                formatBytesPrecisely(s.perConversation)]),
        }),
    },
    {
        flag: '--kv', label: t('Context storage quality'), kind: 'words', families: ['qwen'], basic: true,
        default: 'fp16',
        words: [
            ['fp16', t('fp16 (exact)')], ['int8', t('int8 (half the memory)')], ['k8v4', 'k8v4'],
            ['q4_0', t('q4_0 (not recommended)')],
        ],
        help: t('How the attention keys and values of each conversation are stored. int8 takes half the memory of '
            + 'fp16; k8v4 keeps keys at int8 and values at 4 bits; q4_0 takes half the memory of int8 (not '
            + 'recommended).', 'setting.kv'),
    },
    {
        flag: '--keep-bf16', label: t('Keep 16-bit weights'), kind: 'switch', families: ['nemochonk'], default: 'off',
        help: t('Some model files store part of the weights in 16 bits (such as UD-Q8_K_XL). Normally Strataq turns '
            + 'those into 8 bits as the model loads, the way Unsloth\'s 8-bit files are made, which halves their memory '
            + 'and makes answers faster. Turn this on to use them as they are in the file.', 'setting.keep-bf16'),
    },
    {
        flag: '--max-context-live', live: true, label: t('Per-conversation token limit (live)'), kind: 'int',
        unit: t('tokens'), min: 1, max: s => getNumber(s.context_capacity), defaultFrom: '--max-context',
        help: s => (s.context_capacity
            ? t('The longest a conversation may get. It can change while the model runs, up to "Per-conversation '
                + 'token limit (max)" ({n} tokens), which is also its default; a larger value acts as that.',
                { n: fmt(s.context_capacity) }, 'setting.max-context-live')
            : t('The longest a conversation may get. It can change while the model runs, up to "Per-conversation '
                + 'token limit (max)", which is also its default; a larger value acts as that.',
                'setting.max-context-live-unknown'))
            + ' ' + t('To go higher, raise the max and reload the model.'),
    },
    {
        flag: '--tokens-max', live: true, label: t('Max tokens in all conversations'), kind: 'int',
        unit: t('tokens'), basic: true,
        min: s => getNumber(s['tokens-min']) ?? 0, defaultFrom: '--max-context',
        help: s => t('The GPU token budget shared by all conversations.')
            + (s.token_bytes ? ' ' + t('Each token takes about {n} bytes.', { n: fmt(s.token_bytes) }) : '')
            + ' ' + t('If the largest two conversations do not fit, only one can run at a time.'),
    },
    {
        flag: '--ple-gguf', label: t('PLE table file'), kind: 'file', families: ['qwen'],
        help: t('The model\'s second GGUF file, which holds its per-layer token table.', 'setting.ple-gguf'),
    },
    {
        flag: '--mtp', label: t('Drafter (MTP) folder'), kind: 'folder', families: ['qwen'],
        placeholder: t('found with the model'),
        help: t('Folder of the multi-token-prediction layer, which guesses several tokens ahead to speed up answers. '
            + 'Normally left blank: Strataq then finds the drafter with the model (inside its GGUF file, or a '
            + 'drafter file in its folder or in a "-shared" folder beside it) and prepares it in the model\'s pack.',
            'setting.mtp'),
    },
    {
        // (gpu_size_mib, ram_size_mib: the memories' sizes; gpu_smallest_mib, ram_smallest_mib: the smallest pools
        // the engine takes now; the Tuning page adds them, getMemorySizes)
        flag: '--gpu-mib', live: true, label: t('GPU pool size (MiB)'), kind: 'int-list', actual: 'gpu_mib_actual',
        minEach: s => getNumberList(s.gpu_smallest_mib), maxEach: s => getNumberList(s.gpu_size_mib),
        help: t('Size of the main graphics memory allocation. Used for dense weights, experts, conversations, prompt '
            + 'processing and the drafter. With the model split over several GPUs, give one size per GPU, separated '
            + 'by commas. Drag a GPU bar\'s divider on the Tuning page to change it while the model runs.',
            'setting.gpu-mib'),
    },
    {
        flag: '--ram-mib', live: true, label: t('RAM pool size (MiB)'), kind: 'int', actual: 'ram_mib_actual',
        min: s => getNumber(s.ram_smallest_mib) ?? 0, max: s => getNumber(s.ram_size_mib),
        help: t('System memory the engine\'s pool takes for experts that do not fit in the GPU and for paused '
            + 'conversations.', 'setting.ram-mib'),
    },
    {
        flag: '--vram-reserve-mib', live: true, label: t('Reserve free VRAM'), kind: 'int', unit: 'MiB',
        min: 0,
        help: t('Graphics memory left free on each GPU for other programs and for the engine\'s buffers outside the '
            + 'pools. If the GPU pool size is too large to leave this reserve, you get a smaller pool than you asked '
            + 'for. A change applies when a pool next grows. A Qwen or Mistral model\'s picture reader is a separate '
            + 'program that starts with the first picture and takes graphics memory outside the pool; if it cannot '
            + 'start on the GPU, it reads pictures on the CPU instead.', 'setting.vram-reserve-mib'),
    },
    {
        flag: '--concurrent', live: true, label: t('Conversations at once'), kind: 'int', min: 1,
        max: s => minOf(s.slots, s.rows, s['vram-conversations']),
        help: s => t('Most conversations generating in one step. Each uses at least one row.')
            + (s.slots != null ? ' ' + t('The engine supports up to {n}.', { n: fmt(s.slots) }) : '')
            + ' ' + t('Also limited by "Rows per step" and "Max conversations in VRAM".'),
    },
    {
        flag: '--rows', live: true, label: t('Rows per step'), kind: 'int', min: s => getNumber(s.concurrent) ?? 1,
        // (an engine that does not report its most rows is one of those that run 8)
        max: s => getNumber(s.rows_capacity) ?? 8,
        help: t('Most tokens computed in each pass through the model. More rows can raise throughput but need more '
            + 'experts at once, so the more VRAM and RAM you have, the more rows you can afford.', 'setting.rows'),
    },
    {
        flag: '--vram-conversations', live: true, label: t('Max conversations in VRAM'), kind: 'int',
        min: 1,
        max: s => getNumber(s.slots),
        help: t('Limits active conversations and idle GPU caches together. Extra conversations wait, or are paused to '
            + 'RAM or SSD; higher-priority requests run first.', 'setting.vram-conversations'),
    },
    {
        flag: '--tokens-min', live: true, label: t('Min conversation tokens'), kind: 'int', unit: t('tokens'),
        min: 0,
        max: s => getNumber(s['tokens-max']),
        help: t('GPU memory always kept for conversations (shared by all), in tokens.', 'setting.tokens-min'),
    },
    {
        flag: '--conversation-idle-seconds', live: true,
        label: t('Idle conversation eviction age'),
        kind: 'int', unit: 's', min: 0,
        help: t('Idle GPU conversations at least this old may move to RAM or SSD when experts or another conversation '
            + 'need the space. Age alone evicts nothing.', 'setting.conversation-idle-seconds'),
    },
    {
        flag: '--decode-share-percent', live: true, label: t('Decoding while a prompt is read'),
        kind: 'int', unit: '%', min: 0,
        help: t('While a prompt is read, answering conversations get this percentage of each reading turn\'s time. 0 '
            + 'makes them wait for the whole prompt. On a GPU of 12 GB or less, try 0.',
            'setting.decode-share-percent'),
    },
    {
        flag: '--prompt-turn-ms', live: true, label: t('Prompt reading turn'), kind: 'int', unit: 'ms',
        min: 0,
        help: t('The least time a prompt is read before answering conversations get their turn. 0 means one chunk.',
            'setting.prompt-turn-ms'),
    },
    {
        flag: '--prefill-chunk', live: true, label: t('Max prompt chunk'), kind: 'int', unit: t('tokens'), min: 256,
        help: t('Most prompt tokens read in one pass through the model. Larger chunks read long prompts with fewer '
            + 'expert reads but borrow more of the pools\' memory. "auto" in a model configuration file lets the '
            + 'engine choose.', 'setting.prefill-chunk'),
    },
    {
        flag: '--lookahead', live: true, label: t('Max lookahead'), kind: 'int', min: 0,
        families: WITH_DRAFTER,
        max: s => (getNumber(s.rows) ?? 1) - 1,
        help: t('The most tokens the drafter guesses ahead for each conversation, within the rows that are free.',
            'setting.lookahead'),
    },
    {
        flag: '--drafter', live: true, label: t('Drafter'), kind: 'words',
        families: WITH_DRAFTER,
        words: [['off', t('Off')], ['on', t('On')], ['auto', t('Automatic')]],
        help: t('Multi-token prediction: guesses tokens ahead using rows that conversations are not using, which can '
            + 'speed up answers. Automatic (the default) loads the drafter while a row is free for guesses and the '
            + 'GPU memory setting is more than 20% of the model\'s weights, and gives its memory to the experts '
            + 'otherwise. It decides before the first answer, then after 50 tokens of a change.', 'setting.drafter'),
    },
    {
        flag: '--draft-rule', live: true, label: t('Draft acceptance'), kind: 'words', help: DRAFT_RULE_HELP,
        families: WITH_DRAFTER,
        words: [['exact', t('Exact')], ['speculative', t('Speculative sampling')],
            ['typical', t('Typical acceptance *')], ['lower-temperature', t('Lower temperature *')],
            ['top-90', t('Top 90% *')]],
    },
    {
        flag: '--draft-confidence-pct', live: true, label: t('Min draft confidence per token'),
        families: WITH_DRAFTER,
        kind: 'int', unit: '%', min: 0, max: 100,
        help: t('The drafter stops guessing before a guess it is less sure of than this. 0 turns the limit off.',
            'setting.draft-confidence-pct'),
    },
    {
        flag: '--draft-cumulative-pct', live: true, label: t('Min draft confidence (all)'), kind: 'int',
        families: WITH_DRAFTER,
        unit: '%', min: 0, max: 100,
        help: t('The drafter stops before the guess that brings its confidence in all guesses together below this.',
            'setting.draft-cumulative-pct'),
    },
    {
        flag: '--suffix-draft', live: true, label: t('Suffix drafting'), kind: 'int', min: 0,
        families: ['qwen', 'nemochonk'],
        help: t('Guess from an earlier repeat of the last N or more tokens of the conversation, and how a table or list '
            + 'goes on (0: off).', 'setting.suffix-draft'),
    },
    {
        flag: '--lookup-rows', live: true, label: t('Max rows for suffix drafting'), kind: 'int', min: 1, max: 16,
        families: ['qwen', 'nemochonk'],
        help: t('The most rows a step may use to check suffix drafting\'s guesses while one conversation answers alone. '
            + 'The engine uses as many as pay off.', 'setting.lookup-rows'),
    },
    {
        flag: '--lookup-chain', live: true, label: t('Lookup chain'), kind: 'int', min: 0,
        families: ['qwen', 'nemochonk'],
        help: t('After the drafter\'s guesses, add up to this many guesses from earlier text that continue them '
            + '(0: off).', 'setting.lookup-chain'),
    },
    {
        flag: '--ssd-pause-mib', live: true, label: t('Max SSD space for paused conversations (MiB)'), kind: 'int',
        min: 0,
        help: (s, sizes) => {
            const perToken = getNumber(s.token_bytes) ?? sizes?.perToken;
            const perConversation = getNumber(s.conversation_bytes) ?? sizes?.perConversation ?? 0;
            const mib = perToken && Math.ceil((EXAMPLE_TOKENS * perToken * 1.001 + perConversation) / 2 ** 20);
            return t('Disk space conversations may be paused to when VRAM and RAM are full.', 'setting.ssd-pause-mib')
                + (mib ? ' ' + t('Example: {mib} MiB is enough to store {n} tokens (in one conversation).',
                    { mib: fmt(mib), n: fmt(EXAMPLE_TOKENS) }) : '');
        },
    },
    {
        flag: '--save-on-shutdown', live: true, label: t('Save conversations on shutdown'), kind: 'switch',
        help: t('When the model stops, conversations are written to the SSD (most recent first, up to the SSD '
            + 'allowance) and the next start picks them up. Stopping takes a few seconds longer.',
            'setting.save-on-shutdown'),
    },
    {
        flag: '--copy-back', live: true, label: t('Experts the GPU evicts'), kind: 'words',
        families: WITH_EXPERTS,
        words: [['off', t('Dropped (read from the SSD again)')], ['on', t('Copied back to RAM')],
            ['auto', t('Copied back to RAM if faster')]],
        help: t('What becomes of an expert the GPU gives up to make room.', 'setting.copy-back'),
    },
    {
        flag: '--expert-half-life', live: true, label: t('Expert popularity half-life'), kind: 'int',
        families: WITH_EXPERTS,
        unit: t('steps'), min: 0,
        help: t('How quickly the GPU forgets which experts were used: after this many steps a use counts half. 0 never '
            + 'forgets.', 'setting.expert-half-life'),
    },
    {
        flag: '--adapt-overlap', live: true, label: t('Move experts while decoding'), kind: 'switch',
        families: WITH_EXPERTS,
        help: t('The GPU\'s memory keeps the experts used most and swaps in others as use changes. When this is on, '
            + 'those swaps are copied while the next words are worked out, instead of the work waiting for them. '
            + 'Answers stay the same.', 'setting.adapt-overlap'),
    },
    {
        flag: '--batch-groups', live: true, label: t('Batch groups'), kind: 'int', min: 0,
        help: t('With the model split over several GPUs, conversations decoding together can split into groups so '
            + 'that the GPUs work on different groups at once. 1: off; 0: automatic.', 'setting.batch-groups'),
    },
    {
        flag: '--expert-skip-hack', live: true, label: t('Experts a token may skip'), kind: 'int',
        families: QWEN_AND_DEEPSEEK,
        min: s => -(getNumber(s.expert_skip_hack_max) ?? 9) - 1, max: s => getNumber(s.expert_skip_hack_max) ?? 9,
        risky: true,
        help: getExpertSkipHelp(t('How many of each token\'s lowest-ranked experts may be left out. 0: off.\n'
            + 'A negative number -R keeps each token\'s top R experts instead: with Qwen3.8-Flash-Next\'s 10 '
            + 'experts, -7 is the same as 3. --route-tail-skip R is its older form.\n\n'
            + 'With Qwen3.8-Flash-Next we recommend at most 3, so that its top 7 experts are always used. At 3, the '
            + 'most likely next token matched a run without skipping 97.5-98.2% of the time (top-1 agreement; '
            + 'perplexity x1.005-1.011). Measured with engine 0.1.42 on 28 chat prompts, on an RTX 3060 12 GB '
            + '(IQ3_XXS) and an RTX A4000 16 GB (Q2_0).', 'setting.expert-skip-hack')),
    },
    {
        flag: '--expert-drop-pct-hack', live: true, label: t('Skip experts under (% of weight)'),
        families: QWEN_AND_DEEPSEEK,
        kind: 'int', unit: '%', min: 0, max: 100, risky: true,
        help: getExpertSkipHelp(t('An expert may be left out when its share of the token\'s weight is below this '
            + 'percent. 0: off.', 'setting.expert-drop-pct-hack')),
    },
    {
        flag: '--disk-skip-hack', live: true, label: t('Experts a token may skip from the SSD'),
        families: QWEN_AND_DEEPSEEK,
        kind: 'int', min: 0, max: s => getNumber(s.expert_skip_hack_max) ?? 9, risky: true,
        help: getExpertSkipHelp(t('Like "Experts a token may skip", for the experts that would be read from the SSD '
            + 'because neither the GPU nor the RAM holds them: those reads are the slowest. 0: off.',
        'setting.disk-skip-hack')),
    },
    {
        flag: '--route-prior-pct', live: true, label: t('Bias toward loaded experts'), kind: 'int',
        families: QWEN_AND_DEEPSEEK,
        unit: '%',
        min: 0, max: 10000, risky: true,
        help: t('Experts already in the GPU count as this many percent more likely when experts are chosen. It can '
            + 'speed up a GPU that holds few experts (Qwen3.8-Flash-Next on an RTX 3060 12 GB, IQ3_XXS, 348%: decode '
            + '+15% on a story, +37% on code), but long agent sessions repeated themselves and solved fewer tasks in '
            + 'our checks. 0: off.', 'setting.route-prior-pct'),
    },
    {
        flag: '--step-profile', live: true, label: t('Log each step\'s timing'), kind: 'switch',
        help: t('Writes the host times of each decode step to the model\'s log. The log grows quickly. The log is the '
            + 'model configuration\'s "Log file", or else <name>.log in Strataq\'s logs folder: the checkout\'s logs '
            + 'folder when Strataq runs from a checkout, otherwise the logs folder in its data folder.',
            'setting.step-profile'),
    },
    {
        flag: '--ds4-async-t', label: t('Largest window on the async path'), kind: 'int', unit: t('rows'), min: 1,
        families: ['deepseek41'],
        help: t('Decode windows of up to this many rows run on the asynchronous path; larger ones run synchronously. '
            + 'Default 8. On a Strix Halo (Ryzen AI Max+ 395, 128 GB) with the 2.00 bpw pack, 4 decoded 256-token '
            + 'code answers 31% faster (20.1-21.3 against 15.9-16.3 tok/s, greedy), measured with engine 0.1.51 on '
            + '2026-10-25. The answers are the same; only the scheduling changes.', 'setting.ds4-async-t'),
    },
    {
        flag: '--expert-profile', label: t('Expert profile file'), kind: 'file', placeholder: t('chosen by Strataq'),
        families: QWEN_AND_DEEPSEEK,
        help: t('Fills the GPU with the experts this profile lists at start, instead of learning them from use. '
            + 'Default: for a Qwen model, the profile its engine learned from your use and saved in the model\'s '
            + 'pack (strataq-packs/<model>/expert-profile.bin), or before the first save, the profile for Qwen3.8 '
            + 'or Qwen4 in Strataq\'s data folder if it fits the model; for DeepSeek, the profile in its pack, which '
            + 'Strataq copies there from its data/dsv41 folder.', 'setting.expert-profile'),
    },
    {
        flag: '--vision', label: t('Read pictures'), kind: 'switch', default: 'on',
        families: WITH_PICTURES,
        help: t('Lets the model read pictures in messages; on unless set to off. A Qwen or Mistral model needs the '
            + 'file of its picture reader (mmproj-....gguf) beside the model or in the folder above, and the picture '
            + 'reader program (strata-vision) built. DeepSeek reads pictures itself, with the same file beside it.',
            'setting.vision'),
    },
];

/** Gets how the model configuration editor shows a setting of the engine's own list that the catalog does not
 *  describe: by its name, with the engine's doc. A switch is written 1 or 0, as the engine reads it. */
export function getEngineSettingInfo(e: EngineSetting): SettingInfo {
    return { flag: `--${e.name}`, label: e.name, help: e.doc, kind: e.kind === 'switch' ? 'words' : e.kind,
        ...(e.kind === 'switch' ? { words: [['1', t('On')], ['0', t('Off')]], bare: '1' } : {}) };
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
 *  reports it and `set` takes it. */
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

/** Gets the help of an expert skip: what it does (`own`), then what the three have in common. */
function getExpertSkipHelp(own: string) {
    return own + '\n\n' + EXPERT_SKIP_HELP;
}

/** Gets a reported list of numbers separated by commas (or one number) as numbers. */
function getNumberList(v: number | string | undefined) {
    return v == null ? undefined : String(v).split(',').map(Number);
}

function minOf(...values: (number | string | undefined)[]) {
    const numbers = values.filter(v => typeof v === 'number');
    return numbers.length ? Math.min(...numbers) : undefined;
}

function fmt(v: number | string | undefined) {
    return typeof v === 'number' ? v.toLocaleString('en-US') : String(v);
}

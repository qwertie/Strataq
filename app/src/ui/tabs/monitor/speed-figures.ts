import { type EngineStats } from '../../../base/engine-types.ts';
import { formatNumber } from '../../../base/format.ts';
import { type RequestSummary } from '../../../base/monitor-types.ts';
import { t } from '../../i18n.ts';

/** A figure in a Monitor card's right-hand column: its text and its tooltip. */
export type SideLine = [text: string, tip: string];

/** Sums whose old parts fade as time passes, kept twice: `now` keeps 60% of what a second ago added (the live
 *  rates), `slow` 96% (the speed cards' recent averages). The ratio of two sums is a moving average weighted toward
 *  the last seconds. */
export class FadingSums {
    private readonly now: Record<string, number> = {};
    private readonly slow: Record<string, number> = {};

    /** Fades the sums by `seconds` of work, then adds `values` to them. */
    add(values: Record<string, number>, seconds: number) {
        for (const [sums, keep] of [[this.now, 0.6], [this.slow, 0.96]] as const)
            for (const k of new Set([...Object.keys(sums), ...Object.keys(values)]))
                sums[k] = (sums[k] ?? 0) * keep ** seconds + (values[k] ?? 0);
    }

    /** Gets sum `a` over sum `b` times `scale`, from the slow sums or the live ones; undefined while `b` has
     *  nothing or `a` was never added (a STATS field an older engine does not send). */
    ratio(a: string, b: string, slow: boolean, scale = 1): number | undefined {
        const sums = slow ? this.slow : this.now;
        return sums[b] > 0 && a in sums ? scale * sums[a] / sums[b] : undefined;
    }
}

/** The Monitor cards' moving averages from the engine's STATS lines: tokens written while generating (`tokens`,
 *  `seconds`), the decode steps' counts (STATS' `decode` fields), prompt tokens read and the time spent reading them
 *  (`tokens`, `ms`, `wall_ms`), and the experts and bytes sent between RAM and the GPUs (`experts`, `bytes`,
 *  `seconds`). Each adds only while its work runs, so an idle card keeps its last average. */
export interface SpeedSums {
    generation: FadingSums;
    decode: FadingSums;
    prefill: FadingSums;
    moved: FadingSums;
}

/** Gets the moving averages of `history`, the engine's STATS lines, oldest first. They start again where the
 *  engine did. */
export function sumSpeeds(history: readonly EngineStats[]): SpeedSums {
    let sums = makeSums();
    for (let i = 1; i < history.length; i++) {
        const a = history[i - 1], b = history[i], seconds = b.seconds - a.seconds;
        if (seconds < 0)
            sums = makeSums();
        if (seconds <= 0)
            continue;
        const decode = subtract(a.decode, b.decode);
        if (decode.steps > 0) {
            sums.decode.add(decode, seconds);
            sums.generation.add({ tokens: decode.conversations + (decode.kept ?? 0), seconds }, seconds);
        }
        const prefill = subtract(a.prefill, b.prefill);
        if (prefill.ms > 0)
            sums.prefill.add({ ...prefill, wall_ms: seconds * 1000 }, seconds);
        const cards = b.gpus ?? [];
        sums.moved.add({
            ...cards.length && cards.every(g => g.experts != null)
                && { experts: sumGpus(b, 'experts') - sumGpus(a, 'experts') },
            bytes: sumGpus(b, 'to_gpu') + sumGpus(b, 'from_gpu') - sumGpus(a, 'to_gpu') - sumGpus(a, 'from_gpu'),
            seconds,
        }, seconds);
    }
    return sums;
}

/** Gets the speed the Generation card shows, in tokens per second: from the recent averages (`slow`) or the live
 *  ones. */
export function getGenerationSpeed(sums: SpeedSums, slow: boolean) {
    return sums.generation.ratio('tokens', 'seconds', slow);
}

/** Gets the speed the Prompt reading card shows, in tokens per second: from the recent averages (`slow`) or the live
 *  ones. */
export function getPrefillSpeed(sums: SpeedSums, slow: boolean) {
    return sums.prefill.ratio('tokens', 'ms', slow, 1000);
}

/** Gets a speed card's main figure from its `speed`: the recent average, or while its work runs (`running`) the live
 *  speed until there is an average. */
export function getShownSpeed(speed: (slow: boolean) => number | undefined, running: boolean) {
    return running ? speed(true) ?? speed(false) : speed(true);
}

/** Gets the Generation card's right-hand figures from the decode steps' moving averages (`sums`, or their recent
 *  averages with `slow`): rows and conversations per step, experts per token, the CPU's experts and how much the rows'
 *  shared experts saved, and the share of guesses kept. `rowsSetting`: the live setting of rows per step. None for an
 *  engine without STATS. */
export function describeDecode(sums: FadingSums, slow: boolean, rowsSetting?: number): SideLine[] {
    const ratio = (a: string, b: string) => sums.ratio(a, b, slow);
    const rows = ratio('rows', 'steps'), conversations = ratio('conversations', 'steps');
    if (rows == null)
        return [];
    // Older paged engines count routing only while some experts are outside VRAM; faded counts would look current
    const counted = (ratio('routed_rows', 'rows') ?? 1) >= 0.005;
    const experts = counted ? ratio('experts', 'routed_rows') ?? ratio('experts', 'rows') : undefined;
    const alone = counted ? ratio('routings', 'routed_rows') ?? ratio('routings', 'rows') : undefined;
    const kept = ratio('kept', 'guesses');
    // Below 1.05 rows a step, the average shown (one decimal) is one row: no rows to share experts
    const sharing = experts != null && alone ? 1 - experts / alone : rows < 1.05 ? 0 : undefined;
    const percent = (x: number | undefined) => (x == null ? '–' : `${formatNumber(100 * x)}%`);
    // Fading can leave a whole-number ratio slightly above or below its exact value
    const tenths = (x: number) => formatNumber(x, Math.round(10 * x) % 10 ? 1 : 0);
    const room = ratio('guess_room', 'conversations');
    // Acceptance alone cannot fade: its numerator and denominator decay at the same rate
    const keptNow = (ratio('guesses', 'steps') ?? 0) >= 0.005 ? kept : undefined;
    const together = conversations == null ? ''
        : '\n' + t('Number of simultaneous conversations: {n}', { n: tenths(conversations) });
    return [
        [t('{n} tokens/step', { n: formatNumber(rows, 1) }),
            t('Average rows in use. A step runs its pipeline groups through the model; it computes a row for each '
                + 'token: a conversation\'s next token, or a guessed token being checked.', 'monitor.rows-help')
            + (rowsSetting ? ' ' + t('Each pipeline group is set to at most {n} rows per step.', { n: rowsSetting })
                : '') + together],
        [t('{n} experts/token', { n: formatNumber(experts) }),
            t('Experts computed per step, divided by the step\'s rows (a row is one token here).',
                'monitor.experts-help')
            + (alone ? ' ' + t('One row alone uses {n}.', { n: formatNumber(alone) }) : '') + ' '
            + t('This includes each layer\'s shared expert, which every token uses (it is part of the memory bars\' '
                + 'weights). Each pipeline group counts its experts separately.', 'monitor.shared-expert-help')],
        [t('{cpu} on CPU, {pres} PRES', { cpu: formatNumber(ratio('cpu_experts', 'steps')), pres: percent(sharing) }),
            t('On CPU: experts per step that the CPU computed, because they were not in VRAM.\nPRES (Per Row Expert '
                + 'Sharing): how much expert work and memory traffic the step saved because its rows used some of the '
                + 'same experts: 1 - experts/token ÷ experts one row alone uses. Rows in the same pipeline group can '
                + 'share experts, including the shared experts in the weights. One conversation can use several rows '
                + 'when checking guessed tokens.', 'monitor.pres-help')],
        ...kept == null ? [] : [[t('{n} MTP acceptance', { n: percent(keptNow) }),
            t('The share of guessed tokens (the MTP drafter\'s and suffix lookup\'s) that the model kept.',
                'monitor.acceptance-help')
            + (conversations == null ? '' : '\n' + t('On average {offered} draft tokens are being submitted per '
                + 'conversation per step, and {kept} are accepted.', {
                offered: formatNumber(ratio('guesses', 'conversations'), 2),
                kept: formatNumber(ratio('kept', 'conversations'), 2),
            }, 'monitor.drafts-per-step'))
            + (room == null ? '' : ' ' + t('Per current settings, at most {n} tokens can be submitted; the actual '
                + 'number is reduced to save time when the drafter is not confident in its guesses.',
                { n: tenths(room) }, 'monitor.draft-room'))
            + together] as SideLine],
    ];
}

/** Gets the Prompt reading card's right-hand figures: how far the prompt being read is and how much of it a kept
 *  conversation spared (`active`: the requests in progress), the share of time spent reading prompts (`sums`, the
 *  prefill moving averages, recent ones unless `reading`), and the requests waiting. */
export function describePrefill(active: readonly RequestSummary[], sums: FadingSums, reading: boolean): SideLine[] {
    const read = active.find(r => r.state === 'reading');
    const share = sums.ratio('ms', 'wall_ms', !reading);
    const waiting = active.filter(r => r.state === 'waiting').length;
    return [
        ...read?.promptTokens ? [[t('{read} of {total} read', { read: formatNumber(read.read),
            total: formatNumber(read.promptTokens) }), t('Prompt tokens read so far, of the prompt being read')]] : [],
        ...read?.reused ? [[t('{n} reused', { n: formatNumber(read.reused) }),
            t('Prompt tokens a kept conversation already held, which are not read again')]] : [],
        ...share == null ? [] : [[t('{n}% of time reading', { n: formatNumber(100 * Math.min(1, share)) }),
            t('While a prompt is read: the share of the time spent reading it. Conversations that are writing get '
                + 'turns in between; the Prompt reading speed leaves their turns out.', 'monitor.reading-share-help')]],
        ...waiting ? [[t('{n} waiting', { n: waiting }), t('Requests waiting for their turn')]] : [],
    ] as SideLine[];
}

function makeSums(): SpeedSums {
    return { generation: new FadingSums(), decode: new FadingSums(), prefill: new FadingSums(),
        moved: new FadingSums() };
}

/** Gets the change of each number from `a` to `b` (fields `a` lacks count from 0); all zero without `b`. */
function subtract<T extends object>(a: T | undefined, b: T | undefined): Record<keyof T, number> {
    const out: Record<string, number> = {};
    for (const [k, v] of Object.entries(b ?? {}))
        out[k] = Number(v) - Number((a as Record<string, unknown> | undefined)?.[k] ?? 0);
    return out as Record<keyof T, number>;
}

function sumGpus(s: EngineStats, field: 'to_gpu' | 'from_gpu' | 'experts') {
    return (s.gpus ?? []).reduce((sum, g) => sum + (g[field] ?? 0), 0);
}

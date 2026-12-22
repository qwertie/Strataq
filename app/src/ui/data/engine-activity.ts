import { formatInt, formatNumber, formatSeconds } from '../../base/format.ts';
import { translateLoadStep } from '../../base/load-steps.ts';
import { type RequestSummary, type ServerStatus } from '../../base/monitor-types.ts';
import { t } from '../i18n.ts';
import { getGenerationSpeed, getPrefillSpeed, getShownSpeed, type SpeedSums } from './speed-figures.ts';

/** What Strataq is doing now, for the engine bar and the cards of loading models. */
export interface Activity {
    /** `off`: no model; `ready`: idle; `busy`: working; `problem`: something the reader should look at. */
    state: 'off' | 'ready' | 'busy' | 'problem';
    text: string;
    /** More about it, e.g. how much is left. */
    detail?: string;
    /** The share done, 0 to 1, of work whose end is known. */
    fraction?: number;
    /** Tokens per second, formatted. */
    speed?: string;
}

/** Milliseconds without progress after which a working model is reported as quiet. A layer of a large prompt chunk
 *  takes less, even with experts read from the SSD. */
const QUIET_MS = 20_000;

/** Describes what the server and its engine do, the most urgent thing first; `sums` are the engine's recent speeds. */
export function describeActivity(status: ServerStatus | undefined, connected: boolean, sums: SpeedSums): Activity {
    if (!connected)
        return { state: 'problem', text: t('Strataq does not answer. Trying again…') };
    if (!status)
        return { state: 'busy', text: t('Connecting…') };
    if (status.loading)
        return status.isCancelling ? { state: 'busy', text: t('Cancelling…') }
            : describeStep(status.loadingStep ?? '', t('Loading…'));
    const engine = status.model?.engine;
    if (!status.model)
        return { state: status.modelError ? 'problem' : 'off', text: t('No model is loaded'),
            detail: status.modelError?.message };
    const reading = status.active.find(r => r.state === 'reading');
    const writing = status.active.filter(r => r.state === 'generating');
    const waitingChange = engine?.waiting ? t('a change waits for this step') : undefined;
    if (status.active.length && (engine?.stepMs ?? 0) > QUIET_MS)
        return { state: 'problem', text: t('No progress for {time}', { time: formatSeconds(engine!.stepMs! / 1000) }) };
    if (reading)
        return describeReading(reading, getShownSpeed(slow => getPrefillSpeed(sums, slow), true),
            joinFacts(engine?.doing && translateLoadStep(engine.doing), waitingChange));
    if (writing.length) {
        const speed = getShownSpeed(slow => getGenerationSpeed(sums, slow), true);
        const tokens = writing.reduce((sum, r) => sum + (r.outputTokens ?? 0), 0);
        return { state: 'busy',
            text: writing.length > 1 ? t('Writing {n} answers', { n: writing.length }) : t('Writing'),
            detail: joinFacts(t('{n} tokens', { n: formatInt(tokens) }), waitingChange),
            speed: speed == null ? undefined : t('{n} tokens/s', { n: formatNumber(speed, 1) }) };
    }
    if (status.active.length)
        return { state: 'busy', text: t('Starting on the request') };
    if (engine?.doing)
        return describeStep(engine.doing, t('Ready'));
    return { state: 'ready', text: t('Ready') };
}

/** Describes how far the prompt of `r` has been read, at `speed` tokens per second if that is known. */
export function describeReading(r: RequestSummary, speed?: number, more?: string): Activity {
    const total = r.promptTokens || 0, read = Math.min(r.read ?? 0, total);
    return {
        state: 'busy', text: t('Reading the prompt'), fraction: total ? read / total : undefined,
        detail: joinFacts(t('{read} of {total} tokens', { read: formatInt(read), total: formatInt(total) }),
            speed && total > read ? t('about {time} left', { time: formatSeconds((total - read) / speed) }) : undefined,
            more),
        speed: speed == null ? undefined : t('{n} tokens/s', { n: formatNumber(speed) }),
    };
}

/** Describes a step of a load (or of an engine's work after it), with the share done that its text gives as
 *  "42%" or "0.3 of 0.5 GB". */
function describeStep(step: string, fallback: string): Activity {
    const percent = step.match(/(\d+)%/), part = step.match(/([\d.]+) of ([\d.]+) GB/);
    return { state: 'busy', text: step ? translateLoadStep(step) : fallback,
        fraction: percent ? Number(percent[1]) / 100 : part ? Number(part[1]) / Number(part[2]) : undefined };
}

function joinFacts(...facts: (string | undefined)[]) {
    return facts.filter(Boolean).join(' · ');
}

/**
 *  How the benchmark script (../benchmark.ts) paces its measurements: how many trials each one runs, and how long it
 *  waits before each trial so that the GPU's fans can bring its temperature back down (a hot GPU runs slower,
 *  which makes later tests look worse than earlier ones).
 */

/** The most trials one measurement runs. */
export const MOST_TRIALS = 3;
/** The longest wait before a trial, in seconds. */
export const MOST_COOL_SECONDS = 3600;
/** The difference between the first two trials' speeds above which a third trial runs. */
const AGREEMENT = 0.01;

/** How the measurements are paced. */
export interface Pace {
    /** How many trials each measurement runs: 1, 2, or 3; 3 means two trials and a third when the two disagree. */
    trials: number;
    /** The seconds to wait before each trial but the first, for the GPU to cool. */
    coolSeconds: number;
}

/** Gets the pace that the --trials and --cool-seconds options give, each absent meaning its default (MOST_TRIALS
 *  and no wait). Throws when a value is not a whole number in range. */
export function readPace(trials: string | undefined, coolSeconds: string | undefined): Pace {
    return {
        trials: readOption('--trials', trials, 1, MOST_TRIALS) ?? MOST_TRIALS,
        coolSeconds: readOption('--cool-seconds', coolSeconds, 0, MOST_COOL_SECONDS) ?? 0,
    };
}

/** Tells whether a measurement needs another trial: until it has run `pace.trials` of them, except that the third
 *  of three runs only when the first two speeds differ by more than AGREEMENT. */
export function needsTrial(trials: readonly { tokens: number; seconds: number }[], pace: Pace): boolean {
    if (trials.length >= pace.trials)
        return false;
    if (trials.length < 2)
        return true;
    const [a, b] = trials.map(t => t.tokens / t.seconds);
    return Math.abs(a - b) > AGREEMENT * Math.max(a, b);
}

/** Waits for the GPU to cool before a trial (makeCoolDown). */
export type CoolDown = () => Promise<void>;

/** Gets the function that waits for the GPU to cool before a trial. It waits `pace.coolSeconds`, but does nothing
 *  the first time it is called, because the wait belongs between trials. Make one per battery and pass it down to
 *  every measurement, so that only the battery's first trial skips the wait, even when --unload-between starts the
 *  engine anew. Tests pass their own `sleep`. */
export function makeCoolDown(pace: Pace, sleep = sleepMs): CoolDown {
    let first = true;
    return async () => {
        const waits = !first && pace.coolSeconds > 0;
        first = false;
        if (!waits)
            return;
        console.log(`  waiting ${pace.coolSeconds} s for the GPU to cool down`);
        await sleep(pace.coolSeconds * 1000);
    };
}

/** Reads the whole number that the option `flag` was given, from `least` to `most`; undefined when it was not
 *  given. Throws when it was given anything else. */
function readOption(flag: string, text: string | undefined, least: number, most: number): number | undefined {
    if (text === undefined)
        return undefined;
    const value = tryReadWholeNumber(text, least, most);
    if (value === undefined)
        throw new Error(`${flag} takes a whole number from ${least} to ${most}, not "${text}".`);
    return value;
}

/** Gets the whole number from `least` to `most` that `text` names, or undefined when it names no such number. The
 *  benchmark script also checks a typed answer with it. */
export function tryReadWholeNumber(text: string, least: number, most: number): number | undefined {
    const value = Number(text.trim());
    return Number.isInteger(value) && value >= least && value <= most ? value : undefined;
}

/** Waits `ms` milliseconds. */
function sleepMs(ms: number): Promise<void> {
    return new Promise(resolve => setTimeout(resolve, ms));
}

const DAY_NAMES = ['sunday', 'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday'];
const MS_PER_UNIT: Readonly<Record<string, number>> = { m: 60_000, h: 3_600_000, d: 86_400_000 };
const DURATION_PATTERN = /^(\d+(?:\.\d+)?)\s*(m|mins?|minutes?|h|hrs?|hours?|d|days?|w|weeks?)$/i;
const TIME_OF_DAY_PATTERN = /^(?:([a-z]+)\.?\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$/i;

/** Resolves `spec` to the moment it names after `now`, or `undefined` if it isn't understood.
 *  `spec` is a length of time ("90 min", "3 hours", "1 day", "2 weeks") or a time of day with an
 *  optional weekday ("9am", "17:00", "Sat 9am", "Friday 5:30pm"), which names its next
 *  occurrence. Days and times of day are in local time. */
export function resolveTimeSpec(spec: string, now = new Date()): Date | undefined {
    const trimmed = spec.trim();
    const duration = DURATION_PATTERN.exec(trimmed);
    if (duration) {
        return addDuration(now, Number(duration[1]), duration[2][0].toLowerCase());
    }
    const timeOfDay = TIME_OF_DAY_PATTERN.exec(trimmed);
    return timeOfDay ? findNextTimeOfDay(now, timeOfDay) : undefined;
}

function addDuration(now: Date, amount: number, unit: string): Date {
    const result = new Date(now);
    if (unit === 'd' || unit === 'w') {
        // Whole days keep the clock time across DST changes
        const days = amount * (unit === 'w' ? 7 : 1);
        result.setDate(result.getDate() + Math.trunc(days));
        result.setTime(result.getTime() + (days % 1) * MS_PER_UNIT.d);
    } else {
        result.setTime(result.getTime() + amount * MS_PER_UNIT[unit]);
    }
    return result;
}

function findNextTimeOfDay(now: Date, [, dayWord, hourText, minuteText, meridiem]: RegExpExecArray): Date | undefined {
    const weekday = dayWord === undefined ? undefined : findWeekday(dayWord);
    const hour = toHour(Number(hourText), meridiem?.toLowerCase());
    const minute = Number(minuteText ?? 0);
    const isValid = (dayWord === undefined || weekday !== undefined) && hour !== undefined && minute < 60
        && (meridiem !== undefined || minuteText !== undefined);
    if (!isValid) {
        return undefined;
    }
    // The date is chosen before the clock time, so DST changes on other days don't move it
    const days = weekday === undefined ? 0 : (weekday - now.getDay() + 7) % 7;
    const result = makeLocalTime(now, days, hour, minute);
    return result > now ? result : makeLocalTime(now, days + (weekday === undefined ? 1 : 7), hour, minute);
}

function makeLocalTime(day: Date, daysLater: number, hour: number, minute: number): Date {
    return new Date(day.getFullYear(), day.getMonth(), day.getDate() + daysLater, hour, minute);
}

/** Finds the weekday named by `word`, which can be cut short to as few as three letters. */
function findWeekday(word: string): number | undefined {
    const lower = word.toLowerCase();
    const index = DAY_NAMES.findIndex(name => lower.length >= 3 && name.startsWith(lower));
    return index >= 0 ? index : undefined;
}

function toHour(hour: number, meridiem: string | undefined): number | undefined {
    if (meridiem === undefined) {
        return hour < 24 ? hour : undefined;
    }
    if (hour < 1 || hour > 12) {
        return undefined;
    }
    return (hour % 12) + (meridiem === 'pm' ? 12 : 0);
}

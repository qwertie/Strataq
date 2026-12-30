import { t } from '../translation.js';
import type { ThreadMeta } from '../types.js';
import type { ThreadListPlugin } from './thread-list-plugin.js';

const MINUTE = 60_000;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;
/** Units of idle times, largest first. Thresholds keep minutes through 90 and hours through 36;
 *  switching at the next half-unit then rounds to 2h or 2d. */
const IDLE_UNITS = [
    { ms: DAY, from: 36.5 * HOUR, format: '{n}d' },
    { ms: HOUR, from: 90.5 * MINUTE, format: '{n}h' },
    { ms: MINUTE, from: -Infinity, format: '{n}m' },
];

/** Makes a `ThreadListPlugin` that shows how long each thread that has turns has been idle
 *  (since `ThreadMeta.updatedAt`) as its status, e.g. `5m`, `2h` or `3d`. Put it after plugins
 *  whose statuses should win over it. */
export function makeIdleTimePlugin(): ThreadListPlugin {
    return {
        id: 'idle-time',
        getStatus: (thread, { now }) => (hasTurns(thread)
            ? { label: formatIdleTime(now - thread.updatedAt), className: 'arc-idle' }
            : undefined),
        getNextChange: (threads, { now }) => Math.min(...threads.filter(hasTurns).map(thread => (
            thread.updatedAt + getNextIdleChange(now - thread.updatedAt)
        ))),
    };
}

/** Formats an idle time of `ms` milliseconds in whole minutes (at least one), hours from 90.5
 *  minutes or days from 36.5 hours, e.g. `5m`, `2h` or `3d`. */
export function formatIdleTime(ms: number): string {
    const unit = findIdleUnit(ms);
    return t(unit.format, { n: countIdleUnits(ms, unit.ms) });
}

/** Gets the idle time after `ms` at which `formatIdleTime` changes its label. */
export function getNextIdleChange(ms: number): number {
    const unit = findIdleUnit(ms);
    return (countIdleUnits(ms, unit.ms) + 0.5) * unit.ms;
}

function hasTurns(thread: ThreadMeta): boolean {
    return thread.turnCount > 0;
}

function findIdleUnit(ms: number): (typeof IDLE_UNITS)[number] {
    return IDLE_UNITS.find(unit => ms >= unit.from)!;
}

function countIdleUnits(ms: number, unitMs: number): number {
    return Math.max(1, Math.round(ms / unitMs));
}

import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import os from 'node:os';
import { createInterface } from 'node:readline';

import { type GpuReading, type HardwareHistory, type HardwareReading } from '../base/hardware-types.ts';

/** How many readings the Monitor tab's charts get: a minute's. */
const HISTORY_LENGTH = 60;
/** How long the readers run after the page last asked for readings, in milliseconds. */
const IDLE_STOP_MS = 60_000;
/** How old strataq-util's last line may be and still count as the GPUs' reading now, in milliseconds. */
const STALE_MS = 3000;

/** A program to start and how: `strataq-util --hardware-monitor`, found among the engine builds. */
export interface HardwareCommand {
    exe: string;
    args: string[];
    env: NodeJS.ProcessEnv;
}

/** Reads the machine each second while the Monitor tab asks, for the server's GET /api/hardware: the GPUs and disks
 *  through strataq-util, started on the first ask and stopped a minute after the last, and the processors and RAM
 *  through Node. */
export class HardwareMonitor {
    private readonly readings: HardwareReading[] = [];
    private child?: ChildProcessWithoutNullStreams;
    /** strataq-util's last line, and when it came (milliseconds since 1970). */
    private latest?: { gpus: GpuReading[]; disk_read?: number; at: number };
    private timer?: NodeJS.Timeout;
    private lastAsk = 0;
    /** Why there are no GPU readings, when there are none. */
    private note?: string;
    private cpuTimes = readCpuTimes();
    private readonly findCommand: () => HardwareCommand | undefined;
    private readonly intervalMs: number;

    /** `findCommand` gets the command of strataq-util, or undefined when there is none; `intervalMs` is the time
     *  between readings. */
    constructor(findCommand: () => HardwareCommand | undefined, intervalMs = 1000) {
        this.findCommand = findCommand;
        this.intervalMs = intervalMs;
    }

    /** Gets the readings of the last minute, oldest first, starting the readers if they are not running. */
    getHistory(): HardwareHistory {
        this.lastAsk = Date.now();
        if (!this.timer)
            this.start();
        return { readings: this.readings, ...this.note && { note: this.note } };
    }

    /** Stops the readers; the next getHistory starts them again. */
    stop() {
        clearInterval(this.timer);
        this.timer = undefined;
        this.child?.stdin.end();   // (strataq-util ends when its input closes)
        this.child = undefined;
        this.latest = undefined;
    }

    private start() {
        const command = this.findCommand();
        this.note = command ? undefined
            : 'GPU readings need strataq-util and its GPU libraries, which are built or downloaded with the engines.';
        if (command)
            this.startChild(command);
        this.timer = setInterval(() => this.addReading(), this.intervalMs);
        this.timer.unref();
    }

    private startChild(command: HardwareCommand) {
        const child = this.child = spawn(command.exe, command.args, { env: command.env, stdio: 'pipe',
            windowsHide: true });
        child.stdin.on('error', () => {});
        let lastError = '';
        createInterface({ input: child.stderr, crlfDelay: Infinity }).on('line', line => (lastError = line));
        createInterface({ input: child.stdout, crlfDelay: Infinity }).on('line', line => {
            try {
                this.latest = { ...JSON.parse(line) as Omit<HardwareReading, 'seconds'>, at: Date.now() };
            } catch { /* not a reading */ }
        });
        const end = (why: string) => {
            if (this.child === child) {
                this.child = undefined;
                this.note = `strataq-util stopped: ${lastError || why}`;
            }
        };
        child.on('exit', code => end(`exit code ${code}`));
        child.on('error', error => end(error.message));
    }

    private addReading() {
        if (Date.now() - this.lastAsk > IDLE_STOP_MS) {
            this.stop();
            return;
        }
        const times = readCpuTimes(), busy = times.total - this.cpuTimes.total;
        const cpu = busy > 0 ? 100 * (1 - (times.idle - this.cpuTimes.idle) / busy) : undefined;
        this.cpuTimes = times;
        const fresh = this.latest && Date.now() - this.latest.at < STALE_MS ? this.latest : undefined;
        this.readings.push({ seconds: Date.now() / 1000, gpus: fresh?.gpus ?? [],
            ...fresh?.disk_read !== undefined && { disk_read: fresh.disk_read }, ...cpu !== undefined && { cpu },
            ram_used: os.totalmem() - os.freemem(), ram_size: os.totalmem() });
        if (this.readings.length > HISTORY_LENGTH)
            this.readings.shift();
    }
}

/** Gets the processors' time so far, in milliseconds, all together and idle. */
function readCpuTimes() {
    const cpus = os.cpus();
    return {
        total: cpus.reduce((a, c) => a + c.times.user + c.times.nice + c.times.sys + c.times.idle + c.times.irq, 0),
        idle: cpus.reduce((a, c) => a + c.times.idle, 0),
    };
}

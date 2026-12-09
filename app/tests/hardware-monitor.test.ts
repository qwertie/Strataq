import { afterEach, describe, expect, it } from 'vitest';

import { type HardwareReading } from '../src/base/hardware-types.ts';
import { HardwareMonitor } from '../src/engine/hardware-monitor.ts';

/** A stand-in for `strataq-util --hardware-monitor`: a line that is not a reading, then readings until its input
 *  closes. */
const FAKE_UTIL = `console.log('starting');
setInterval(() => console.log(JSON.stringify({ gpus: [{ device: 0, load: 40 }], disk_read: 5 })), 10);
process.stdin.on('end', () => process.exit(0));
process.stdin.resume();`;

describe('HardwareMonitor', () => {
    let monitor: HardwareMonitor | undefined;
    afterEach(() => monitor?.stop());

    it("adds the processors' and RAM's readings to strataq-util's", async () => {
        monitor = new HardwareMonitor(() => runNode(FAKE_UTIL), 30);
        const history = await waitForReading(monitor, r => r.gpus.length > 0);
        const reading = history.readings.at(-1)!;
        expect(reading).toMatchObject({ gpus: [{ device: 0, load: 40 }], disk_read: 5 });
        expect(reading.ram_size).toBeGreaterThan(0);
        expect(history.note).toBeUndefined();
    });

    it('says why there are no GPU readings', async () => {
        monitor = new HardwareMonitor(() => undefined, 30);
        expect((await waitForReading(monitor, r => r.ram_size! > 0)).note).toMatch(/strataq-util.*None was found/);
        monitor.stop();
        monitor = new HardwareMonitor(() => runNode("console.error('no GPU runtime'); process.exit(3)"), 30);
        await waitForReading(monitor, () => true);
        await expect.poll(() => monitor!.getHistory().note).toBe('strataq-util stopped: no GPU runtime');
    });
});

function runNode(script: string) {
    return { exe: process.execPath, args: ['-e', script], env: process.env };
}

/** Asks `monitor` for its readings until the last one passes `test`, and gets them. */
async function waitForReading(monitor: HardwareMonitor, test: (r: HardwareReading) => boolean) {
    await expect.poll(() => {
        const last = monitor.getHistory().readings.at(-1);
        return !!last && test(last);
    }, { timeout: 5000 }).toBe(true);
    return monitor.getHistory();
}

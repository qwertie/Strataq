/**
 *  Downloads the engines for this computer's graphics card, and the GPU libraries they need, into the app's data
 *  folder, where the app finds them later (engine-setup.ts); it prints how far it is. Windows' installer runs it with
 *  the Node.js it installs when the reader agrees (ci/installer-packaging/download-engines.nsh):
 *
 *      app\node\node.exe --experimental-transform-types --disable-warning=ExperimentalWarning ^
 *          app\src\server\get-engines.ts
 *
 *  Downloads that the app had queued go on too, as the queue is the app's.
 */
import path from 'node:path';

import { describeEngineDownload } from '../base/engines.ts';
import { formatBytes } from '../base/format.ts';
import { getSetupDownloads, planEngineSetup, queueEngineSetup } from '../downloads/engine-setup.ts';
import { DownloadQueue } from '../downloads/queue.ts';
import { getEngineFolders, getFolders } from './user-folders.ts';

/** Time between two lines of progress, in milliseconds. */
const PROGRESS_TIME = 3000;

const folders = getFolders({});
const engines = getEngineFolders(folders);
let ok = false;
try {
    console.log('Looking for the engines for your graphics card…');
    const plan = await planEngineSetup(engines);
    const downloads = getSetupDownloads(plan, engines);
    if (plan.problem)
        throw new Error(plan.problem);
    if (!downloads.length) {
        console.log('This computer has the engines for its card already.');
        ok = true;
    } else {
        for (const d of downloads)
            console.log(`  ${describeEngineDownload(d)}`);
        const queue = new DownloadQueue(path.join(folders.appData, 'downloads.json'));
        const timer = setInterval(() => {
            for (const s of queue.getStates().filter(s => s.status === 'downloading' || s.status === 'waiting'))
                console.log(`  ${s.title}: ${formatBytes(s.doneBytes)} of ${formatBytes(s.totalBytes)}`
                    + (s.message ? ` (${s.message})` : ''));
        }, PROGRESS_TIME);
        try {
            ok = await queueEngineSetup(plan, engines, queue);
        } finally {
            clearInterval(timer);
            await queue.close();
        }
        const failed = queue.getStates().filter(s => s.status === 'failed');
        console.log(ok ? `Done. Strataq finds the engines in ${folders.appData} by itself.`
            : `The download failed: ${failed.map(s => `${s.title}: ${s.message}`).join('; ')}. Strataq's Models page `
                + 'offers it again.');
    }
} catch (e) {
    console.error(`The engines could not be downloaded: ${(e as Error).message}\nStrataq's Models page offers them `
        + 'again.');
}
if (!ok) {
    // Keeps the console window open, so that the reader can see what went wrong
    console.log('Press Enter to close this window.');
    process.stdin.once('data', () => process.exit(1));
}

/**
 *  Builds the page (`vite build` into dist/) when its sources are newer than the last build, or there is none, so
 *  that the launchers (Strataq.cmd, strataq.sh, Run-benchmark.*) show the checkout's current page after an update:
 *
 *      node scripts/build-if-stale.ts
 */
import { existsSync, readdirSync, statSync } from 'node:fs';
import path from 'node:path';

import { build } from 'vite';

/** The app folder, which holds the page's sources and dist/. */
const APP = path.resolve(import.meta.dirname, '..');
/** The files and folders the page is built from. */
const SOURCES = ['src', 'index.html', 'benchmarks.html', 'vite.config.ts', 'package-lock.json'];
/** The pages a build makes; the oldest decides whether the build is stale. */
const PAGES = ['dist/index.html', 'dist/benchmarks.html'];

const built = Math.min(...PAGES.map(p => existsSync(path.join(APP, p)) ? statSync(path.join(APP, p)).mtimeMs : 0));
if (Math.max(...SOURCES.map(s => getNewestTime(path.join(APP, s)))) > built) {
    console.log('Building Strataq\'s page...');
    await build({ root: APP, logLevel: 'warn' });
}

/** Gets the latest modification time of a file, or of the files in a folder and its subfolders (0 if absent). */
function getNewestTime(file: string): number {
    if (!existsSync(file))
        return 0;
    const stats = statSync(file);
    if (!stats.isDirectory())
        return stats.mtimeMs;
    return Math.max(0, ...readdirSync(file).map(name => getNewestTime(path.join(file, name))));
}
